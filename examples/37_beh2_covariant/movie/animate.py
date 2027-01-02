"""Render a BeH2 wave packet in four adiabatic channels.

Input weights are grid cell probabilities in (time, rank, u, v, a).
The two crossing channels are shown at fixed absolute densities.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import math
import shutil
import subprocess
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import affine_transform, map_coordinates

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080


BG, TEXT, SUB = "#071120", "#f1f6ff", "#b1c5dd"
GRID, RULE = "#233953", "#3b556e"
WHITE, CYAN, GOLD, PINK = "#ebf0ff", "#6de6e0", "#ffbf61", "#ff8eb9"


def nice(x, digits=2):
    s = f"{x:.{digits}f}".rstrip("0").rstrip(".") if digits > 0 else f"{x:.0f}"
    return s.replace("-", "\N{MINUS SIGN}")


@functools.lru_cache(maxsize=64)
def font(s, face="body"):
    f = {
        "body": "inter/Inter_400Regular",
        "label": "inter/Inter_700Bold",
        "title": "dm-sans/DMSans_700Bold",
        "mono": "dm-mono/DMMono_400Regular",
    }[face]
    return ImageFont.truetype(str(HERE / "fonts" / (f + ".ttf")), round(s))


class Canvas:
    def __init__(self, image):
        self.im = image
        self.d = ImageDraw.Draw(image)

    def text(self, x, y, s, size=22, c=TEXT, face="body", anchor="lm"):
        self.d.text((round(x), round(y)), s, font=font(size, face), fill=c, anchor=anchor)

    def vertical(self, x, y, s):
        f = font(23, "title")
        left, top, right, bottom = f.getbbox(s)
        pic = Image.new("RGBA", (right - left + 12, bottom - top + 12))
        ImageDraw.Draw(pic).text((6 - left, 6 - top), s, font=f, fill=TEXT)
        pic = pic.transpose(Image.Transpose.ROTATE_90)
        self.im.paste(pic, (int(x - pic.width / 2), int(y - pic.height / 2)), pic)

    def line(self, coords, color=GRID, w=1):
        self.d.line(tuple(round(k) for k in coords), fill=color, width=w)

    def stroke(self, xy, color, width):
        """Antialias a short polyline, including the dashes on the seam."""
        lo = np.floor(xy.min(0) - width - 2).astype(int)
        size = tuple(np.ceil(xy.max(0) + width + 2).astype(int) - lo)
        k = 3
        layer = Image.new("RGBA", (size[0] * k, size[1] * k))
        points = tuple(np.rint((xy - lo) * k).astype(int).ravel())
        ImageDraw.Draw(layer).line(points, fill=color, width=k * width, joint="curve")
        layer = layer.resize(size, Image.Resampling.LANCZOS)
        self.im.paste(layer, tuple(lo), layer)

    def dot(self, x, y, r, color):
        sc = 4
        d = int(2 * r) + 4
        p = Image.new("RGBA", (d * sc, d * sc))
        ImageDraw.Draw(p).ellipse((sc * 2, sc * 2, sc * (d - 2) - 1, sc * (d - 2) - 1), fill=color)
        p = p.resize((d, d), Image.Resampling.LANCZOS)
        self.im.paste(p, (round(x - d / 2), round(y - d / 2)), p)


# Plot in (u, a, v) order, so v is vertical.
BOUNDS = np.array([[1.48, 2.10], [-0.25, 0.35], [-0.27, 0.27]])
TICKS = [
    [1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1],
    [-0.2, -0.1, 0, 0.1, 0.2, 0.3],
    [-0.2, -0.1, 0, 0.1, 0.2],
]
DENSITIES = np.array([45.0, 2.0])
TINT = [PINK, "#ada4ff", CYAN, GOLD]
RGB = [(0.08, 0.92, 0.87), (1.0, 0.65, 0.14)]


def seam():
    """Reflect the reference crossing locus using H exchange symmetry."""
    a, u = np.loadtxt(HERE / "seam.csv", skiprows=1, delimiter=",").T
    half = np.column_stack([u, a, np.zeros_like(u)])
    return np.concatenate([half[:0:-1] * [1, -1, 1], half])


class Record:
    def __init__(self, path, csv=None):
        with np.load(path, allow_pickle=False) as data:
            self.axes = [data[k].astype(float) for k in ("u", "a", "v")]
            self.time = data["time"].astype(float)
            self.weights = np.swapaxes(data["weights"], 3, 4)
        self.n = len(self.time)
        if self.weights.shape != (self.n, 4, *map(len, self.axes)):
            raise ValueError("Expected weights[time, rank, u, v, a] for four ranks")
        for grid in [*self.axes, self.time]:
            if (
                grid.ndim != 1
                or len(grid) < 4
                or not np.isfinite(grid).all()
                or np.any(np.diff(grid) <= 0)
            ):
                raise ValueError("Expected increasing axes")
            np.testing.assert_allclose(np.diff(grid), np.diff(grid).mean(), rtol=1e-5, atol=2e-7)
        self.h = np.array([np.diff(q).mean() for q in self.axes])
        self.first = np.array([q[0] for q in self.axes])
        self.dvol = np.prod(self.h)
        self.p = self.weights.sum(axis=(2, 3, 4), dtype=float)
        np.testing.assert_allclose(self.p.sum(1), 1.0, rtol=0, atol=3e-5)
        self.data = {"time_fs": self.time, **{f"p{k}": self.p[:, k] for k in range(4)}}
        if csv is not None:
            reference = np.genfromtxt(csv, delimiter=",", names=True)
            for key, values in self.data.items():
                np.testing.assert_allclose(values, reference[key], rtol=5e-7, atol=1e-12)
            self.data = {key: reference[key] for key in reference.dtype.names}
        keep = np.ix_(
            np.arange(4),
            *[
                (x >= lo - 1e-7) & (x <= hi + 1e-7)
                for x, (lo, hi) in zip(self.axes, BOUNDS, strict=True)
            ],
        )
        self.in_box = np.zeros(self.n)
        for i, w in enumerate(self.weights):
            if not np.isfinite(w).all() or w.min() < 0:
                raise ValueError("Invalid probability masses")
            self.in_box[i] = w[keep].sum(dtype=float)
        # Give each weak channel its own axis to resolve the smaller one.
        self.ppm_limits = []
        for peak in 1e6 * self.p[:, :2].max(0):
            target = max(1.0, peak)
            unit = 10 ** np.floor(np.log10(target))
            self.ppm_limits.append(
                next(
                    y * unit
                    for y in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
                    if y * unit >= target
                )
            )
        print("Minimum probability in view", self.in_box.min(), flush=True)
        print("Initial and final populations", self.p[[0, -1]], flush=True)
        print("Peak populations (ppm)", 1e6 * self.p.max(0), flush=True)


USE_NATIVE = None


def _depth(weights, grid, offset, shape, levels):
    """Return the frontmost threshold crossings using trilinear ray samples."""
    depths = np.full((2, *shape[:2]), -1.0, dtype=np.float32)
    if USE_NATIVE is not None:
        d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        func = USE_NATIVE.trace
        func.argtypes = [ctypes.c_int] * 6 + [
            f,
            d,
            d,
            d,
            ctypes.c_float,
            ctypes.c_float,
            f,
        ]
        func.restype = None
        for q in [
            weights[0],
            weights[-1],
            weights[:, 0],
            weights[:, -1],
            weights[:, :, 0],
            weights[:, :, -1],
        ]:
            if q.max() >= levels[1]:
                raise ValueError("Probability contour reaches the wall")
        func(
            *weights.shape,
            *shape,
            np.ascontiguousarray(weights, np.float32),
            np.ascontiguousarray(grid),
            np.ascontiguousarray(offset),
            np.ascontiguousarray(np.linalg.inv(grid)),
            *levels,
            depths,
        )
        return depths
    # Chunk the portable SciPy path along rows to bound peak memory.
    for y in range(0, shape[0], 24):
        h = min(24, shape[0] - y)
        rays = affine_transform(
            weights,
            grid,
            offset + grid[:, 0] * y,
            output_shape=(h, *shape[1:]),
            order=1,
            output=np.float32,
        )
        for j, cut in enumerate(levels[::-1]):
            above = rays >= cut
            ix = np.where(above.any(2))
            front = np.argmax(above, axis=2)[ix]
            back = np.maximum(0, front - 1)
            p = rays[(*ix, back)]
            q = rays[(*ix, front)]
            delta = np.clip((q - cut) / np.maximum(q - p, 1.0e-22), 0, 1)
            depths[j, y : y + h][ix] = front - delta
    return depths


class Camera:
    """Orthographic projection in an axis-scaled box, depth positive toward camera."""

    def __init__(self, rec, channel):
        self.channel = channel
        self.x0 = 490 + 935 * channel
        azimuth, elevation = np.deg2rad((25.0, 23.0))
        s, c, z, t = (
            np.sin(azimuth),
            np.cos(azimuth),
            np.sin(elevation),
            np.cos(elevation),
        )
        self.rotation = np.array([[c, s, 0], [s * z, -c * z, -t], [s * t, -c * t, z]])
        self.extents = np.array([620.0, 396.0, 284.0])
        self.scale = self.extents / np.diff(BOUNDS, axis=1).ravel()
        self.center = np.array([self.x0, 456.0, 0])
        self.origin = BOUNDS.mean(1)
        self.m = self.rotation * self.scale
        self.matrix = self.m * rec.h
        self.offset = self.center + self.m @ (rec.first - self.origin)
        self.inv = np.linalg.inv(self.matrix)
        self.corners = self.project(list(product(*BOUNDS)))
        self.rec = rec

    def project(self, x):
        return self.center + (np.array(x) - self.origin) @ self.m.T

    def xy(self, *x):
        return self.project(x)[:2]

    def box(self, g):
        # Draw the back walls and floor before compositing the volume.
        for axis, side, color in [
            (0, 0, "#0b1b30"),
            (1, 1, "#0e1e34"),
            (2, 0, "#122843"),
        ]:
            fixed = BOUNDS[axis, side]
            x, y = [i for i in range(3) if i != axis]

            def point(a, b, axis=axis, x=x, y=y, fixed=fixed):
                q = np.zeros(3)
                q[axis], q[x], q[y] = fixed, a, b
                return tuple(self.xy(*q))

            pts = [point(BOUNDS[x, i], BOUNDS[y, j]) for i, j in [(0, 0), (0, 1), (1, 1), (1, 0)]]
            g.d.polygon(pts, fill=color)
            for a in TICKS[x]:
                g.line((*point(a, BOUNDS[y, 0]), *point(a, BOUNDS[y, 1])), GRID)
            for b in TICKS[y]:
                g.line((*point(BOUNDS[x, 0], b), *point(BOUNDS[x, 1], b)), GRID)
            for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
                g.line((*a, *b), RULE)
        x0, y0, z0 = BOUNDS[:, 0]
        x1 = BOUNDS[0, 1]
        for x in TICKS[0]:
            u, v = self.xy(x, y0, z0)
            g.text(u, v + 18, nice(x, 1), 19, SUB, "mono", "mm")
        for y in TICKS[1]:
            u, v = self.xy(x1, y, z0)
            g.text(u + 18, v + 12, nice(y, 1), 19, SUB, "mono")
        for z in TICKS[2]:
            u, v = self.xy(x0, y0, z)
            g.text(u - 15, v, nice(z, 1), 19, SUB, "mono", "rm")

        g.vertical(self.x0 - 449, 460, "Bend   v  (Å)")
        g.text(self.x0 - 120, 759, "Half H\u2013H distance   u  (Å)", 23, TEXT, "title", "mm")
        g.text(self.x0 + 278, 759, "Asymmetric stretch   a  (Å)", 23, TEXT, "title", "mm")
        # The floor is the marginal of (u, a), integrated over all bend values.
        uv = self.m[:2, :2]
        anchor = self.xy(*self.rec.first[:2], z0)
        floor = self.project([(u, a, z0) for u, a in product(*BOUNDS[:2])])[:, :2]
        self.floor_xy = np.floor(floor.min(0)).astype(int)
        self.size = tuple(np.ceil(floor.max(0)).astype(int) - self.floor_xy + 1)
        grid = np.indices(self.size[::-1], dtype="f")[::-1].reshape((2, -1))
        target = grid + (self.floor_xy - anchor)[:, None]
        f = (np.linalg.inv(uv) @ target / self.rec.h[:2, None]).reshape(2, *self.size[::-1])
        self.floor_coords = f.astype(np.float32)
        self.floor_valid = np.all(
            (
                f * self.rec.h[:2, None, None] + self.rec.first[:2, None, None]
                >= BOUNDS[:2, 0, None, None]
            )
            & (
                f * self.rec.h[:2, None, None] + self.rec.first[:2, None, None]
                <= BOUNDS[:2, 1, None, None]
            ),
            axis=0,
        )

    def shadow(self, g, weights):
        dense = weights.sum(axis=2) / np.prod(self.rec.h[:2])
        samples = map_coordinates(dense, self.floor_coords, order=1)
        alpha = np.clip(np.log1p(samples * 2) / np.log1p(80), 0.0, 1.0) * self.floor_valid
        src = Image.new("RGBA", self.size, TINT[2 + self.channel])
        src.putalpha(Image.fromarray(np.rint(alpha * 151).astype(np.uint8)))
        g.im.paste(src, tuple(self.floor_xy), src)

    def render(self, g, weights):
        levels = DENSITIES * self.rec.dvol
        if weights.max() < levels[1]:
            return
        occupied = np.where(weights >= levels[1])
        lo = np.array([k.min() for k in occupied])
        hi = np.array([k.max() for k in occupied])
        corners = (
            np.array(list(product(*zip(lo - 1, hi + 1, strict=True)))) @ self.matrix.T + self.offset
        )
        x, y, d = np.floor(corners.min(0)).astype(int)
        x1, y1, d1 = np.ceil(corners.max(0)).astype(int) + 1
        # Map camera samples (y, x, depth) to the input grid's index space.
        ds = min(self.rec.h * self.scale) * 0.35
        pitch = 0.8
        shape = tuple(np.ceil([(y1 - y) / pitch, (x1 - x) / pitch, (d1 - d) / ds]).astype(int))
        grid = self.inv[:, [1, 0, 2]] * np.array([pitch, pitch, -ds])
        offset = self.inv @ (np.array([x, y, d1]) - self.offset)
        # Trilinear rays cannot overshoot the sampled data.
        depths = _depth(weights, grid, offset, shape, levels)
        gradient = np.gradient(weights, *(self.rec.h * self.scale))
        outer = self.shade(depths[0], gradient, grid, offset, RGB[self.channel], True)
        inner = self.shade(depths[1], gradient, grid, offset, RGB[self.channel], False)
        tile = g.im.crop((x, y, x1, y1)).resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        # Blend each layer at the ray resolution, then downsample once.
        for rgb, ix, alpha in (inner, outer):
            layer = np.zeros((*shape[:2], 4), np.uint8)
            layer[ix] = np.rint(
                np.column_stack((rgb, np.broadcast_to(np.squeeze(alpha), len(rgb)))) * 255
            )
            painted = Image.fromarray(layer)
            tile.paste(painted, (0, 0), painted)
        g.im.paste(tile.resize((x1 - x, y1 - y), Image.Resampling.LANCZOS), (x, y))

    def shade(self, depth, gradient, grid, offset, color, outer):
        ix = np.where(depth >= 0)
        coords = offset[:, None] + grid @ np.vstack((*ix, depth[ix]))
        grad = np.array([map_coordinates(g, coords, order=1) for g in gradient])
        n = -self.rotation @ grad
        n /= np.maximum(np.linalg.norm(n, axis=0), 1.0e-22)
        lambert = np.maximum(0.0, np.array([-0.42, -0.70, 0.578]) @ n)
        shine = np.maximum(0.0, np.array([-0.235, -0.394, 0.888]) @ n) ** 28
        rim = (1 - np.clip(n[2], 0.0, 1.0)) ** 2
        c = np.array(color)[:, None]
        light = (
            c * (0.44 + 0.64 * lambert) + np.array([0.26, 0.39, 0.44])[:, None] * rim + 0.40 * shine
        )
        light += np.array([0.08, 0.125, 0.18])[:, None] * np.maximum(0, n[0] - 0.5 * n[1])
        if outer:
            alpha = np.clip(0.24 + 0.66 * rim + 0.16 * shine, 0.0, 0.86)[:, None]
            light += c * 0.16
        else:
            alpha = 0.99
        return np.clip(light.T, 0, 1), ix, alpha

    def draw_seam(self, g):
        pts = self.project(seam())
        for a, b in pairwise(pts):
            seg = np.array([a[:2], a[:2] + 0.64 * (b[:2] - a[:2])])
            g.stroke(seg, BG, 5)
            g.stroke(seg, WHITE, 2)


class Film:
    def __init__(self, rec):
        self.rec = rec
        self.bg = Image.new("RGB", (W, H), BG)
        g = Canvas(self.bg)
        g.text(54, 52, "BeH₂ at an excited-state crossing", 47, TEXT, "label")
        g.text(1350, 51, "GeneralDIA   /   dev25", 23, SUB, "mono", "rm")
        g.text(56, 106, "Four y-even singlets", 23, SUB)
        for x in [350, 370, 390]:
            g.line((x, 106, x + 12, 106), WHITE, 3)
        g.text(416, 106, "FCI crossing seam", 23, SUB)
        levels = f"Density shells   {DENSITIES[1]:g} and {DENSITIES[0]:g} Å⁻³"
        g.text(719, 106, levels, 23, SUB)
        g.text(1160, 106, "Floor   •   density integrated over bend (log scale)", 23, SUB)
        g.line((54, 136, W - 54, 136), RULE)
        g.line((54, 789, W - 54, 789), RULE)
        g.line((960, 162, 960, 758), GRID)
        g.line((960, 814, 960, 1038), GRID)
        self.cameras = [Camera(rec, j) for j in range(2)]
        for j, cam in enumerate(self.cameras):
            g.dot(68 + j * 935, 178, 9, TINT[j + 2])
            g.text(
                93 + j * 935,
                177,
                ["Lower branch   ·   state 2", "Upper branch   ·   state 3"][j],
                30,
                TINT[j + 2],
                "title",
            )
            cam.box(g)
        self.charts = []
        for x, w, states, scale, peak in [
            (112, 782, [2, 3], 100, 100),
            (1051, 314, [0], 1e6, rec.ppm_limits[0]),
            (1510, 314, [1], 1e6, rec.ppm_limits[1]),
        ]:
            if len(states) > 1:
                g.text(x - 58, 833, "Population (%)", 27, TEXT, "title")
            for k in range(5):
                y = 1010 - k * 35
                g.line((x, y, x + w, y), GRID if k else RULE)
                g.text(x - 12, y, nice(peak * k / 4, 3), 19, SUB, "mono", "rm")
            for k in range(6):
                xx = x + w * k / 5
                g.line((xx, 870, xx, 1010), GRID)
                g.text(
                    xx,
                    1035,
                    nice(rec.time[0] + np.ptp(rec.time) * k / 5),
                    18 if w < 400 else 20,
                    SUB,
                    "mono",
                    "mm",
                )
            g.text(x + w, 1060, "Time (fs)", 19, TEXT, "body", "rm")
            xx = x + w * (rec.time - rec.time[0]) / np.ptp(rec.time)
            for m, s in enumerate(states):
                yy = 1010 - 140 * rec.p[:, s] * scale / peak
                if len(states) == 1:
                    g.dot(x - 30, 834, 7, TINT[s])
                    g.text(x - 13, 834, f"State {s}  (ppm)", 24, TINT[s], "label")
                    value_pos = x + w
                else:
                    loc = x + 258 + m * 288
                    g.dot(loc, 834, 7, TINT[s])
                    g.text(loc + 17, 834, f"State {s}", 22, TINT[s], "label")
                    value_pos = loc + 218
                self.charts.append((value_pos, xx, yy, s, scale))

    def frame(self, i):
        g = Canvas(self.bg.copy())
        g.text(1867, 51, f"{self.rec.time[i]:.4f} fs", 40, TEXT, "mono", "rm")
        for j, cam in enumerate(self.cameras):
            p = 100 * self.rec.p[i, j + 2]
            g.text(894 + j * 935, 177, f"{p:.2f}%", 34, TINT[j + 2], "mono", "rm")
            w = self.rec.weights[i, j + 2]
            cam.shadow(g, w)
            cam.render(g, w)
            cam.draw_seam(g)
        for x, xx, yy, s, scale in self.charts:
            g.text(x, 834, f"{scale * self.rec.p[i, s]:.2f}", 23, TEXT, "mono", "rm")
            if s in (0, 1, 2):
                g.line((xx[i], 870, xx[i], 1010), SUB, 2)
            if i:
                g.stroke(np.column_stack((xx[: i + 1], yy[: i + 1])), TINT[s], 4)
            g.dot(xx[i], yy[i], 8, BG)
            g.dot(xx[i], yy[i], 6, TINT[s])
        return g.im


def render(source, destination, frames, fps, stills_only, csv=None):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive playback rate")
    rec = Record(source, csv)
    if rec.in_box.min() < 0.999:
        raise ValueError("Adjust the display box to include 99.9% of probability")

    film = Film(rec)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if frames is None:
        frames = [0, rec.n // 2, rec.n - 1]
    if not frames or min(frames) < 0 or max(frames) >= rec.n:
        raise ValueError("Requested stills outside the record")

    def capture(i):
        frame = film.frame(i)
        if i in frames:
            frame.save(destination.with_name(f"{destination.stem}-{i:04}.png"))
        return frame

    if stills_only:
        for i in frames:
            capture(i)
    else:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("Movie export needs FFmpeg with libx264")
        command = [
            exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-metadata",
            "title=BeH2 excited states | GeneralDIA dev25",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(rec.n):
                    proc.stdin.write(capture(i).tobytes())
                    if i % 20 == 0:
                        print(f"{i + 1}/{rec.n} frames", flush=True)
            finally:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Video export failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE.parent / "outputs" / "packet.npz")
    cli.add_argument(
        "--csv",
        type=Path,
        default=HERE.parent / "outputs" / "main.csv",
        help="Check integrated populations against main.csv",
    )
    cli.add_argument("--output", type=Path, default=HERE / "BeH2-dev25.mp4")
    cli.add_argument("--fps", type=float, default=8)
    cli.add_argument("--frames", type=int, nargs="+")
    cli.add_argument("--stills-only", action="store_true")
    cli.add_argument("--accelerator", type=Path, help="Optional compiled rays.cpp shared library")
    args = cli.parse_args()
    if args.accelerator is not None:
        USE_NATIVE = ctypes.CDLL(str(args.accelerator.resolve()))
    render(args.input, args.output, args.frames, args.fps, args.stills_only, args.csv)
