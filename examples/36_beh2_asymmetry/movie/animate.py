"""Show ground-state BeH2 nuclear probability in three internal coordinates.

Time-dependent densities are supplied as integrated uniform-grid cell weights,
with axes (time, u, v, a). All distances use angstrom and time uses fs.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import math
import shutil
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import affine_transform, map_coordinates

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080


BG, TEXT, SUB = "#071120", "#f1f6ff", "#b1c5dd"
GRID, RULE = "#233953", "#3b556e"
WHITE, CYAN, GOLD, PINK = "#ebf0ff", "#6de6e0", "#ffbf61", "#ff8eb9"
MAP = ["0a182b", "172d51", "27559a", "159cb6", "50dac6", "fff3bf"]


def palette():
    stops = np.array([list(bytes.fromhex(c)) for c in MAP])
    y = np.arange(len(stops))
    x = np.linspace(0, len(stops) - 1, 256)
    return np.rint(np.stack([np.interp(x, y, row) for row in stops.T], axis=-1)).astype(np.uint8)


def from_palette(index, cmap):
    arr = Image.fromarray(index)
    arr.putpalette(cmap.tobytes())
    return arr.convert("RGB")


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

    def dot(self, x, y, r, color):
        sc = 4
        d = int(2 * r) + 4
        p = Image.new("RGBA", (d * sc, d * sc))
        ImageDraw.Draw(p).ellipse((sc * 2, sc * 2, sc * (d - 2) - 1, sc * (d - 2) - 1), fill=color)
        p = p.resize((d, d), Image.Resampling.LANCZOS)
        self.im.paste(p, (round(x - d / 2), round(y - d / 2)), p)


# All three axes have fixed display limits. A near-orthographic view makes
# the signed longitudinal displacement visible alongside the bend.
BOUNDS = np.array([[1.05, 1.65], [-0.61, 0.61], [-0.315, 0.315]])
TICKS = [
    [1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
    [-0.4, -0.2, 0, 0.2, 0.4],
    [-0.2, -0.1, 0, 0.1, 0.2],
]
MAPLO, MAPHI = 0.01, 100.0


class Record:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.u, self.v, self.a, self.time = (
                data[k].astype(float) for k in ["u", "v", "a", "time"]
            )
            self.weights = data["weights"]
        self.axes = [self.u, self.v, self.a]
        self.n = len(self.time)
        if self.weights.shape != (self.n, *map(len, self.axes)):
            raise ValueError("Expected weights[time, u, v, a]")
        for grid in [*self.axes, self.time]:
            if grid.ndim != 1 or len(grid) < 4 or np.any(np.diff(grid) <= 0):
                raise ValueError("Expected increasing axes")
            np.testing.assert_allclose(np.diff(grid), np.diff(grid).mean(), rtol=1e-5, atol=2e-7)
        self.h = np.array([np.diff(q).mean() for q in self.axes])
        self.first = np.array([q[0] for q in self.axes])
        self.dvol = np.prod(self.h)
        self.xyz = np.zeros((self.n, 3))
        self.bonds = np.zeros((self.n, 2))
        self.in_box = np.zeros(self.n)
        u, v, a = np.ix_(*self.axes)
        keep = np.ix_(
            *[(x >= lo) & (x <= hi) for x, (lo, hi) in zip(self.axes, BOUNDS, strict=True)]
        )
        plus, minus = np.hypot(u + a, v), np.hypot(u - a, v)
        for i, w in enumerate(self.weights):
            if not np.isfinite(w).all() or w.min() < 0:
                raise ValueError("Invalid probability masses")
            np.testing.assert_allclose(w.sum(dtype=float), 1.0, rtol=0, atol=3e-5)
            self.in_box[i] = w[keep].sum(dtype=float)
            self.xyz[i] = [(w * x).sum() for x in [u, v, a]]
            self.bonds[i] = [(w * x).sum() for x in [plus, minus]]
        self.difference = self.bonds[:, 0] - self.bonds[:, 1]
        print("Smallest probability in view", self.in_box.min(), flush=True)
        print("Mean coordinate ranges", self.xyz.min(0), self.xyz.max(0), flush=True)
        print(
            "Bond extrema",
            self.bonds.min(),
            self.bonds.max(),
            "difference",
            self.difference.min(),
            self.difference.max(),
            flush=True,
        )
        print(
            "Peak marginal densities",
            max(w.sum(axis=2).max() for w in self.weights) * self.h[2] / self.dvol,
            max(w.sum(axis=1).max() for w in self.weights) * self.h[1] / self.dvol,
            flush=True,
        )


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

    def __init__(self, rec):
        azimuth, elevation = np.deg2rad((25.0, 23.0))
        s, c, z, t = (
            np.sin(azimuth),
            np.cos(azimuth),
            np.sin(elevation),
            np.cos(elevation),
        )
        self.rotation = np.array([[c, s, 0], [s * z, -c * z, -t], [s * t, -c * t, z]])
        self.extents = np.array([816.0, 542.0, 348.0])
        self.scale = self.extents / np.diff(BOUNDS, axis=1).ravel()
        self.center = np.array([631.0, 553.0, 0])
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
            g.text(u, v + 22, nice(x, 1), 19, SUB, "mono", "mm")
        for y in TICKS[1]:
            u, v = self.xy(x1, y, z0)
            g.text(u + 18, v + 12, nice(y, 1), 19, SUB, "mono")
        for z in TICKS[2]:
            u, v = self.xy(x0, y0, z)
            g.text(u - 15, v, nice(z, 1), 19, SUB, "mono", "rm")
        g.vertical(38, 536, "Asymmetric stretch  a  (Å)")
        g.text(487, 936, "Half H\u2013H distance  u  (Å)", 25, TEXT, "title", "mm")
        g.text(1045, 934, "Bend  v  (Å)", 25, TEXT, "title", "mm")
        # Flat projection of the (u,v) marginal on the floor.
        uv = self.m[:2, :2]
        anchor = self.xy(*self.rec.first[:2], z0)
        self.floor_xy = np.array([124, 485])
        grid = np.indices((365, 1025), dtype="f")[::-1].reshape((2, -1))
        target = grid + (self.floor_xy - anchor)[:, None]
        f = (np.linalg.inv(uv) @ target / self.rec.h[:2, None]).reshape(2, 365, 1025)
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
        src = Image.new("RGBA", (1025, 365), "#4facc2")
        src.putalpha(Image.fromarray(np.rint(alpha * 151).astype(np.uint8)))
        g.im.paste(src, tuple(self.floor_xy), src)

    def render(self, g, weights):
        # Highest-density regions on the physical grid. Use a common density
        # cutoff for all disconnected components at a given probability level.
        ranked = np.sort(weights.ravel())[::-1]
        cum = np.cumsum(ranked, dtype=float)
        indices = np.searchsorted(cum, [0.50, 0.90])
        levels = ranked[indices]
        occupied = np.where(weights >= levels[1])
        lo = np.array([k.min() for k in occupied])
        hi = np.array([k.max() for k in occupied])
        corners = (
            np.array(list(product(*zip(lo - 1, hi + 1, strict=True)))) @ self.matrix.T + self.offset
        )
        x, y, d = np.floor(corners.min(0)).astype(int)
        x1, y1, d1 = np.ceil(corners.max(0)).astype(int) + 1
        # Map camera samples (y, x, depth) to the input grid's index space.
        ds = min(self.rec.h * self.scale) * 0.52
        pitch = 1.75
        shape = tuple(np.ceil([(y1 - y) / pitch, (x1 - x) / pitch, (d1 - d) / ds]).astype(int))
        grid = self.inv[:, [1, 0, 2]] * np.array([pitch, pitch, -ds])
        offset = self.inv @ (np.array([x, y, d1]) - self.offset)
        # Trilinear rays cannot overshoot the sampled data.
        depths = _depth(weights, grid, offset, shape, levels)
        gradient = np.gradient(weights, *(self.rec.h * self.scale))
        outer = self.shade(depths[0], gradient, grid, offset, (0.075, 0.75, 0.87), True)
        inner = self.shade(depths[1], gradient, grid, offset, (1.0, 0.60, 0.095), False)
        tile = g.im.crop((x, y, x1, y1)).resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        frame = np.asarray(tile, dtype=np.float32) / 255.0
        for rgb, ix, a in (inner, outer):
            opacity = np.zeros(shape[:2], dtype=np.float32)
            opacity[ix] = np.squeeze(a)
            # Spatial anti-aliasing only, applied to premultiplied RGBA.
            mask = Image.fromarray(np.rint(opacity * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(0.65)
            )
            painted = frame.copy()
            painted[ix] = rgb
            a = np.asarray(mask, dtype=float)[..., None] / 255.0
            frame = painted * a + frame * (1 - a)
        tile = Image.fromarray(np.rint(255 * np.clip(frame, 0, 1)).astype(np.uint8))
        g.im.paste(tile.resize((x1 - x, y1 - y), Image.Resampling.LANCZOS), (x, y))
        return cum[indices], levels / self.rec.dvol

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
            light += np.array([0.045, 0.20, 0.20])[:, None]
        else:
            alpha = 0.99
        return np.clip(light.T, 0, 1), ix, alpha


class Marginal:
    """Project by summing probabilities and resample the marginal at pixel centers."""

    x = 1280
    width = 570
    height = 197

    def __init__(self, g, rec, axis, y, title):
        self.axis = axis
        self.other = 3 - axis
        self.area = rec.h[0] * rec.h[axis]
        self.rec = rec
        self.y = y
        self.color = palette()
        self.lo, self.hi = BOUNDS[axis]
        x = self.x
        for j in TICKS[axis]:
            g.text(x - 13, self.Y(j), nice(j, 1), 19, SUB, "mono", "rm")
        for j in TICKS[0]:
            g.text(self.X(j), y + self.height + 22, nice(j, 1), 19, SUB, "mono", "mm")
        g.text(x, y - 34, title, 26, TEXT, "title")
        g.vertical(x - 102, y + self.height / 2, ("v" if axis == 1 else "a") + "  (Å)")
        U = BOUNDS[0, 0] + (np.arange(self.width) + 0.5) / self.width * np.ptp(BOUNDS[0])
        V = self.hi - (np.arange(self.height) + 0.5) / self.height * (self.hi - self.lo)
        self.indices = np.meshgrid((U - rec.u[0]) / rec.h[0], (V - rec.axes[axis][0]) / rec.h[axis])

    def X(self, u):
        return self.x + self.width * (u - BOUNDS[0, 0]) / np.ptp(BOUNDS[0])

    def Y(self, v):
        return self.y + self.height * (self.hi - v) / (self.hi - self.lo)

    def plot(self, g, i):
        rec = self.rec
        marginal = rec.weights[i].sum(axis=self.other, dtype=float) / self.area
        if marginal.max() > MAPHI:
            raise ValueError("Map exceeds the fixed color scale")
        rho = map_coordinates(marginal, self.indices, order=1)
        t = np.log(np.maximum(MAPLO, rho) / MAPLO) / np.log(MAPHI / MAPLO)
        colors = np.rint(255 * np.clip(t, 0, 1)).astype(np.uint8)
        tile = from_palette(colors, self.color)
        g.im.paste(tile, (self.x, self.y))
        g.d.rectangle((self.x, self.y, self.x + self.width, self.y + self.height), outline=RULE)
        center = rec.xyz[i]
        x, y = self.X(center[0]), self.Y(center[self.axis])
        g.dot(x, y, 6, BG)
        g.dot(x, y, 3, WHITE)
        g.text(
            self.x + self.width,
            self.y - 34,
            f"Mean {center[self.axis]:+.3f} Å",
            23,
            CYAN,
            "mono",
            "rm",
        )


class BondTrace:
    def __init__(self, g, rec):
        self.rec = rec
        self.x, self.y, self.w, self.h = 1280, 817, 570, 126
        self.lo, self.hi = 1.2, 1.5
        if rec.bonds.min() < self.lo or rec.bonds.max() > self.hi:
            raise ValueError("Adjust the bond chart range")
        self.xs = self.X(rec.time)
        self.ys = self.Y(rec.bonds)
        self.cols = [GOLD, PINK]
        for k, label in enumerate(["Right", "Left"]):
            x = self.x + k * 204
            g.dot(x + 6, 782, 6, self.cols[k])
            g.text(x + 24, 782, label, 23, TEXT, "title")
        g.text(self.x + self.w, 782, "Mean bond (Å)", 21, SUB, "body", "rm")
        for tick in np.arange(self.lo, self.hi + 0.0001, 0.1):
            y = self.Y(tick)
            g.line((self.x, y, self.x + self.w, y), GRID)
            g.text(self.x - 13, y, nice(tick, 1), 18, SUB, "mono", "rm")
        for t in np.linspace(rec.time[0], rec.time[-1], 5):
            g.text(self.X(t), self.y + self.h + 21, nice(t, 1), 19, SUB, "mono", "mm")
        g.text(
            self.x + self.w / 2,
            self.y + self.h + 41,
            "Time (fs)",
            21,
            TEXT,
            "title",
            "mm",
        )
        self.trace = self.make()

    def X(self, x):
        return self.x + self.w * (x - self.rec.time[0]) / np.ptp(self.rec.time)

    def Y(self, y):
        return self.y + self.h * (self.hi - y) / (self.hi - self.lo)

    def make(self):
        k = 3
        layer = Image.new("RGBA", ((self.w + 14) * k, (self.h + 14) * k))
        d = ImageDraw.Draw(layer)
        for j, c in enumerate(self.cols):
            pts = list(
                zip(
                    k * (self.xs - self.x + 7),
                    k * (self.ys[:, j] - self.y + 7),
                    strict=True,
                )
            )
            d.line(pts, fill=c, width=3 * k, joint="curve")
        return layer.resize((self.w + 14, self.h + 14), Image.Resampling.LANCZOS)

    def draw(self, g, i):
        p = int(self.xs[i])
        loc = (self.x - 7, self.y - 7)
        alpha = np.asarray(self.trace.getchannel("A")).copy()
        alpha[:, p - loc[0] + 1 :] //= 3
        g.im.paste(self.trace, loc, Image.fromarray(alpha))
        g.line((p, self.y, p, self.y + self.h), WHITE)
        for j, c in enumerate(self.cols):
            y = self.ys[i, j]
            g.dot(p, y, 8, BG)
            g.dot(p, y, 6, c)
            g.text(
                self.x + j * 204 + 178,
                782,
                f"{self.rec.bonds[i, j]:.3f}",
                23,
                c,
                "mono",
                "rm",
            )


def draw_molecule(g, xyz):
    """Cartoon of the centroid geometry, with constant length scale."""
    u, v, a = xyz
    k = 3
    layer = Image.new("RGB", (k * 470, k * 108), BG)
    d = ImageDraw.Draw(layer)
    center = 235, 48
    left = (235 + 107 * (a - u), 48 - 107 * v)
    right = (235 + 107 * (a + u), 48 - 107 * v)
    for end, color in [(left, PINK), (right, GOLD)]:
        d.line(tuple(k * t for t in (*end, *center)), fill=color, width=k * 5)
    for (x, y), r, c, label in [
        (left, 16, PINK, "H"),
        (right, 16, GOLD, "H"),
        (center, 24, CYAN, "Be"),
    ]:
        d.ellipse(tuple(k * t for t in (x - r, y - r, x + r, y + r)), fill=c)
        d.text((x * k, y * k), label, font=font(k * 20, "label"), fill=BG, anchor="mm")
    g.im.paste(layer.resize((470, 108), Image.Resampling.LANCZOS), (999, 4))
    g.text(1234, 110, "Centroid geometry", 20, SUB, "body", "mm")


class Film:
    def __init__(self, rec):
        self.rec = rec
        self.base = Image.new("RGB", (W, H), BG)
        g = Canvas(self.base)
        g.text(62, 51, "BeH₂ nuclear wave packet in 3D", 48, TEXT, "label")
        g.text(
            64,
            106,
            "GeneralDIA   /   dev24      •      Ground singlet   /   Interpolated FCI/STO-3G",
            23,
            SUB,
        )
        g.line((64, 139, 1850, 139), RULE, 2)
        self.camera = Camera(rec)
        self.camera.box(g)
        g.text(64, 187, "Enclosed probability", 28, TEXT, "title")
        for x, c, p in [(383, GOLD, "50%"), (510, CYAN, "90%")]:
            g.dot(x, 187, 8, c)
            g.text(x + 22, 187, p, 24, c, "label")
        self.maps = [
            Marginal(g, rec, 1, 219, "Bending vs. u"),
            Marginal(g, rec, 2, 527, "Asymmetry vs. u"),
        ]
        self.trace = BondTrace(g, rec)
        g.line((64, 1006, 1850, 1006), RULE)
        g.text(
            64,
            1041,
            "Floor shows the stretch\u2013bend density.  Dots mark mean coordinates.",
            21,
            SUB,
        )
        g.text(1140, 1041, "Log density (Å⁻²)", 21, TEXT, "label")
        bar = from_palette(np.tile(np.arange(256, dtype=np.uint8), (18, 1)), palette())
        g.im.paste(bar, (1505, 1020))
        for k in [0.01, 0.1, 1, 10, 100]:
            x = 1505 + 255 * np.log(k / MAPLO) / np.log(MAPHI / MAPLO)
            g.text(x, 1055, nice(k), 17, SUB, "mono", "mm")

    def frame(self, i):
        g = Canvas(self.base.copy())
        rec = self.rec
        g.text(1850, 58, f"{rec.time[i]:.2f} fs", 46, GOLD, "mono", "rm")
        g.text(
            1850,
            109,
            f"Right \u2212 left   {rec.difference[i]:+.3f} Å",
            22,
            TEXT,
            "mono",
            "rm",
        )
        g.line((64, 139, 64 + (1850 - 64) * i / (rec.n - 1), 139), GOLD, 3)
        draw_molecule(g, rec.xyz[i])
        g.text(1104, 187, f"Mean u {rec.xyz[i, 0]:.3f} Å", 23, CYAN, "mono", "rm")
        self.camera.shadow(g, rec.weights[i])
        loc = self.camera.xy(*rec.xyz[i, :2], BOUNDS[2, 0])
        g.dot(*loc, 6, BG)
        g.dot(*loc, 3, WHITE)
        self.camera.render(g, rec.weights[i])
        for m in self.maps:
            m.plot(g, i)
        self.trace.draw(g, i)
        return g.im


def render(source, destination, frames, fps, stills_only):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive playback rate")
    rec = Record(source)
    if rec.in_box.min() < 0.999:
        raise ValueError("Adjust the display box to include 99.9% of probability")

    film = Film(rec)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if frames is None:
        frames = sorted(
            {
                0,
                int(rec.difference.argmin()),
                int(rec.difference.argmax()),
                rec.n // 2,
                rec.n - 1,
            }
        )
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
            "title=BeH2 ground-state wave packet | GeneralDIA dev24",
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
    cli.add_argument("--output", type=Path, default=HERE / "BeH2-dev24.mp4")
    cli.add_argument("--fps", type=float, default=12)
    cli.add_argument("--frames", type=int, nargs="+")
    cli.add_argument("--stills-only", action="store_true")
    cli.add_argument("--accelerator", type=Path, help="Optional compiled rays.cpp shared library")
    args = cli.parse_args()
    if args.accelerator is not None:
        USE_NATIVE = ctypes.CDLL(str(args.accelerator.resolve()))
    render(args.input, args.output, args.frames, args.fps, args.stills_only)
