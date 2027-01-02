"""Render transport and electronic populations in BeH2 from a dev23 flow archive.

Axes are (time, channel, u, v) in the density and (time, u, v) in
the two current components. Inputs use Å and fs. Array values are
densities per Å² and currents per Å per fs. Render exactly one frame
per stored time. No particle paths or temporal interpolation are used.
"""

from __future__ import annotations

import argparse
import functools
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080
# Independent electronic calculation at linearity. The marker represents
# the crossing of these two excited singlets in the constrained plane.
CROSSING = 1.8210298727888947
BG, TEXT, SUB = "#071120", "#f1f6ff", "#b1c5dd"
GRID, RULE = "#233953", "#3b556e"
WHITE, CYAN, GOLD = "#ebf0ff", "#6de6e0", "#ffbf61"
ACCENT = [WHITE, CYAN, GOLD]
PALETTES = [
    ["0c1a31", "22305e", "385fa4", "809edf", "ceddff", "ffffff"],
    ["0c1a31", "134361", "077e97", "0dbbbc", "80efe1", "edfffb"],
    ["0c1a31", "613555", "c4503c", "f38632", "ffca5a", "fff6ce"],
]


def palette(channel):
    stops = np.array([list(bytes.fromhex(c)) for c in PALETTES[channel]])
    x = np.arange(len(stops))
    q = np.linspace(0, len(stops) - 1, 256)
    return np.rint(np.stack([np.interp(q, x, row) for row in stops.T], axis=-1)).astype(np.uint8)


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

    def diamond(self, x, y):
        """Small outlined marker centered on the independently calculated crossing."""
        p = Image.new("RGBA", (120, 120))
        draw = ImageDraw.Draw(p)
        poly = [(60, 17), (103, 60), (60, 103), (17, 60), (60, 17)]
        draw.line(poly, fill=BG, width=17, joint="curve")
        draw.line(poly, fill=TEXT, width=8, joint="curve")
        p = p.resize((30, 30), Image.Resampling.LANCZOS)
        self.im.paste(p, (round(x) - 15, round(y) - 15), p)

    def dot(self, x, y, r, color):
        sc = 4
        d = int(2 * r) + 4
        p = Image.new("RGBA", (d * sc, d * sc))
        ImageDraw.Draw(p).ellipse((sc * 2, sc * 2, sc * (d - 2) - 1, sc * (d - 2) - 1), fill=color)
        p = p.resize((d, d), Image.Resampling.LANCZOS)
        self.im.paste(p, (round(x - d / 2), round(y - d / 2)), p)


CUT = 1.825
LO, HI, VMAX = 1.20, 2.80, 0.7
FLOOR, PEAK = 0.01, 100.0
ROSE = "#ff91c3"
FLOW_LIMIT = 0.005


def integrate_crop(u, v):
    def frac(x, a, b):
        h = (x[1] - x[0]) / 2
        return np.maximum(0, np.minimum(x + h, b) - np.maximum(x - h, a)) / (2 * h)

    return np.outer(frac(u, LO, HI), frac(v, -VMAX, VMAX))


class Record:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.time, self.u, self.v, self.rho, self.ju, self.jv, self.flux = (
                data[k] for k in ("time", "u", "v", "density", "ju", "jv", "flux")
            )
        self.n = len(self.time)
        for axis in [self.time, self.u, self.v]:
            if axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError("Expect strictly increasing coordinate vectors")
            np.testing.assert_allclose(np.diff(axis), np.diff(axis)[0], atol=2e-7, rtol=1e-5)
        if not (
            self.u[0] <= LO < CUT < HI <= self.u[-1] and self.v[0] <= -VMAX < VMAX <= self.v[-1]
        ):
            raise ValueError("The requested map extends beyond the data")
        du, dv = [(x[-1] - x[0]) / (len(x) - 1) for x in [self.u, self.v]]
        self.area = du * dv
        n, m = len(self.u), len(self.v)
        if (
            self.rho.shape != (self.n, 3, n, m)
            or self.ju.shape != (self.n, n, m)
            or self.jv.shape != self.ju.shape
            or self.flux.shape != (self.n,)
        ):
            raise ValueError("Unexpected input array shapes")
        if (
            not all(np.isfinite(a).all() for a in [self.rho, self.ju, self.jv, self.flux])
            or self.rho.min() < 0
        ):
            raise ValueError("Non-finite input or negative density")
        self.pop = self.rho.sum(axis=(2, 3), dtype=float) * self.area
        np.testing.assert_allclose(self.pop.sum(axis=1), 1, rtol=0, atol=2e-5)
        self.total = self.rho.sum(axis=1, dtype=float)
        if self.total.max() > PEAK:
            raise ValueError("Map density exceeds the scale")
        # Whole-grid electronic populations and cut transport remain
        # independent of the displayed rectangle.
        self.mass = np.einsum("tuv,uv->t", self.total, integrate_crop(self.u, self.v)) * self.area
        self.beyond = self.total[:, self.u > CUT].sum(axis=(1, 2)) * self.area
        increments = 0.5 * (self.flux[1:] + self.flux[:-1]) * np.diff(self.time)
        self.integral = np.r_[0.0, np.cumsum(increments)]
        self.discrepancy = np.max(abs(self.beyond - self.beyond[0] - self.integral))
        if self.discrepancy > 5e-4:
            raise ValueError("Check the supplied net flux against the chosen cut")
        print(f"Peak upper {self.pop[:, 2].max():.9f}    Peak flux {self.flux.max():.8f} fs^-1")
        print(
            f"Min map mass {self.mass.min():.9f}  Max integrated flux error {self.discrepancy:.4g}"
        )
        # Obtain arrow directions and magnitudes from the total current
        # at nodes. Keep unit aspect ratio in data space and image space.
        self.au = np.arange(1.24, 2.799, 0.06)
        self.av = np.arange(-0.66, 0.661, 0.06)
        self.ix = np.argmin(abs(self.u[:, None] - self.au), axis=0)
        self.iy = np.argmin(abs(self.v[:, None] - self.av), axis=0)
        self.au = self.u[self.ix]
        self.av = self.v[self.iy]
        self.jmax = 0.0
        for a, b in zip(self.ju, self.jv, strict=True):
            self.jmax = max(self.jmax, np.max(np.hypot(a, b)))
        self.jscale = 26.0 / np.log1p(self.jmax / FLOW_LIMIT)
        print(f"Peak current {self.jmax:.7g} Å^-1 fs^-1")

    def compare(self, path):
        rows = np.genfromtxt(path, names=True, delimiter=",")
        np.testing.assert_allclose(self.time, rows["time_fs"], atol=1e-7, rtol=0)
        for j in range(3):
            np.testing.assert_allclose(self.pop[:, j], rows[f"p{j}"], atol=1e-6, rtol=0)
        if "p_right" in rows.dtype.names:
            np.testing.assert_allclose(self.beyond, rows["p_right"], atol=1e-6, rtol=0)
        if "net_flux_fs" in rows.dtype.names:
            np.testing.assert_allclose(self.flux, rows["net_flux_fs"], atol=1e-6, rtol=0)
        print("All supplied time series agree with CSV.")


class Plane:
    def __init__(self, rec, x, y, w, channel):
        self.x, self.y, self.w, self.h, self.ch = (
            x,
            y,
            w,
            round(w * (2 * VMAX) / (HI - LO)),
            channel,
        )
        self.cmap = palette(channel)
        self.color = ACCENT[channel]
        coords = np.meshgrid(
            LO + (HI - LO) * (np.arange(self.w) + 0.5) / self.w,
            VMAX * (1 - 2 * (np.arange(self.h) + 0.5) / self.h),
        )
        self.idx = np.stack(
            [
                (v - q[0]) * (len(q) - 1) / (q[-1] - q[0])
                for q, v in zip([rec.u, rec.v], coords, strict=True)
            ]
        )
        self.weight = (HI - LO) * (2 * VMAX) / (self.w * self.h)
        self.max_error = 0.0
        self.expected = (
            rec.mass
            if not self.ch
            else np.einsum("tuv,uv->t", rec.rho[:, channel], integrate_crop(rec.u, rec.v))
            * rec.area
        )

    def X(self, v):
        return (v - LO) * self.w / (HI - LO)

    def Y(self, v):
        return self.h * (1 - v / VMAX) / 2

    def axes(self, g):
        x, y, w, h = self.x, self.y, self.w, self.h
        big = self.ch == 0
        g.d.rectangle((x - 1, y - 1, x + w, y + h), outline=RULE)
        for val in [1.2, 1.6, 2.0, 2.4, 2.8]:
            a = x + self.X(val)
            g.line((a, y + h, a, y + h + 7), RULE, 2)
            g.text(a, y + h + 24, f"{val:.1f}", 20 if big else 18, SUB, "mono", "mm")
        for val in [-0.6, -0.3, 0.0, 0.3, 0.6] if big else [-0.6, 0.0, 0.6]:
            a = y + self.Y(val)
            g.line((x - 7, a, x - 1, a), RULE, 2)
            g.text(x - 11, a, nice(val, 1), 20 if big else 18, SUB, "mono", "rm")
        tx = y + h + 58
        if big:
            g.vertical(31, y + h / 2, "Transverse displacement  v (Å)")
            g.text(x, tx, "Half H\u2013H distance  u (Å)", 22, TEXT, "title")
        else:
            g.text(x, tx, "u (Å)", 21, TEXT, "title")
            g.vertical(x - 73, y + h / 2, "v (Å)")
        p1 = x + w - 44
        p0 = p1 - (158 if big else 108)
        ramp = np.tile(np.linspace(0, 255, p1 - p0, dtype=np.uint8), (13, 1))
        g.im.paste(from_palette(ramp, self.cmap), (p0, tx - 7))
        for k in range(1, 4):
            px = p0 + (p1 - p0) * k / 4
            g.line((px, tx + 7, px, tx + 11), RULE, 1)
        g.text(p1 + 8, tx, "100", 18, SUB, "mono")
        g.text(p0 - 8, tx, "0.01", 18, SUB, "mono", "rm")

    def arrows(self, rec, i):
        sc = 3
        image = Image.new("RGBA", (self.w * sc, self.h * sc))
        draw = ImageDraw.Draw(image)
        idx = np.ix_(rec.ix, rec.iy)
        a, b = rec.ju[i][idx], rec.jv[i][idx]
        mag = np.hypot(a, b)
        length = rec.jscale * np.log1p(mag / FLOW_LIMIT)
        xs, ys = np.meshgrid(self.X(rec.au), self.Y(rec.av), indexing="ij")
        for ii, jj in zip(*np.where((length >= 5) & (rec.total[i][idx] >= FLOOR)), strict=True):
            x = xs[ii, jj]
            y = ys[ii, jj]
            if (x - self.X(CROSSING)) ** 2 + (y - self.Y(0)) ** 2 < 16**2:
                continue
            q = mag[ii, jj]
            dx, dy = a[ii, jj] / q, -b[ii, jj] / q
            L = length[ii, jj]
            # Equal physical lengths per pixel in u and v. Negative v
            # points downward in the image coordinate system.
            h = 0.5 * L
            head = min(8.0, 0.43 * L)
            side = 0.64 * head

            def pt(f, s=0.0, x=x, y=y, dx=dx, dy=dy):
                return (
                    round(sc * (x + f * dx - s * dy)),
                    round(sc * (y + f * dy + s * dx)),
                )

            shaft = [pt(-h), pt(h - 0.8)]
            wings = [pt(h - head, side), pt(h), pt(h - head, -side)]
            opacity = min(1, (L - 5) / 6)
            for color, size in [
                ((3, 13, 30, round(192 * opacity)), 4.6),
                ((251, 255, 255, round(255 * opacity)), 2.25),
            ]:
                draw.line(shaft, fill=color, width=round(sc * size))
                draw.line(wings, fill=color, width=round(sc * size), joint="curve")
        return image.resize((self.w, self.h), Image.Resampling.LANCZOS)

    def plot(self, canvas, rec, i):
        a = rec.total[i] if self.ch == 0 else rec.rho[i, self.ch]
        dens = map_coordinates(a, self.idx, order=1, mode="constant", cval=np.nan)
        obtained = dens.sum(dtype=float) * self.weight
        self.max_error = max(self.max_error, abs(obtained - self.expected[i]))
        if not np.isfinite(obtained) or self.max_error > 1.0e-3:
            raise ValueError("Check map quadrature")
        log = np.log10(np.maximum(dens, FLOOR))
        index = np.rint((log + 2) * 255 / 4).astype(np.uint8)
        pic = from_palette(index, self.cmap)
        dy, dx = np.gradient(log)
        d = abs(log - np.rint(log)) / np.maximum(1e-7, np.hypot(dx, dy))
        alpha = np.where(log > -1.5, 68 * np.exp(-1.5 * d**2), 0)
        pic.paste(
            Image.new("RGB", pic.size, "#e6f6ff"),
            (0, 0),
            Image.fromarray(alpha.astype(np.uint8)),
        )
        if self.ch == 0:
            # Display the detector position only on the total map.
            detector = ImageDraw.Draw(pic, "RGBA")
            for z in range(0, self.h, 15):
                x = round(self.X(CUT))
                detector.line((x, z, x, z + 8), fill=(255, 145, 195, 230), width=3)
            overlay = self.arrows(rec, i)
            pic.paste(overlay, (0, 0), overlay)
        canvas.im.paste(pic, (self.x, self.y))
        canvas.diamond(self.x + self.X(CROSSING), self.y + self.Y(0))


class Trace:
    """Population or net-flux chart with synchronized cursors."""

    def __init__(self, g, rec, x0, w, flux):
        self.x0 = x0
        self.w = w
        self.y0, self.y1 = 720, 916
        if flux:
            self.values = [rec.flux]
            self.colors = [ROSE]
            lo = 0.0 if rec.flux.min() > -0.001 else 0.1 * math.floor(10 * rec.flux.min())
            hi = 0.1 * math.ceil(10 * rec.flux.max())
            ticks = np.linspace(lo, hi, 5)
        else:
            self.values = [100 * rec.pop[:, j] for j in [1, 2]]
            self.colors = [CYAN, GOLD]
            lo, hi = 0, 100
            ticks = [0, 25, 50, 75, 100]
        self.x = x0 + w * rec.time / rec.time[-1]

        def Y(v):
            return self.y1 - (self.y1 - self.y0) * (v - lo) / (hi - lo)

        self.yy = [Y(z) for z in self.values]
        for t in ticks:
            y = Y(t)
            g.line((x0, y, x0 + w, y), RULE if t == 0 else GRID)
            g.text(x0 - 10, y, nice(t, 3) + ("" if flux else "%"), 18, SUB, "mono", "rm")
        for t in np.linspace(0, rec.time[-1], 6):
            x = x0 + w * t / rec.time[-1]
            g.line((x, self.y0, x, self.y1), GRID)
            g.text(x, self.y1 + 24, nice(t, 2), 18, SUB, "mono", "mm")
        g.text(x0 + w / 2, self.y1 + 58, "Time (fs)", 21, TEXT, "title", "mm")
        self.box = (x0 - 2, self.y0 - 7, x0 + w + 2, self.y1 + 7)
        plate = g.im.crop(self.box)
        sw, sh = plate.size
        for played in [False, True]:
            bg = plate.resize((sw * 3, sh * 3), Image.Resampling.NEAREST)
            draw = ImageDraw.Draw(bg)
            for yy, color in zip(self.yy, self.colors, strict=True):
                coords = list(zip(3 * (self.x - self.box[0]), 3 * (yy - self.box[1]), strict=True))
                ink = (
                    color
                    if played
                    else tuple(
                        round(0.36 * a + 0.64 * b)
                        for a, b in zip(
                            bytes.fromhex(color[1:]),
                            bytes.fromhex(GRID[1:]),
                            strict=True,
                        )
                    )
                )
                draw.line(coords, ink, width=11, joint="curve")
            bg = bg.resize((sw, sh), Image.Resampling.LANCZOS)
            if played:
                self.done = bg
            else:
                g.im.paste(bg, self.box[:2])

    def draw(self, g, i):
        a = round(self.x[i])
        g.im.paste(self.done.crop((0, 0, a - self.box[0], self.done.height)), self.box[:2])
        g.line((a, self.y0, a, self.y1), SUB, 2)
        for yy, color in zip(self.yy, self.colors, strict=True):
            g.dot(a, yy[i], 10, BG)
            g.dot(a, yy[i], 7, color)


class Film:
    def __init__(self, rec):
        self.rec = rec
        self.base = Image.new("RGB", (W, H), BG)
        g = Canvas(self.base)
        self.right = 1856
        g.text(62, 54, "BeH₂ nuclear probability current", 47, TEXT, "label")
        g.text(
            64,
            105,
            "GeneralDIA  ·  dev23     /     FCI · STO-3G     /     Three coupled A₁ singlets",
            23,
            SUB,
        )
        g.text(1643, 105, "Ground A₁", 21, SUB, "body", "rm")
        g.line((64, 139, self.right, 139), RULE, 2)
        self.planes = [
            Plane(rec, 124, 216, 800, 0),
            Plane(rec, 1034, 216, 352, 1),
            Plane(rec, 1504, 216, 352, 2),
        ]
        for plane, title in zip(
            self.planes,
            ["Total density and current", "Lower excited A₁", "Upper excited A₁"],
            strict=True,
        ):
            g.dot(plane.x + 8, 179, 7, plane.color)
            g.text(plane.x + 26, 179, title, 24 if plane.ch else 26, TEXT, "label")
            plane.axes(g)
        g.line((1000, 626, 1856, 626), RULE)
        g.text(1034, 669, "Electronic populations", 24, TEXT, "label")
        g.dot(1041, 974, 7, CYAN)
        g.text(1058, 974, "Lower", 17, SUB)
        g.dot(1311, 974, 7, GOLD)
        g.text(1328, 974, "Upper", 17, SUB)
        g.text(1504, 669, "Net flux", 24, TEXT, "label")
        self.population = Trace(g, rec, 1034, 352, False)
        self.flux = Trace(g, rec, 1504, 352, True)
        g.line((64, 1011, self.right, 1011), RULE)
        g.diamond(77, 1048)
        g.text(101, 1048, "Intersection at u = 1.821 Å", 20, SUB)
        g.line((403, 1038, 403, 1045), ROSE, 3)
        g.line((403, 1051, 403, 1059), ROSE, 3)
        g.text(422, 1048, "Flux across u = 1.825 Å", 20, SUB)
        g.line((700, 1035, 700, 1061), RULE)
        g.text(724, 1048, "Arrows follow the current with log-scaled length.", 20, SUB)
        g.line((1232, 1035, 1232, 1061), RULE)
        g.text(1256, 1048, "Shared log density in Å⁻²", 20, SUB)

    def frame(self, i):
        rec = self.rec
        g = Canvas(self.base.copy())
        g.text(self.right, 56, f"{rec.time[i]:.3f} fs", 44, GOLD, "mono", "rm")
        g.text(self.right, 105, f"{rec.pop[i, 0] * 1e6:.2f} ppm", 23, TEXT, "mono", "rm")
        g.line((64, 139, 64 + (self.right - 64) * rec.time[i] / rec.time[-1], 139), GOLD, 3)
        for plane in self.planes:
            plane.plot(g, rec, i)
            if plane.ch:
                g.text(
                    plane.x + plane.w,
                    179,
                    f"{100 * rec.pop[i, plane.ch]:.2f}%",
                    27,
                    plane.color,
                    "mono",
                    "rm",
                )
            else:
                g.text(plane.x + plane.w - 147, 179, "Beyond cut", 22, SUB, "body", "rm")
                g.text(
                    plane.x + plane.w,
                    179,
                    f"{100 * rec.beyond[i]:.2f}%",
                    27,
                    ROSE,
                    "mono",
                    "rm",
                )
        self.flux.draw(g, i)
        self.population.draw(g, i)
        g.text(self.right - 52, 669, f"{rec.flux[i]:+.4f}", 26, ROSE, "mono", "rm")
        g.text(self.right, 669, "fs⁻¹", 23, ROSE, "body", "rm")
        g.text(self.right, 1048, f"{100 * rec.mass[i]:.2f}% in view", 19, SUB, "mono", "rm")
        return g.im


def render(source, destination, frames, fps, stills_only, csv=None):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive playback rate")
    rec = Record(source)
    if csv is not None:
        rec.compare(csv)
    film = Film(rec)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if frames is None:
        frames = sorted({0, int(rec.flux.argmax()), int(rec.pop[:, 2].argmax()), rec.n - 1})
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
            "title=BeH2 nuclear probability current | GeneralDIA dev23",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(rec.n):
                    proc.stdin.write(capture(i).tobytes())
                    if i % 50 == 0:
                        print(f"{i + 1}/{rec.n} frames", flush=True)
            finally:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Video export failed")
    print("Max discrepancies in map integrals", *[p.max_error for p in film.planes])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE / "flow.npz")
    cli.add_argument("--csv", type=Path, help="Optional time_fs,p0,p1,p2 CSV")
    cli.add_argument("--output", type=Path, default=HERE / "BeH2-dev23.mp4")
    cli.add_argument("--fps", type=float, default=12)
    cli.add_argument("--frames", type=int, nargs="+")
    cli.add_argument("--stills-only", action="store_true")
    args = cli.parse_args()
    render(args.input, args.output, args.frames, args.fps, args.stills_only, args.csv)
