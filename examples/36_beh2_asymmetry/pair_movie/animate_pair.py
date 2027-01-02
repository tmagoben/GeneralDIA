"""Render the two adiabatic marginal densities of a projected three-coordinate packet."""

import argparse
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080
BG, FG, SUB, GRID, RULE = "#071120", "#f1f6ff", "#b1c5dd", "#233953", "#3b556e"
AQUA, GOLD, PINK, LILAC = "#6de6e0", "#ffbf61", "#ff8eb9", "#b9acff"
COLORS = [AQUA, GOLD]
FONTS = HERE / "fonts" if (HERE / "fonts").exists() else HERE.parent / "movie" / "fonts"
PALETTES = [
    ["0d1b30", "124368", "147c9b", "0bb5b7", "71eade", "edfffb"],
    ["0d1b30", "4f3357", "a94754", "f68039", "ffd269", "fff6ce"],
]
MW, MH = 522, 324
UL, UR, MAXV = 1.40, 2.20, 0.28


@lru_cache
def font(size, kind="body"):
    name = {
        "body": "inter/Inter_400Regular.ttf",
        "bold": "inter/Inter_700Bold.ttf",
        "mono": "dm-mono/DMMono_400Regular.ttf",
    }[kind]
    return ImageFont.truetype(str(FONTS / name), size)


def palette(index):
    stops = np.array([list(bytes.fromhex(x)) for x in PALETTES[index]])
    return np.rint(
        np.column_stack([np.interp(np.linspace(0, 5, 256), np.arange(6), s) for s in stops.T])
    ).astype("uint8")


def raster(values, colors):
    pic = Image.fromarray(values)
    pic.putpalette(colors.tobytes())
    return pic.convert("RGB")


def read(path):
    with np.load(path) as f:
        u, v, a, t = (np.asarray(f[k], float) for k in ("u", "v", "a", "time"))
        w = f["weights"]
    if w.shape != (len(t), 2, len(u), len(v), len(a)) or np.min(w) < 0 or not np.isfinite(w).all():
        raise ValueError("Invalid wave packet archive")
    for x in (u, v, a, t):
        if not (x[1] > x[0] and np.isfinite(x).all() and np.allclose(np.diff(x), x[1] - x[0])):
            raise ValueError("Expected finite uniform axes")
    du, dv, da = (x[1] - x[0] for x in (u, v, a))
    uv = w.sum(axis=4, dtype=float)
    ua = w.sum(axis=3, dtype=float)
    del w
    p = uv.sum(axis=(2, 3))
    np.testing.assert_allclose(p, ua.sum(axis=(2, 3)), rtol=0, atol=1e-8)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=0, atol=2e-6)
    mu = np.einsum("tsuv,u->t", uv, u)
    mv = np.einsum("tsuv,v->t", uv, v)
    ma = np.einsum("tsua,a->t", ua, a)
    covered = []
    for m, z in [(uv, v), (ua, a)]:
        mask = (u[:, None] >= UL) & (u[:, None] <= UR) & (abs(z[None, :]) <= MAXV)
        covered.append(m[:, :, mask].sum(axis=(1, 2)))
    print("Min mass in plotted windows", np.min(covered, axis=1), "max population", p[:, 1].max())
    print("Final mean u,v,a", mu[-1], mv[-1], ma[-1])
    return (u, v, a, t, p, (mu - mu[0], mv, ma), uv / (du * dv), ua / (du * da), np.array(covered))


class Renderer:
    def __init__(self, path):
        self.u, self.v, self.a, self.t, self.p, self.means, self.uv, self.ua, self.cover = read(
            path
        )
        self.luts = [palette(i) for i in range(2)]
        self.coords = []
        for z in [self.v, self.a]:
            uu = np.linspace(UL, UR, MW)
            zz = np.linspace(MAXV, -MAXV, MH)
            self.coords.append(
                np.meshgrid((uu - self.u[0]) / np.diff(self.u)[0], (zz - z[0]) / np.diff(z)[0])
            )
        s = np.genfromtxt(HERE / "seam.csv", delimiter=",", names=True)
        self.rs = np.r_[-s["a_A"][:0:-1], s["a_A"]]
        self.us = np.r_[s["u_A"][:0:-1], s["u_A"]]
        self.high = max(2, int(np.ceil(np.log10(max(self.uv.max(), self.ua.max())))))
        self.low = -3
        print("Peak densities", self.uv.max(), self.ua.max(), "log limits", self.low, self.high)
        self.base = Image.new("RGB", (W, H), BG)
        self.image = self.base
        self.d = ImageDraw.Draw(self.base)
        self.text(58, 54, "BeH₂   /   Two excited electronic states", 46, FG, "bold")
        self.text(
            58,
            110,
            "3D nuclear dynamics   •   Exploratory local quasi-diabatic pair   •   FCI / STO-3G",
            26,
            SUB,
        )
        self.line((58, 146, 1862, 146), RULE, 2)
        self.line((1250, 170, 1250, 976), GRID, 2)
        for i, x in enumerate([116, 695]):
            self.text(x, 185, ["Lower channel", "Upper channel"][i], 30, COLORS[i], "bold")
            self.image.paste(
                raster(np.tile(np.arange(256, dtype="uint8"), (12, 1)), self.luts[i]).resize(
                    (MW - 20, 11)
                ),
                (x + 10, 554),
            )
            for j in range(self.low, self.high + 1):
                pos = x + 10 + (j - self.low) / (self.high - self.low) * (MW - 20)
                self.text(pos, 585, f"{10.0**j:g}", 17, SUB, "mono", "mm")
            for y in (216, 621):
                if i == 0:
                    for r in [-0.2, -0.1, 0, 0.1, 0.2]:
                        self.text(
                            x - 13, y + MH * (1 - r / MAXV) / 2, f"{r:.1f}", 18, SUB, "mono", "rm"
                        )
                if y == 621:
                    for r in (1.4, 1.6, 1.8, 2.0, 2.2):
                        self.text(
                            x + MW * (r - UL) / (UR - UL),
                            y + MH + 21,
                            f"{r:.1f}",
                            19,
                            SUB,
                            "mono",
                            "mm",
                        )
                    self.text(x + MW / 2, 1038, "Half H-H distance   u  (Å)", 22, FG, "bold", "mm")
        self.vertical(28, 391, "Bend   v  (Å)")
        self.vertical(28, 796, "Asymmetric stretch   a  (Å)")
        self.text(1300, 188, "Electronic populations", 30, FG, "bold")
        self.text(1300, 567, "Mean nuclear coordinates", 30, FG, "bold")
        self.text(1300, 932, "Marginal densities in Å⁻²", 24, FG, "bold")
        self.text(1300, 966, "Top row integrates over a. Bottom row integrates over v.", 20, SUB)
        self.text(1300, 1000, "White marks show the projected FCI crossing seam.", 20, SUB)
        self.text(1300, 1034, "Traces use the full grid. Δu is relative to the launch.", 20, SUB)

    def text(self, x, y, s, size, c=FG, style="body", anchor="lm"):
        self.d.text((round(x), round(y)), s, fill=c, font=font(size, style), anchor=anchor)

    def line(self, p, c, width=1):
        self.d.line(p, fill=c, width=width)

    def vertical(self, x, y, s):
        f = font(23, "bold")
        size = int(f.getlength(s)) + 12
        tmp = Image.new("RGB", (size, 40), BG)
        ImageDraw.Draw(tmp).text((size / 2, 20), s, font=f, anchor="mm", fill=FG)
        self.image.paste(tmp.transpose(Image.Transpose.ROTATE_90), (x - 20, round(y - size / 2)))

    def plot(self, i, y, series, colors, levels, percent):
        x, w, h = 1370, 480, 198

        def ym(val):
            return y + h * (levels[-1] - val) / (levels[-1] - levels[0])

        for val in levels:
            self.line((x, ym(val), x + w, ym(val)), GRID)
            txt = f"{val:.0%}" if percent else f"{val:.2f}"
            self.text(x - 13, ym(val), txt, 18, SUB, "mono", "rm")
        xs = x + w * (self.t - self.t[0]) / (self.t[-1] - self.t[0])
        for j in range(6):
            xt = x + w * j / 5
            self.line((xt, y, xt, y + h), GRID)
            self.text(
                xt, y + h + 21, f"{self.t[0] + np.ptp(self.t) * j / 5:.2f}", 17, SUB, "mono", "mm"
            )
        self.text(x + w / 2, y + h + 53, "Time  (fs)", 20, FG, "bold", "mm")
        self.line((xs[i], y, xs[i], y + h), SUB, 2)
        for z, c in zip(series, colors, strict=True):
            ys = ym(z)
            dim = tuple(int(b * 0.36) for b in bytes.fromhex(c[1:]))
            self.line(list(zip(xs, ys, strict=True)), dim, 3)
            if i:
                self.line(list(zip(xs[: i + 1], ys[: i + 1], strict=True)), c, 5)
            self.d.ellipse(
                (xs[i] - 7, ys[i] - 7, xs[i] + 7, ys[i] + 7), fill=c, outline=BG, width=2
            )

    def frame(self, i):
        self.image = self.base.copy()
        self.d = ImageDraw.Draw(self.image)
        self.text(1862, 57, f"{self.t[i]:.4f} fs", 43, GOLD, "mono", "rm")
        self.text(1862, 109, f"In view   {self.cover[:, i].min():.2%}", 22, SUB, "mono", "rm")
        for k, x in enumerate((116, 695)):
            self.text(x + MW, 185, f"{self.p[i, k]:.3%}", 28, COLORS[k], "mono", "rm")
            for row, (y, d) in enumerate([(216, self.uv), (621, self.ua)]):
                vals = map_coordinates(d[i, k], self.coords[row], order=1, mode="constant")
                idx = np.clip(
                    (np.log10(np.maximum(vals, 1e-9)) - self.low) * 255 / (self.high - self.low),
                    0,
                    255,
                )
                self.image.paste(raster(np.rint(idx).astype("uint8"), self.luts[k]), (x, y))
                self.d.rectangle((x, y, x + MW, y + MH), outline=RULE, width=1)
                xv = x + (self.us - UL) * MW / (UR - UL)
                yv = y + MH * (1 - self.rs / MAXV) / 2 if row else np.full(len(xv), y + MH / 2)
                self.line(list(zip(xv, yv, strict=True)), BG, 6)
                self.line(list(zip(xv, yv, strict=True)), FG, 2)
        for k, label in enumerate(["Lower", "Upper"]):
            self.text(1300 + 287 * k, 231, f"{label}  {self.p[i, k]:.2%}", 23, COLORS[k], "mono")
        self.plot(i, 261, self.p.T, COLORS, np.linspace(0, 1, 5), True)
        for k, (s, c) in enumerate(zip(["Δu", "v", "a"], [LILAC, PINK, GOLD], strict=True)):
            self.text(1300 + 195 * k, 610, f"{s} {self.means[k][i]:+.3f} Å", 20, c, "body")
        lo = min(-0.05, np.floor(np.min(self.means) * 20) / 20)
        hi = max(0.15, np.ceil(np.max(self.means) * 20) / 20)
        self.plot(i, 640, self.means, [LILAC, PINK, GOLD], np.arange(lo, hi + 0.01, 0.05), False)
        return self.image


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE.parent / "outputs" / "pair_movie.npz")
    cli.add_argument("--output", type=Path, default=HERE / "BeH2-dev24-pair.mp4")
    cli.add_argument("--stills-only", action="store_true")
    cli.add_argument("--csv", type=Path, help="Optional independent pair_main.csv check")
    args = cli.parse_args()
    rec = Renderer(args.input)
    if args.csv is not None:
        a = np.genfromtxt(args.csv, names=True, delimiter=",")
        data = [rec.t, rec.p[:, 0], rec.p[:, 1], rec.means[0], rec.means[1], rec.means[2]]
        expected = [
            a["time_fs"],
            a["p_lower"],
            a["p_upper"],
            a["u_A"] - a["u_A"][0],
            a["v_A"],
            a["a_A"],
        ]
        np.testing.assert_allclose(data, expected, atol=1e-6, rtol=0)
        print("Maximum trace discrepancy", np.max(abs(np.array(data) - expected)))
    t = len(rec.t)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    selected = {0, t // 2, int(rec.p[:, 1].argmax()), t - 1}
    for i in selected:
        rec.frame(i).save(args.output.with_name(f"{args.output.stem}-{i:04d}.png"))
    if args.stills_only:
        return
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "10",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(t):
            proc.stdin.write(rec.frame(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    main()
