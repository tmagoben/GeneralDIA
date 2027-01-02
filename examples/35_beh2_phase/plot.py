"""Compare geometric sign transport with a separate coherent launch experiment."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from validate import CI, HERE, read

BG = "#071220"
FG = "#f0f6ff"
MUTED = "#b2c8dd"
GRID = "#29405a"
GOLD = "#ffcb72"
AQUA = "#69e6de"
PINK = "#ff90ba"
GREY = "#b3c5dc"


def draw(folder, dest):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": FG,
            "axes.facecolor": BG,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": MUTED,
            "axes.labelpad": 7,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(16, 11.4), facecolor=BG, dpi=144)

    def title(x, y, s, n=13, c=FG, bold=False, ha="left"):
        fig.text(x, y, s, fontsize=n, color=c, fontweight="bold" if bold else "normal", ha=ha)

    title(
        0.06,
        0.952,
        "GENERALDIA     /     DEV23        •        BeH₂     /     PHASE AND INTERFERENCE",
        12,
        AQUA,
        True,
    )
    title(0.06, 0.899, "A geometric phase depletes the center of the outgoing packet", 23, FG, True)
    title(
        0.06,
        0.861,
        "Lower excited sheet at 3 fs    •    Same potential, metric "
        "correction and incoming packet    •    0.01 Å grid",
        14,
        MUTED,
    )
    colors = LinearSegmentedColormap.from_list(
        "flux", ["#0b192b", "#17345d", "#31569c", "#1295ad", "#55dfce", "#fff3be"]
    )
    charts = [0.077, 0.555]
    width = 0.375
    for x, label, text, color in zip(
        charts,
        ["berry", "positive"],
        ["Electronic loop phase π", "Zero-phase control"],
        [AQUA, GOLD],
        strict=True,
    ):
        data = read(folder / f"{label}1.csv")
        if data["edge"][:121].max() >= 1e-5:
            raise ValueError("Check the boundary")
        with np.load(folder / f"{label}1_3fs.npz") as f:
            u, v, d = f["u"], f["v"], f["density"]
        title(x, 0.804, text, 15, FG, True)
        title(x + width, 0.804, f"{100 * data['strip'][120]:.2f}% in box", 14, color, True, "right")
        ax = fig.add_axes([x, 0.553, width, 0.232])
        img = ax.imshow(
            d.T,
            extent=[u[0] - 0.005, u[-1] + 0.005, v[0] - 0.005, v[-1] + 0.005],
            cmap=colors,
            norm=LogNorm(0.01, 16),
            aspect="auto",
            origin="lower",
            interpolation="nearest",
        )
        ax.plot(CI, 0, "D", markersize=7, markeredgecolor="white", markeredgewidth=1.4, color=BG)
        ax.add_patch(
            Rectangle(
                (CI + 0.12, -0.06),
                0.36,
                0.12,
                edgecolor=GOLD,
                linewidth=1.8,
                linestyle=(0, (4, 2)),
                facecolor="none",
            )
        )
        ax.set(
            xlim=(1.25, 2.65),
            ylim=(-0.35, 0.35),
            xticks=np.arange(1.4, 2.61, 0.2),
            yticks=[-0.3, -0.15, 0, 0.15, 0.3],
            xlabel="Half H-H distance  u  (Å)",
            ylabel="Bend  v  (Å)",
        )
    ax = fig.add_axes([0.077, 0.457, 0.145, 0.011])
    cb = fig.colorbar(img, cax=ax, orientation="horizontal", ticks=[0.01, 0.1, 1, 10])
    cb.ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    cb.ax.tick_params(labelsize=10)
    cb.minorticks_off()
    title(0.232, 0.455, "Density (Å⁻²)", 12, MUTED)
    title(0.355, 0.455, "◇  Intersection", 12, FG)
    title(0.555, 0.455, "Dashed box     |v| < 0.06 Å,   1.941 < u < 2.301 Å", 12, GOLD)
    for i, x in enumerate(charts):
        ax = fig.add_axes([x, 0.143, width, 0.19])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_xlabel("Time (fs)")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if not i:
            title(x, 0.377, "Probability inside the box", 16, FG, True)
            title(x, 0.346, "One sheet   /   Geometric phase", 12, MUTED)
            ax.set(
                xlim=(0, 3.6), ylim=(0, 0.06), yticks=np.arange(0, 0.061, 0.02), xticks=[0, 1, 2, 3]
            )
            for name, c, tag in [("berry", AQUA, "π"), ("positive", GOLD, "0")]:
                for stride in (2, 1):
                    a = read(folder / f"{name}{stride}.csv")
                    y = a["strip"][:121]
                    ax.plot(
                        a["time_fs"][:121],
                        y,
                        color=c,
                        lw=2.6 if stride == 1 else 1.6,
                        alpha=1 if stride == 1 else 0.7,
                        ls="-" if stride == 1 else (0, (3, 3)),
                    )
                ax.plot(3, y[-1], "o", ms=7, mec=BG, color=c)
                ax.text(
                    3.1, y[-1], f"{tag} rad", va="center", fontsize=12, color=c, fontweight="bold"
                )
            ax.text(
                0.02,
                0.83,
                "Solid   0.01 Å\nDash   0.02 Å",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=11,
                va="top",
                linespacing=1.5,
            )
        else:
            title(x, 0.377, "Upper electronic population", 16, FG, True)
            title(x, 0.346, "Three sheets   /   Relative phase of two launches", 12, MUTED)
            a = read(folder / "interference1.csv")
            ax.set(xlim=(0, 6.23), ylim=(0, 0.30), yticks=[0, 0.1, 0.2, 0.3], xticks=np.arange(6))
            for name, c, tag in [
                ("inphase", GOLD, "0"),
                ("mixture", GREY, "Mix"),
                ("antiphase", PINK, "π"),
            ]:
                y = a[name + "_p2"]
                ax.plot(a["time_fs"], y, color=c, lw=2.6, ls="--" if name == "mixture" else "-")
                ax.plot(5, y[-1], "o", ms=7, mec=BG, color=c)
                ax.text(
                    5.1,
                    y[-1],
                    f"{tag}   {y[-1]:.1%}",
                    va="center",
                    fontsize=11,
                    color=c,
                    fontweight="bold",
                )
    title(0.077, 0.049, "Both curves stop before the boundary warning.", 12, MUTED)
    title(0.555, 0.049, "Launches at ±0.14 Å. Mean energy varies with relative phase.", 11.5, MUTED)
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev23-phase.png")
    args = cli.parse_args()
    draw(args.folder, args.out)
