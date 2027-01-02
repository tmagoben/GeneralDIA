"""Plot the adiabatic strip probability and phase contrast at 3 fs."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from refine import HERE

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BG = "#071220"
FG = "#eff6ff"
MUTED = "#adc3da"
AQUA = "#6ae6df"
GOLD = "#ffcb72"
GRID = "#233951"
VIOLET = "#bfb2ff"


def draw(folder, dest):
    ref = np.genfromtxt(
        HERE / "data" / "dev23.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    )
    p = []
    for label in ["berry", "positive"]:
        curve = [ref["strip"][(ref["label"] == label + "2") & (ref["time_fs"] == 3)][0]]
        for d in [2, 3, 4]:
            a = np.genfromtxt(folder / f"{label}{d}_12.csv", names=True, delimiter=",")
            if abs(a["time_fs"][-1] - 3) > 1e-12 or a["edge"].max() >= 1e-5:
                raise ValueError("Check time and edge occupancy")
            curve.append(a["strip"][-1])
        p.append(np.asarray(curve) * 100)
    delta = p[1] - p[0]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "text.color": FG,
            "axes.labelcolor": MUTED,
            "axes.facecolor": BG,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(15.6, 8.8), dpi=144, facecolor=BG)

    def text(x, y, msg, size=13, colour=FG, bold=False):
        fig.text(x, y, msg, fontsize=size, color=colour, fontweight="bold" if bold else "normal")

    text(
        0.056,
        0.928,
        "GENERALDIA     /     DEV24          •          BeH₂    /    GEOMETRIC PHASE",
        12,
        AQUA,
        True,
    )
    text(0.056, 0.85, "The central dip survives a fourfold refinement of the grid", 24, FG, True)
    text(
        0.056,
        0.793,
        "At 3 fs, less probability reaches the centerline with a π phase. "
        "The control is more sensitive to grid spacing.",
        14,
        MUTED,
    )
    text(0.077, 0.697, "Probability in the central strip", 16, FG, True)
    text(0.58, 0.697, "Zero phase minus π phase", 16, FG, True)
    for k, x in enumerate([0.077, 0.58]):
        ax = fig.add_axes([x, 0.23, 0.37, 0.40])
        ax.set_xticks(np.arange(1, 5), ["0.020", "0.010", "0.00667", "0.005"])
        ax.set_xlim(0.78, 4.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(pad=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlabel("Grid spacing (Å)", labelpad=13)
        if k == 0:
            ax.set_ylim(0, 6.3)
            ax.set_yticks([0, 2, 4, 6])
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            for values, c in zip(p, [AQUA, GOLD], strict=True):
                ax.plot(np.arange(1, 5), values, lw=2.7, color=c, ms=9, marker="o", mec=BG)
                for j, val in enumerate(values):
                    dy = 0.39 if c == AQUA else -0.74
                    ax.text(j + 1, val + dy, f"{val:.3f}%", ha="center", color=c, fontsize=12)
            ax.text(1, 2.67, "Zero phase", color=GOLD, fontweight="bold", fontsize=13)
            ax.text(1, 1.91, "π phase", color=AQUA, fontweight="bold", fontsize=13)
        else:
            ax.set_ylim(3.5, 5.3)
            ax.set_yticks([3.5, 4.0, 4.5, 5.0])
            ax.plot(np.arange(1, 5), delta, lw=2.7, color=VIOLET, ms=9, marker="o", mec=BG)
            for j, val in enumerate(delta):
                ax.text(
                    j + 1 + (0.09 if j == 1 else 0),
                    val + 0.107,
                    f"{val:.3f}",
                    ha="center",
                    color=VIOLET,
                    fontsize=12,
                )
            ax.set_ylabel("Percentage points", labelpad=11)
    text(
        0.056,
        0.074,
        "One adiabatic sheet    •    FCI/STO-3G near the crossing    •    "
        "Finer grids interpolate the outer potential and metric.",
        12,
        MUTED,
    )
    text(
        0.056,
        0.033,
        "Strip bounds     1.941 < u < 2.301 Å    and    |v| < 0.06 Å.      "
        "Lines connect sampled spacings. No extrapolation to zero spacing.",
        12,
        MUTED,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev24-core.png")
    args = cli.parse_args()
    draw(args.folder, args.out)
