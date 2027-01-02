"""Draw the main 3D observables and the numerical check on projected populations."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
BG = "#071220"
FG = "#F0F6FF"
MUTED = "#B1C7DB"
GRID = "#253951"
GOLD = "#FFCA71"
PINK = "#FF91BB"
AQUA = "#69E6DE"
LILAC = "#C5B3FF"


def draw(folder, dest):
    def table(name):
        return np.genfromtxt(
            folder / (name + ".csv"), names=True, dtype=None, encoding="utf8", delimiter=","
        )

    z = table("main")
    t = z["time_fs"]
    s = table("seam")[:7]
    q = table("project")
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
    fig = plt.figure(figsize=(16.4, 10.5), facecolor=BG, dpi=144)

    def text(x, y, st, c=FG, size=13, heavy=False):
        fig.text(x, y, st, fontsize=size, color=c, fontweight="bold" if heavy else "normal")

    text(
        0.058,
        0.952,
        "GENERALDIA     /     DEV24      •      BeH₂    /    THREE NUCLEAR COORDINATES",
        AQUA,
        12,
        True,
    )
    text(0.058, 0.892, "Unequal bonds shift the excited-state crossing", FG, 25, True)
    text(
        0.058,
        0.848,
        "Ground-state motion over 40 fs and a separate two-state passage over 1.25 fs",
        MUTED,
        14,
    )

    def panel(col, row, heading, note):
        x, y = 0.085 + 0.47 * col, 0.543 - 0.413 * row
        text(x, y + 0.227, heading, FG, 16, True)
        text(x, y + 0.191, note, MUTED, 12)
        ax = fig.add_axes([x, y, 0.37, 0.169])
        ax.grid(axis="y", color=GRID)
        ax.spines[:].set_visible(False)
        return ax

    def legend(ax, pos="upper right"):
        ax.legend(
            frameon=False,
            ncol=2,
            loc=pos,
            bbox_to_anchor=(1, 1.23),
            fontsize=11,
            handlelength=1.5,
            borderaxespad=0,
        )

    ax = panel(0, 0, "Mean bond lengths (Å)", "The longer bond switches six times.")
    for k, name, c in [("plus_A", "Right", GOLD), ("minus_A", "Left", PINK)]:
        ax.plot(t, z[k], lw=2.7, c=c, label=name)
    ax.set(xlim=(0, 40), ylim=(1.2, 1.5), xlabel="Time (fs)")
    legend(ax)
    ax = panel(1, 0, "Asymmetric stretch purity", "Unity for product states")
    ax.plot(t, table("separable")["axial_purity"], lw=2, c=LILAC, ls="--", label="Separable")
    ax.plot(t, z["axial_purity"], lw=2.5, c=AQUA, label="Coupled")
    ax.set(
        xlim=(0, 40), ylim=(0.9, 1.006), yticks=[0.90, 0.925, 0.95, 0.975, 1], xlabel="Time (fs)"
    )
    legend(ax)
    ax = panel(0, 1, "Crossing position  u  (Å)", "Direct FCI solutions at zero bend")
    ax.plot(s["a_A"], s["u_A"], lw=2.5, c=AQUA, marker="o", ms=7, mec=BG)
    ax.set(
        xlim=(-0.01, 0.25),
        ylim=(1.805, 1.823),
        xticks=s["a_A"],
        yticks=[1.805, 1.81, 1.815, 1.82],
        xlabel="Axial displacement  a  (Å)",
    )
    ax.text(0.005, 1.807, "Shift at 0.24 Å     \u22120.0141 Å", fontsize=12, color=AQUA)
    ax = panel(1, 1, "Upper population at 1.25 fs", "Same mean energy")
    for label, name, c in [("main", "Displaced", GOLD), ("matched", "Centered", PINK)]:
        x = q[q["case"] == label]
        ax.plot(np.arange(len(x)), x["p_upper"], lw=2.5, c=c, marker="o", ms=6, mec=BG, label=name)
    ax.set(
        xticks=np.arange(len(x)),
        xticklabels=[str(int(y)) for y in x["nu"][:-1]] + ["336*"],
        ylim=(0.544, 0.5495),
        xlabel="Intervals along u for population measurement",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    legend(ax)
    text(0.083, 0.021, "FCI / STO-3G    •    Fixed H-H orientation", MUTED, 11)
    text(0.553, 0.021, "* Final check increases the axial grid from 64 to 96 intervals.", MUTED, 11)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev24-stretch.png")
    args = cli.parse_args()
    draw(args.folder, args.out)
