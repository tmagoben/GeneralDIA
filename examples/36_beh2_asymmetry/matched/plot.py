"""Plot the matched-energy sweep and directed signal in the upper channel."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from audit import HERE, audit, read
from prepare import CI

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import PercentFormatter

BG = "#071220"
WHITE = "#f1f6ff"
TEXT = "#aec3d9"
GRID = "#24384f"
GOLD = "#ffcc70"
CYAN = "#6fe6de"
PINK = "#ff90ba"
GREY = "#c4cde0"


def draw(folder, out):
    audit(folder)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": WHITE,
            "axes.facecolor": BG,
            "axes.edgecolor": GRID,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.labelcolor": TEXT,
            "axes.labelpad": 7,
        }
    )
    fig = plt.figure(figsize=(16, 11), dpi=144, facecolor=BG)

    def text(x, y, s, n=12, color=WHITE, bold=False, right=False):
        fig.text(
            x,
            y,
            s,
            fontsize=n,
            color=color,
            fontweight="bold" if bold else "normal",
            ha="right" if right else "left",
        )

    text(
        0.065,
        0.953,
        "GENERALDIA     /     DEV24         •         BeH₂     /     COHERENT PREPARATION",
        12,
        CYAN,
        True,
    )
    text(
        0.065,
        0.896,
        "Changing the launch phase reverses the bend asymmetry",
        22,
        WHITE,
        True,
    )
    text(
        0.065,
        0.856,
        "Upper excited density at 5 fs    •    Three coupled singlets    •    "
        "Mean energy 11.64077 eV    •    0.01 Å grid",
        14,
        TEXT,
    )
    xpos = [0.077, 0.55]
    width = 0.384
    cmap = LinearSegmentedColormap.from_list(
        "upper", ["#0d1c31", "#203363", "#804773", "#ce634b", "#ffb15a", "#fff6ce"]
    )
    pair = [(-90, CYAN, "\u221290°"), (90, PINK, "+90°")]

    def data(angle):
        return read(folder / f"grid1_phi{angle}.csv")

    for x, (angle, c, label) in zip(xpos, pair, strict=True):
        a = data(angle)
        with np.load(folder / f"grid1_phi{angle}.npz") as f:
            u, v, d = f["u"], f["v"], f["upper_density"]
        text(x, 0.801, "Launch phase  " + label, 16, c, True)
        text(x + width, 0.801, f"Upper population   {a['p2'][-1]:.2%}", 13, WHITE, True, True)
        ax = fig.add_axes([x, 0.557, width, 0.226])
        pic = ax.imshow(
            d.T,
            extent=[u[0] - 0.005, u[-1] + 0.005, v[0] - 0.005, v[-1] + 0.005],
            origin="lower",
            aspect="auto",
            cmap=cmap,
            norm=LogNorm(0.001, 4),
            interpolation="nearest",
        )
        ax.plot(CI, 0, "D", color=BG, markeredgecolor=WHITE, markersize=7)
        ax.set(
            xlabel="Half H-H distance  u  (Å)",
            ylabel="Bend  v  (Å)",
            xlim=(1.4, 2.9),
            ylim=(-0.55, 0.55),
            xticks=[1.5, 1.8, 2.1, 2.4, 2.7],
            yticks=[-0.4, -0.2, 0, 0.2, 0.4],
        )
    ax = fig.add_axes([0.077, 0.455, 0.196, 0.011])
    cb = fig.colorbar(pic, cax=ax, orientation="horizontal", ticks=[0.001, 0.01, 0.1, 1, 4])
    cb.ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "4"])
    cb.ax.tick_params(labelsize=10)
    cb.minorticks_off()
    text(0.292, 0.453, "Density (Å⁻²)", 12, TEXT)
    text(0.55, 0.453, "◇   Electronic crossing at  u = 1.821 Å,  v = 0", 12, TEXT)

    def chart(x):
        ax = fig.add_axes([x, 0.142, width, 0.195])
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        return ax

    text(xpos[0], 0.372, "Upper population at 5 fs", 16, WHITE, True)
    ax = chart(xpos[0])
    angles = np.arange(0, 181, 30)
    old = read(HERE / "dev23_fixed.csv")[-1]
    s = old["initial_overlap"]
    phi = np.arange(181)
    c = np.cos(np.deg2rad(phi))
    w = (1 + s) * (1 + c) / (2 * (1 + s * c))
    fixed = w * old["inphase_p2"] + (1 - w) * old["antiphase_p2"]
    ax.plot(
        angles,
        [data(a)["p2"][-1] for a in angles],
        "o-",
        color=GOLD,
        lw=2.5,
        ms=8,
        mec=BG,
        label="Matched mean energy",
    )
    ax.plot(phi, fixed, ls="--", lw=2, color=GREY, label="Fixed momentum")
    ax.set(
        xlim=(-3, 183),
        ylim=(0.14, 0.28),
        xticks=angles,
        xticklabels=[str(a) + "°" for a in angles],
        yticks=[0.16, 0.2, 0.24, 0.28],
        xlabel="Relative launch phase",
    )
    ax.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=BG, framealpha=1, fontsize=11)
    text(xpos[1], 0.372, "Bend asymmetry across all three states", 16, WHITE, True)
    ax = chart(xpos[1])
    for angle, c, label in pair:
        a = data(angle)
        y = a["side_difference"]
        ax.plot(a["time_fs"], y, color=c, lw=2.6)
        ax.plot(5, y[-1], "o", ms=7, mec=BG, color=c)
        ax.text(5.12, y[-1], label, va="center", color=c, fontsize=12, fontweight="bold")
    ax.set(
        xlim=(0, 5.8),
        ylim=(-0.215, 0.215),
        xticks=np.arange(6),
        yticks=[-0.2, -0.1, 0, 0.1, 0.2],
        xlabel="Time (fs)",
    )
    ax.plot([0, 5], [0, 0], lw=1.5, ls="--", color=GREY)
    ax.text(5.12, 0, "Mix", va="center", color=GREY, fontsize=12, fontweight="bold")
    text(0.077, 0.044, "Gold points use a separate momentum for each phase.", 12, TEXT)
    text(
        0.55,
        0.044,
        "Asymmetry = P(v > 0) \u2212 P(v < 0). The mixture stays symmetric.",
        11.5,
        TEXT,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev24-matched.png")
    args = cli.parse_args()
    draw(args.folder, args.out)
