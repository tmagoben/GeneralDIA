"""Visualize peak transfer and full matched-energy trajectories on the dev22 grid2 mesh."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
BG = "#071220"
GRID = "#24384F"
WHITE = "#F1F7FF"
MUTED = "#ACC1D8"
CYAN = "#69E6DE"
GOLD = "#FFCB72"
LILAC = "#C2B1FF"


def draw(folder, dest):
    data = np.genfromtxt(
        folder / "summary.csv", names=True, dtype=None, encoding="utf-8", delimiter=","
    )
    traces = np.genfromtxt(
        folder / "traces.csv", names=True, dtype=None, encoding="utf-8", delimiter=","
    )
    summary = {x["case"]: x for x in data}
    fixed = [k for k in summary if k.startswith("fixed_")]
    matched = [s.replace("fixed_", "matched_") if s != "fixed_02" else s for s in fixed]
    for label in fixed + matched:
        if summary[label]["peak_time_fs"] > 4.0 or summary[label]["max_edge_through_peak"] >= 1e-5:
            raise ValueError("Review the peak times and edge warning before plotting")
    for series in (fixed, matched):
        if np.any(np.diff([summary[k]["peak_upper"] for k in series]) >= 0):
            raise ValueError("Review the monotonicity claim in this figure")
    fig = plt.figure(figsize=(15.6, 8.8), dpi=144, facecolor=BG)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": WHITE,
            "axes.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titleweight": "bold",
            "axes.labelpad": 10,
            "axes.titlecolor": WHITE,
            "axes.titlesize": 16,
        }
    )
    fig.text(
        0.060,
        0.92,
        "GENERALDIA     /     DEV23          •          BeH₂      /      LAUNCH GEOMETRY",
        color=CYAN,
        weight="bold",
        size=11.5,
    )
    fig.text(
        0.060,
        0.842,
        "A larger bending offset reduces transfer to the upper sheet",
        size=25,
        weight="bold",
    )
    fig.text(
        0.060,
        0.785,
        "All packets enter on the lower excited A₁ sheet. "
        "The offset measures transverse displacement from the linear geometry.",
        size=13,
        color=MUTED,
    )
    left = fig.add_axes([0.075, 0.255, 0.388, 0.355])
    right = fig.add_axes([0.573, 0.255, 0.34, 0.355])

    def axes(ax):
        ax.set_ylim(0, 0.50)
        ax.set_yticks(np.arange(0, 0.51, 0.10))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", length=0, pad=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", lw=0.9, color=GRID)
        ax.set_axisbelow(True)

    for ax in (left, right):
        axes(ax)
    fig.text(0.075, 0.695, "Peak upper population", weight="bold", size=16)
    fig.text(0.573, 0.695, "Transfer at matched energy", weight="bold", size=16)
    left.set_xlim(-0.004, 0.207)
    left.set_xticks(
        [0, 0.02, 0.06, 0.10, 0.14, 0.18], ["0", "0.02", "0.06", "0.10", "0.14", "0.18"]
    )
    left.set_xlabel("Initial bending offset  $v_0$  (Å)")
    right.set_xlim(0, 5.0)
    right.set_xlabel("Time  (fs)")
    right.set_xticks(np.arange(0, 6, 1))
    for rows, color, style, marker, dy, label in [
        (fixed, CYAN, (0, (4, 2)), "o", -8, "Fixed momentum"),
        (matched, GOLD, "-", "D", 8, "Matched energy"),
    ]:
        x = [summary[k]["v0_A"] for k in rows]
        y = [summary[k]["peak_upper"] for k in rows]
        left.plot(
            x,
            y,
            linestyle=style,
            marker=marker,
            ms=7.4,
            mec=BG,
            mew=1.2,
            lw=2.3,
            color=color,
            label=label,
        )
        left.annotate(
            f"{100 * y[-1]:.1f}%",
            (x[-1], y[-1]),
            xytext=(9, dy),
            textcoords="offset points",
            va="center",
            ha="left",
            weight="bold",
            color=color,
            size=12,
            clip_on=False,
        )
    left.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.004, 1.035),
        ncol=2,
        handlelength=2.3,
        labelcolor="linecolor",
        columnspacing=1.6,
        borderaxespad=0,
        fontsize=11.7,
    )
    target = summary["fixed_02"]["initial_energy_eV"]
    fig.text(0.573, 0.647, f"Initial mean energy fixed at {target:.5f} eV", size=12, color=MUTED)
    for key, c in [("matched_00", GOLD), ("matched_10", LILAC), ("matched_18", CYAN)]:
        series = traces[traces["case"] == key]
        x, y = series["time_fs"], series["p2"]
        j = np.argmax(y)
        right.plot(x, y, lw=2.5, color=c)
        right.scatter(x[j], y[j], s=59, color=c, edgecolor=BG, lw=1.3, zorder=3)
        right.annotate(
            f"{summary[key]['v0_A']:.2f} Å",
            (5, y[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=c,
            weight="bold",
            size=12,
        )
    fig.add_artist(
        plt.Line2D([0.06, 0.944], [0.126, 0.126], color=GRID, lw=1, transform=fig.transFigure)
    )
    fig.text(
        0.06,
        0.083,
        "Fixed momentum uses 18 a.u. Matching the mean energy changes the momentum "
        "from 17.99 to 19.01 a.u.",
        size=11.7,
        color=MUTED,
    )
    fig.text(
        0.06,
        0.047,
        "All peaks occur before 4 fs and pass the boundary check. "
        "Lines connect sampled launches. The three-state FCI/STO-3G grid spacing is 0.02 Å.",
        size=11.1,
        color=MUTED,
    )
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "BeH2-dev23-launches.png")
    opts = cli.parse_args()
    draw(opts.results, opts.out)
