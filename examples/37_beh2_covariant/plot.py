"""Compare the four-state trajectory and successively enlarged Hamiltonians."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
BG, INK, MUTED, RULE = "#071220", "#f0f6ff", "#b2c8dd", "#263b51"
GOLD, TEAL, PINK, LAV = "#ffcb72", "#69e6de", "#ff90ba", "#c5b3ff"


def sign(x):
    return f"{x:+.1f}".replace("-", "\N{MINUS SIGN}")


def draw(folder, report, out):
    main = np.genfromtxt(folder / "main.csv", names=True, delimiter=",")
    coarse = np.genfromtxt(folder / "coarse.csv", names=True, delimiter=",")
    cases = json.loads(report.read_text(encoding="utf8"))["cases"]
    plt.rcParams.update(
        {
            "font.size": 12,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.facecolor": BG,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": RULE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(14, 10), facecolor=BG)

    def label(x, y, msg, size=13, color=INK, bold=False, **kwargs):
        fig.text(
            x, y, msg, fontsize=size, color=color, fontweight="bold" if bold else "normal", **kwargs
        )

    def line(y):
        fig.lines.append(Line2D([0.057, 0.957], [y, y], transform=fig.transFigure, c=RULE, lw=1))

    label(
        0.057,
        0.947,
        "GENERALDIA    /    DEV25              BeH₂    •    THREE NUCLEAR COORDINATES",
        12,
        TEAL,
        True,
    )
    label(0.055, 0.887, "Where does the wave packet go?", 30, INK, True)
    label(
        0.057,
        0.845,
        "Over 1.25 fs, the two lowest singlets together hold less than 0.06% of the packet.",
        15,
        MUTED,
    )
    line(0.816)
    label(0.057, 0.772, "The crossing pair", 18, INK, True)
    label(0.527, 0.772, "Population outside the pair", 18, INK, True)
    label(0.057, 0.737, "Rank 2", 13, TEAL, True)
    label(0.137, 0.737, "Rank 3", 13, GOLD, True)
    label(0.225, 0.737, "Native grid  ·  %", 12, MUTED)
    label(0.527, 0.737, "Ranks 0 + 1", 13, PINK, True)
    label(0.653, 0.737, "Parts per million of total probability", 12, MUTED)
    left = fig.add_axes([0.097, 0.503, 0.372, 0.202])
    right = fig.add_axes([0.568, 0.503, 0.373, 0.202])
    for ax in (left, right):
        ax.grid(axis="y", color=RULE)
        ax.set(xlim=(0, 1.25), xticks=np.arange(6) * 0.25, xlabel="Time  (fs)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.tick_params(pad=8)
        ax.xaxis.labelpad = 7
    for k, color in [("p2", TEAL), ("p3", GOLD)]:
        left.plot(main["time_fs"], main[k] * 100, c=color, lw=3)
        left.scatter(1.25, main[k][-1] * 100, c=color, s=46, zorder=3, clip_on=False)
    left.set(ylim=(0, 100), yticks=np.arange(6) * 20)
    y = (main["p0"] + main["p1"]) * 1.0e6
    right.plot(main["time_fs"], y, c=PINK, lw=2.7)
    right.fill_between(main["time_fs"], 0, y, color=PINK, alpha=0.09)
    right.plot(
        coarse["time_fs"], (coarse["p0"] + coarse["p1"]) * 1.0e6, c=MUTED, lw=1.25, ls=(0, (3, 4))
    )
    right.set(ylim=(0, 640), yticks=np.arange(5) * 150)
    i = y.argmax()
    right.scatter(main["time_fs"][i], y[i], s=39, c=PINK, zorder=3)
    right.annotate(
        f"{y[i]:.0f} ppm",
        (main["time_fs"][i], y[i]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color=PINK,
        fontweight="bold",
    )
    right.text(
        0.02, 0.86, "Dashed  ·  coarse grid", c=MUTED, transform=right.transAxes, fontsize=11
    )
    line(0.414)
    label(0.057, 0.365, "How each change shifts rank 3", 18, INK, True)
    label(
        0.057,
        0.330,
        "Successive changes to a fixed pair. All endpoints use the same refined measurement grid.",
        13,
        MUTED,
    )
    order = ["frozen", "pair_transport", "pair", "three", "main"]
    labels = [
        "Transport the pair",
        "Add the metric correction",
        "Include rank 1",
        "Include rank 0",
        "All changes combined",
    ]
    ax = fig.add_axes([0.36, 0.105, 0.49, 0.192])
    ax.set(ylim=(-0.58, 4.54), xlim=(-155, 265), xticks=[-100, 0, 100, 200], yticks=[])
    ax.grid(axis="x", color=RULE)
    ax.axvline(0, c=MUTED, lw=1.1)
    ax.axhline(0.53, c=RULE, lw=0.9)
    ax.tick_params(pad=6)
    ax.spines["bottom"].set_visible(False)
    for prefix, offset, color in [("coarse_", 0.09, LAV), ("", -0.09, GOLD)]:
        vals = [cases["coarse" if prefix and k == "main" else prefix + k]["p3"] for k in order]
        delta = np.r_[np.diff(vals), vals[-1] - vals[0]] * 1.0e6
        if np.max(delta) > 261 or np.min(delta) < -151:
            raise ValueError("Adjust axis limits")
        for j, (name, val) in enumerate(zip(labels, delta, strict=True)):
            pos = 4 - j
            if not prefix:
                ax.text(
                    -0.62,
                    pos,
                    name,
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontweight="bold" if j == 4 else "normal",
                    color=INK,
                    fontsize=13,
                )
            ax.plot([0, val], [pos + offset] * 2, lw=2.6, c=color)
            ax.scatter(val, pos + offset, s=48, c=color, zorder=4)
            ax.text(
                1.07 if prefix else 1.21,
                pos,
                sign(val),
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                color=color,
                fontsize=12,
                fontweight="bold",
            )
    ax.text(
        1.07, 4.65, "0.03 Å", color=LAV, ha="right", transform=ax.get_yaxis_transform(), fontsize=11
    )
    ax.text(
        1.21,
        4.65,
        "0.02 Å",
        color=GOLD,
        ha="right",
        transform=ax.get_yaxis_transform(),
        fontsize=11,
    )
    label(0.60, 0.047, "Change in rank 3 population at 1.25 fs  (ppm)", 12, MUTED, ha="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--report", type=Path, default=HERE / "projection" / "results" / "audit.json")
    cli.add_argument("--out", type=Path, default=HERE / "outputs" / "BeH2-dev25-comparison.png")
    args = cli.parse_args()
    draw(args.folder, args.report, args.out)
