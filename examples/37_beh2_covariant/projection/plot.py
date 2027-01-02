"""Plot the matched-energy contrast at fixed terminal wavefunctions."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audit import read_cases
from matplotlib.ticker import MaxNLocator
from refine import HERE, MESHES

BG, WHITE, MUTED, GOLD, TEAL, LAVENDER = (
    "#071220",
    "#f0f6ff",
    "#b2c8dd",
    "#ffcb72",
    "#69e6de",
    "#c5b3ff",
)


def signed(x):
    return f"{x:+.3f}".replace("-", "\u2212")


def draw(folder, out):
    cases = read_cases(folder / "populations.csv")
    left, right = cases["main"], cases["matched"]

    def contrast(key, col="p_upper"):
        return (left[key][col] - right[key][col]) * 100

    last = ("dev24", "midpoint", *MESHES[-1])
    first = "p_upper_direct" if "p_upper_direct" in left[last] else "p_upper_native"
    native = contrast(last, first)
    delta = contrast(last)
    fig = plt.figure(figsize=(12.45, 5.5), facecolor=BG)

    def label(x, y, text, size=10, color=MUTED, weight="normal", align="left"):
        fig.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            fontweight=weight,
            ha=align,
            va="center",
            fontfamily="DejaVu Sans",
        )

    label(0.046, 0.918, "How the measurement grid changes ΔP₃", 21, WHITE, "bold")
    label(
        0.047,
        0.838,
        "BeH₂   /   Displaced minus centered   /   Matched mean energy   /   1.25 fs",
        12,
    )
    ax = fig.add_axes([0.089, 0.202, 0.616, 0.465], facecolor=BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#2b3c51", lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=7)
    ax.axhline(0, color="#73869d", lw=1)
    x = np.arange(len(MESHES) + 1)
    for rule, style, symbol, color in (
        ("interior", "--", "s", LAVENDER),
        ("midpoint", "-", "o", TEAL),
    ):
        vals = [contrast(("dev24", rule, *grid)) for grid in MESHES]
        ax.plot(
            x,
            [native, *vals],
            color=color,
            lw=1.7,
            marker=symbol,
            ls=style,
            ms=6,
            markeredgecolor=BG,
            markeredgewidth=0.8,
            label=rule.title(),
            zorder=4,
        )
    ax.plot(
        0,
        native,
        "D",
        color=GOLD,
        markeredgecolor=BG,
        markeredgewidth=0.8,
        ms=9,
        label="Native grid",
        zorder=5,
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_ylabel("ΔP₃  (percentage points)", color=WHITE, fontsize=11, labelpad=10)
    ax.set_xlim(-0.38, len(x) - 0.62)
    ax.margins(y=0.15)
    source = tuple(int(left[last][k]) for k in ("source_u", "source_v", "source_a"))
    labels = [f"{u} \u00d7 {v}\n\u00d7 {a}" for u, v, a in (source, *MESHES)]
    ax.set_xticks(x, labels, fontsize=9)
    ax.get_xticklabels()[0].set_color(GOLD)
    ax.set_xlabel(
        "Measurement intervals along u \u00d7 v \u00d7 a", color=MUTED, fontsize=10, labelpad=9
    )
    handles, texts = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        texts[::-1],
        loc="lower left",
        bbox_to_anchor=(0, 1.018),
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor=WHITE,
    )
    fig.add_artist(plt.Line2D([0.739, 0.739], [0.125, 0.756], color="#304760", lw=1))
    label(0.768, 0.72, "Finest midpoint grid", 13, WHITE, "bold")
    label(0.768, 0.627, "Displaced P₃")
    label(0.953, 0.627, f"{100 * left[last]['p_upper']:.3f}%", 12, WHITE, align="right")
    label(0.768, 0.552, "Centered P₃")
    label(0.953, 0.552, f"{100 * right[last]['p_upper']:.3f}%", 12, WHITE, align="right")
    label(0.768, 0.41, signed(delta), 26, TEAL, "bold")
    label(0.769, 0.329, "percentage points", 11, TEAL)
    label(0.769, 0.205, f"Native grid   {signed(native)} pp", 11, GOLD)
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE / "results")
    cli.add_argument("--out", type=Path, default=HERE / "refinement.png")
    args = cli.parse_args()
    draw(args.folder, args.out)
