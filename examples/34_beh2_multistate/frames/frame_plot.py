"""Optional plot of physical frame coverage and the original dev21 ground-state trajectory."""

import matplotlib
import numpy as np
from frames import FLOOR, HERE, REFERENCE, design, polar, tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

BG, INK, TEXT, SUB = "#071120", "#0d2034", "#f1f6ff", "#b1c5dd"
GRID, RULE = "#233953", "#3b556e"
WHITE, CYAN, GOLD = "#ebf0ff", "#6de6e0", "#ffbf61"


def main():
    q, _, near, train, _, _, _ = design()
    with np.load(HERE / "frame_data.npz", allow_pickle=False) as d:
        s = d["single"][train]
    p = s @ polar(s)[0].transpose(0, 2, 1)
    r, b = np.linspace(1.02, 1.74, 241), np.linspace(-40, 40, 161)
    test = np.stack(np.meshgrid(r, b), axis=2).reshape(-1, 2)
    sv = np.concatenate([np.linalg.eigvalsh(tensor(p, t))[:, 0] for t in np.array_split(test, 20)])
    field = sv.reshape(len(b), len(r))
    time, weak, outside = np.loadtxt(HERE / "frame_mass.csv", delimiter=",", skiprows=1).T
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": TEXT,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.edgecolor": RULE,
            "axes.facecolor": INK,
            "axes.labelpad": 9,
            "figure.facecolor": BG,
            "axes.titleweight": "bold",
        }
    )
    fig = plt.figure(figsize=(15, 8.4), dpi=140)
    fig.text(
        0.063,
        0.941,
        "GENERALDIA    /    DEV22        •        BeH₂     /     FIVE SINGLETS",
        fontsize=11,
        fontweight="bold",
        color=CYAN,
    )
    fig.text(
        0.06,
        0.866,
        "Where does a single electronic reference lose coverage?",
        fontsize=24,
        fontweight="bold",
    )
    fig.text(
        0.062,
        0.811,
        "The white contour marks the 0.85 threshold from dev20. "
        "Warm colors show weaker projection onto the reference states.",
        fontsize=13,
        color=SUB,
    )
    ax = fig.add_axes((0.075, 0.272, 0.39, 0.415))
    t = fig.add_axes((0.575, 0.272, 0.39, 0.415))
    ax.set_title("Minimum overlap singular value", loc="left", pad=16, fontsize=16)
    t.set_title("Fraction of the dev21 nuclear packet", loc="left", pad=16, fontsize=16)
    cmap = LinearSegmentedColormap.from_list(
        "frame",
        [
            (0.0, "#872f64"),
            (0.49, "#e36940"),
            (0.724, "#ffce71"),
            (0.731, "#193659"),
            (1.0, "#34c6bd"),
        ],
    )
    im = ax.pcolormesh(r, b, field, cmap=cmap, vmin=0.45, vmax=1.0, shading="auto")
    ax.contour(r, b, field, levels=[FLOOR], colors=WHITE, linewidths=1.3)
    anchors = q[np.unique(near)]
    ax.scatter(
        *anchors.T,
        s=53,
        marker="s",
        color="none",
        edgecolor=WHITE,
        linewidth=1.3,
        label="15 local references",
    )
    ax.scatter(*REFERENCE, s=180, marker="*", color=WHITE, edgecolor=BG, label="Single reference")
    ax.set(
        xlim=(r[0], r[-1]),
        ylim=(-40, 40),
        xticks=r[::60],
        yticks=b[::40],
        xlabel="Be-H bond length (Å)",
        ylabel="Signed bend (°)",
    )
    ax.legend(
        ncol=2,
        frameon=False,
        fontsize=11,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.37),
        handletextpad=0.4,
    )
    cax = fig.add_axes((0.085, 0.089, 0.367, 0.016))
    cbar = fig.colorbar(
        im, cax=cax, orientation="horizontal", ticks=[0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
    )
    cbar.ax.tick_params(labelsize=10)
    t.set(
        xlim=(0.0, 80.0),
        ylim=(0.0, 0.2),
        xticks=np.arange(0, 81, 10),
        yticks=np.arange(0.0, 0.201, 0.05),
        xlabel="Time (fs)",
    )
    t.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    t.grid(color=GRID)
    t.set_axisbelow(True)
    t.fill_between(time, weak, color=GOLD, alpha=0.14)
    t.plot(time, weak, color=GOLD, linewidth=2.1, label="Below 0.85 inside the map")
    t.plot(time, outside, color=CYAN, linewidth=1.4, label="Outside the map")
    m = weak.argmax()
    t.scatter(time[m], weak[m], color=GOLD, edgecolor=BG, s=60, zorder=4)
    t.annotate(
        f"{weak[m]:.2%} at {time[m]:.2f} fs",
        (time[m], weak[m]),
        xytext=(18, 0.181),
        arrowprops=dict(arrowstyle="-", color=GOLD),
        color=GOLD,
        fontweight="bold",
        fontsize=12,
    )
    t.legend(
        ncol=2,
        frameon=False,
        fontsize=11,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.37),
        handletextpad=0.5,
    )
    fig.text(
        0.575,
        0.096,
        "The 15 local references cover all 546 tested geometries.",
        fontsize=12,
        color=TEXT,
    )
    fig.text(
        0.575,
        0.064,
        "The map and time trace use only the single reference.",
        fontsize=12,
        color=SUB,
    )
    fig.savefig(HERE / "BeH2-dev22-coverage.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
