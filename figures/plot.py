"""Validation bits per character after cut three.

Rebuild from the repository root in an isolated Python 3.11 environment:

    python -m pip install matplotlib==3.11.2 seaborn==0.13.2 pandas==2.3.3
    python -m figures.plot
"""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/recovery.svg"
FIGURE_TITLE = "Validation bits per character after cut three"
INK, MUTED = "#182d41", "#44596a"
BLUE, RUST = "#135d86", "#af481c"


def style():
    """Consistent print scales and deterministic SVG identifiers."""
    sns.set_theme(
        context="paper",
        style="ticks",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#92a2ad",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 10,
            "grid.color": "#dce4e9",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "language-results",
            "savefig.facecolor": "white",
        },
    )


def heading(fig, note):
    fig.text(0.04, 0.94, FIGURE_TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(0.04, 0.94 - 0.35 / fig.get_figheight(), note, va="top", fontsize=10, color=MUTED)


def plot():
    raw = pd.read_csv(ROOT / "results/epochs.csv")
    final = raw[raw.stage == "final"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.08))
    fig.subplots_adjust(left=0.086, right=0.97, bottom=0.169, top=0.642, wspace=0.22)
    heading(
        fig,
        "Tiny Shakespeare   ·   Inherited positions   ·   Mean and range across seeds 42–44   ·   Lower is better",
    )
    for rule, color in [("L1", BLUE), ("Taylor", RUST)]:
        for policy, desc, ls in [("keep", "continue", "-"), ("rewind", "rewind", (0, (4, 2)))]:
            run = final[final.method == f"{rule}-{policy}"]
            matrix = run.pivot(index="epoch", columns="parent", values="valid_bpc").sort_index()
            if (
                list(matrix.columns) != [42, 43, 44]
                or list(matrix.index) != list(range(1, 91))
                or matrix.isna().any().any()
            ):
                raise ValueError("Incomplete final recovery trajectory")
            x = matrix.index.to_numpy()
            for ax in axes:
                ax.fill_between(
                    x,
                    matrix.min(axis=1).to_numpy(),
                    matrix.max(axis=1).to_numpy(),
                    color=color,
                    alpha=0.16,
                    lw=0,
                )
                ax.plot(
                    x, matrix.mean(axis=1), ls=ls, color=color, lw=1.7, label=f"{rule} · {desc}"
                )
    axes[0].set(
        xlim=(1, 90),
        ylim=(1.98, 4.20),
        xticks=[1, 15, 30, 45, 60, 75, 90],
        yticks=[2, 2.5, 3, 3.5, 4],
        ylabel="Validation bits per character",
    )
    axes[1].set(
        xlim=(40, 90),
        ylim=(2.01, 2.30),
        xticks=[40, 50, 60, 70, 80, 90],
        yticks=[2.05, 2.10, 2.15, 2.20, 2.25, 2.30],
    )
    for ax, title in zip(axes, ["(a)  Full recovery", "(b)  Epochs 40–90"], strict=True):
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlabel("Epoch after the final cut")
        ax.tick_params(length=3, pad=4)
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.5, 0.765),
        columnspacing=1.5,
        handlelength=2.3,
    )
    return fig


def main():
    style()
    fig = plot()
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Date": None, "Title": FIGURE_TITLE, "Creator": "Matplotlib and Seaborn"},
    )
    plt.close(fig)
    # Matplotlib leaves spaces after SVG path segments. Keep the output diff-friendly.
    OUT.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
