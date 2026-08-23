#!/usr/bin/env python3
"""Plot the paper's actual and surrogate effective-complexity summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from plot_style import apply_paper_style  # noqa: E402


ORDER = ("depolarizing", "bitflip", "ampl_damp", "phase_damp")
LABELS = {
    "depolarizing": "Depolarizing",
    "bitflip": "Bit flip",
    "ampl_damp": "Amplitude damping",
    "phase_damp": "Phase damping",
}
COLORS = {
    "depolarizing": "#0072B2",
    "bitflip": "#CC79A7",
    "ampl_damp": "#D55E00",
    "phase_damp": "#009E73",
}
MARKERS = {
    "depolarizing": "o",
    "bitflip": "s",
    "ampl_damp": "D",
    "phase_damp": "^",
}


def plot_kind(kind: str, output: Path) -> None:
    table = pd.read_csv(
        ROOT / "data" / "four_qubit" / "fig02" / f"{kind}_summary.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.25))
    for noise in ORDER:
        frame = table.loc[table["noise_type"].eq(noise)].sort_values("beta")
        x = frame["beta"].to_numpy()
        color = COLORS[noise]
        axes[0].plot(
            x,
            frame["d_eff_mean"],
            color=color,
            marker=MARKERS[noise],
            markersize=3.8,
            label=LABELS[noise],
        )
        axes[0].fill_between(
            x,
            frame["d_eff_mean"] - frame["d_eff_std"],
            frame["d_eff_mean"] + frame["d_eff_std"],
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        axes[1].errorbar(
            frame["s2_g_eff"],
            frame["normalized_mean"],
            yerr=frame["normalized_std"],
            color=color,
            marker=MARKERS[noise],
            markerfacecolor="white",
            linestyle="none",
            markersize=3.8,
            elinewidth=0.55,
            capsize=1.0,
        )
    axes[0].set_xscale("symlog", linthresh=1e-4)
    axes[0].set_xlabel(r"Noise rate $\beta$")
    axes[0].set_ylabel(r"Effective model complexity $d_{\rm eff}$")
    guide = np.linspace(0, 1, 200)
    axes[1].plot(guide, guide, "--", color="0.45", linewidth=1.0)
    axes[1].set_xlabel(r"$s_2(\beta,g_{\rm eff})$")
    axes[1].set_ylabel(r"Normalized $d_{\rm eff}$")
    axes[1].set_xlim(-0.03, 1.03)
    axes[1].set_ylim(-0.03, 1.08)
    for letter, ax in zip(("a", "b"), axes):
        ax.set_title(f"({letter})", loc="left", fontweight="bold")
        ax.grid(True, color="0.88", linestyle=":", linewidth=0.65)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        frameon=True,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.27, wspace=0.31)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("actual", "surrogate"), default="actual")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    apply_paper_style()
    output = args.output or ROOT / "reproduced_figures" / f"{args.kind}_deff.pdf"
    plot_kind(args.kind, output)
    print(output)


if __name__ == "__main__":
    main()
