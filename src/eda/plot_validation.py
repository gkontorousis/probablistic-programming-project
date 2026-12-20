"""Plot validation contrasts and sampler traces without reading any vote data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ..units import read_scores


def intervals(folder, destination):
    frame = read_scores(folder / "intervals.csv").set_index("contrast")
    groups = [
        ("Changing predictor at five votes each", [
            ("mixture_minus_source", "Mixture vs. single prior"),
            ("empirical_minus_mixture", "Empirical vs. mixture")]),
        ("Changing policy with a fixed predictor", [
            ("mixture_allocation", "Mixture gain (primary)"),
            ("quota_mixture", "Mixture with corpus quotas"),
            ("latent_mixture", "Information about p"),
            ("source_policy_mixture_predictor", "Single-prior gain"),
            ("empirical_policy_mixture_predictor", "Empirical gain"),
            ("empirical_allocation", "Empirical gain + predictor*")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.2), gridspec_kw={"height_ratios": [2, 6]})
    fig.subplots_adjust(left=.34, right=.95, top=.91, bottom=.22, hspace=.50)
    for ax, (title, entries) in zip(axes, groups):
        ax.set_title(title, loc="left", fontsize=12, color="#16344a", weight="bold")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor="#16344a")
        ax.grid(axis="x", color="#e2e8ed")
        ax.axvline(0, color="#506072", lw=1.3)
        for y, (key, _) in enumerate(entries):
            row = frame.loc[key] * 1000
            color = "#ac481c" if key == "mixture_allocation" else "#007770"
            ax.plot([row.low, row.high], [y, y], color=color, lw=2)
            ax.scatter(row.difference, y, color=color, s=44, zorder=3)
        ax.set_yticks(range(len(entries)), [title for _, title in entries])
        ax.set_ylim(len(entries)-.5, -.5)
        ax.set_xlim((-17, 1.5) if len(entries) == 2 else (-5, 2))
    fig.text(.035, .075, "Change in log loss in thousandths of a bit per vote. Negative favors the first condition.", fontsize=10)
    fig.text(.035, .03, "*Both policies use the empirical predictor here. All other policy rows use the mixture.", fontsize=9)
    fig.savefig(destination, metadata={"Date": None})
    plt.close(fig)


def traces(folder, destination):
    with np.load(folder / "mixture_chains.npz") as data:
        weights = data["posterior__w"]
        totals = data["posterior__alpha"].sum(axis=-1)
    fig, axes = plt.subplots(3, 2, figsize=(11, 6), sharex=True, layout="constrained")
    for col, source in enumerate(["SNLI", "MNLI"]):
        axes[0, col].set_title(source)
        for row, series in enumerate([weights[:, :, col], totals[:, :, col, 0], totals[:, :, col, 1]]):
            ax = axes[row, col]
            for chain, values in enumerate(series):
                ax.plot(values, linewidth=.45, alpha=.65, label=f"Chain {chain+1}")
            if col == 0:
                ax.set_ylabel(["First weight", "E > C strength", "C > E strength"][row])
    fig.supxlabel("Retained draw")
    axes[0, 0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.savefig(destination, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "chaosnli", "svg.fonttype": "none"})
    intervals(args.artifacts, args.output / "allocation-intervals.svg")
    traces(args.artifacts, args.output / "mixture-traces.png")

