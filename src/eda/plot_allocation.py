"""Plot paired allocation contrasts from a completed validation run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..units import read_scores

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("artifacts", type=Path)
args = parser.parse_args()
observed = read_scores(args.artifacts / "replays.csv")
observed = observed.loc[observed.predictor == "mixture"]
simulated = read_scores(args.artifacts / "risks.csv")
plt.rcParams.update({"svg.hashsalt": "chaosnli", "svg.fonttype": "none"})


def contrast(data, metric, policy):
    table = data.pivot(index="seed", columns=["policy", "budget"], values=metric)
    diff = table[policy] - table["uniform"]
    assert len(diff) == 100 and diff.notna().all().all()
    assert np.allclose(diff[1], 0)
    return diff


def series(axis, x, diff, label, color, marker):
    axis.errorbar(x, diff.mean(), yerr=1.96 * diff.sem(), fmt=marker, ms=7,
                  color=color, capsize=4, linewidth=1.8, label=label)


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
fig.subplots_adjust(left=.092, right=.98, bottom=.23, top=.76, wspace=.29)
fig.text(.022, .905, "What does adaptive allocation buy?", fontsize=18, weight="bold")
fig.text(.022, .837, "Change in log loss relative to equal allocation, in bits per vote. Lower is better.",
         fontsize=11, color="#394a59")
for axis in axes:
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6)
    axis.grid(axis="y", color="#e6eaf0", linewidth=.8)
    axis.axhline(0, color="#566574", linewidth=1)
    axis.set_axisbelow(True)

positions = np.arange(3)
for data, metric, name, offset, color, marker in [
    (simulated, "risk", "Fitted-model simulation", -.07, "#9c4b13", "s"),
    (observed, "loss", "ChaosNLI validation", .07, "#137376", "o"),
]:
    diff = contrast(data, metric, "predictive_mixture")
    series(axes[0], positions + offset, diff[[2, 5, 10]], name, color, marker)
axes[0].set_xticks(positions, ["2 votes", "5 votes", "10 votes"])
axes[0].set_xlim(-.45, 2.45)
axes[0].set_ylim(-.009, .001)
axes[0].set_title("Predictive gain by mean budget", loc="left", weight="bold", pad=10)
axes[0].legend(frameon=False, loc="lower right", fontsize=9)

for metric, label, offset, color, marker in [
    ("snli_loss", "SNLI", -.05, "#305b99", "s"),
    ("mnli_loss", "MNLI", .05, "#a34458", "o"),
]:
    diffs = [contrast(observed, metric, rule)[5] for rule in ("predictive_mixture", "stratified")]
    series(axes[1], np.arange(2) + offset, pd.concat(diffs, axis=1), label, color, marker)
axes[1].set_xticks([0, 1], ["Shared budget", "Fixed corpus budgets"])
axes[1].set_xlim(-.45, 1.45)
axes[1].set_ylim(-.020, .020)
axes[1].set_title("Validation at five votes per pair", loc="left", weight="bold", pad=10)
axes[1].legend(frameon=False, loc="upper right", fontsize=9)
fig.text(.022, .052, "Points show mean paired differences across 100 replays. Bars show ±1.96 Monte Carlo SE conditional on each study.",
         fontsize=9, color="#394a59")
fig.savefig("docs/eda/allocation.svg", metadata={"Date": None})
