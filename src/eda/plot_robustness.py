"""Render the fifth-vote diagnostic from saved validation results, from the repository root."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("artifacts", type=Path)
args = parser.parse_args()
plt.rcParams.update({"svg.hashsalt": "chaosnli", "svg.fonttype": "none"})
data = pd.read_csv(args.artifacts / "calibration.csv")
data = data.query("model == 'mixture' and n == 4")
ink, teal, ochre = "#152D40", "#00776E", "#AD5014"
plt.rcParams.update({"font.size": 9.5, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.45), sharey=True)
for s, ax in enumerate(axes):
    ax.set_axisbelow(True)
    ax.grid(color="#E0E8E9", linewidth=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.plot([0, 35], [0, 35], ls="--", lw=1, color="#67828C")
    rows = data.query("source == @s")
    ax.scatter(rows.predicted * 1000, rows.realized * 1000, s=rows.probability * 1300,
               c=[teal, ochre][s], alpha=.76, edgecolor="white", lw=.7)
    for label, pos in ([("0-4-0", (26, 7)), ("2-1-1", (11, 41))] if s == 0 else
                       [("0-4-0", (30, 9)), ("1-3-0", (17, 32))]):
        pt = rows.loc[rows.prefix == label].iloc[0]
        ax.annotate(label, (pt.predicted * 1000, pt.realized * 1000), xytext=pos,
                    ha="center", va="center", fontsize=9, color=ink,
                    arrowprops=dict(arrowstyle="-", color=ink, lw=.7, shrinkB=4))
    ax.set(xlim=(0, 35), ylim=(0, 47), xticks=range(0, 36, 5), yticks=range(0, 41, 10))
    ax.set_title(["SNLI", "MNLI"][s], loc="left", color=ink, weight="bold", size=10)
axes[0].set_ylabel("Measured gain")
fig.supxlabel("Gain predicted by the mixture", fontsize=10, y=.015)
fig.subplots_adjust(left=.08, right=.98, bottom=.20, top=.87, wspace=.12)
fig.savefig("docs/eda/fifth-vote.svg", metadata={"Date": None})
