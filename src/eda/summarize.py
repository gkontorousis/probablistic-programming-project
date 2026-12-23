"""Verify paired estimates and export the scores and figure data in the report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..scoring import CONTRASTS
from ..units import read_scores, score_scale


def profiles(folder, revealed):
    """Figure 1. Average the response probabilities within each posterior draw."""
    rows = []
    for name in ("source", "mixture"):
        with np.load(folder / f"{name}.npz") as fit:
            alpha, mass = fit["alpha"], fit["mass"]
        strength = alpha.sum(axis=-1)
        probabilities = (alpha / strength[..., None]).mean(axis=0)
        prior_share = (strength / (strength + revealed)).mean(axis=0)
        for s, corpus in enumerate(("SNLI", "MNLI")):
            for z, (e, n, c) in enumerate(probabilities[s]):
                rows.append(dict(corpus=corpus, model=name, component=z + 1,
                                 weight=mass[:, s, z].mean(), E=e, N=n, C=c,
                                 prior_share=prior_share[s, z]))
    return pd.DataFrame(rows)


def summarize(run, destination):
    config = json.loads((run / "config.json").read_text())
    folder = run / "artifacts"
    split = pd.read_csv(folder / "split.csv")
    assert split.uid.is_unique and split.groupby("premise_hash").split.nunique().max() == 1
    assert split.split.value_counts().to_dict() == {"train": 1863, "validation": 631, "reserved": 619}
    evaluation = config["evaluation_split"]
    sizes = split.loc[split.split == evaluation, "source"].value_counts().sort_index()
    scores = read_scores(folder / "contrasts.csv")
    # Older saved runs contain other comparisons. Only the five-vote rows are paired here.
    if "policy" in scores:
        scores = scores.loc[scores.policy == "uniform"]
    seed_low, seed_high = config["replay_seeds"]
    seeds = list(range(seed_low, seed_high + 1))
    loss = scores.pivot(index="seed", columns="predictor", values="loss")
    assert list(loss.index) == seeds and set(loss) == {"source", "mixture", "empirical"}
    assert np.isfinite(loss).all().all()
    np.testing.assert_allclose(scores.loss, np.average(scores[["snli", "mnli"]], axis=1,
                                                        weights=sizes), atol=1e-12, rtol=0)

    # Validate each original-sample contrast before taking bootstrap percentiles.
    expected = np.column_stack([loss.mixture - loss.source, loss.empirical - loss.mixture])
    columns = [config["bootstrap_columns"].index(name) for name in CONTRASTS]
    boot = np.load(folder / "bootstrap.npy")[:, :, columns] * score_scale(folder)
    assert boot.shape == (len(seeds), config["bootstrap_replicates"] + 1, len(CONTRASTS))
    assert np.isfinite(boot).all()
    np.testing.assert_allclose(boot[:, 0], expected, atol=1e-12, rtol=0)
    averages = boot.mean(axis=0)
    low, high = np.quantile(averages[1:], [.025, .975], axis=0)
    mcse = expected.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    saved = read_scores(folder / "intervals.csv").set_index("contrast").loc[list(CONTRASTS)]
    np.testing.assert_allclose(saved[["difference", "low", "high", "mcse"]],
                               np.column_stack([averages[0], low, high, mcse]), atol=1e-12, rtol=0)

    # Express improvements as positive reductions and reverse the interval endpoints.
    pooled = loss.mean()
    reductions = pd.DataFrame(dict(
        comparison=["single_to_mixture", "mixture_to_empirical"],
        reduction=-averages[0], percent=-100 * averages[0] / [pooled.source, pooled.mixture],
        low=-high, high=-low, mcse=mcse,
    ))
    means = scores.groupby("predictor")[["snli", "mnli", "loss"]].mean().T
    means.index = pd.Index(["SNLI", "MNLI", "Pooled"], name="corpus")
    means = means.rename(columns={"source": "single"})[["single", "mixture", "empirical"]]

    destination.mkdir(parents=True, exist_ok=False)
    means[["single", "mixture"]].to_csv(destination / "table1.csv", float_format="%.5f")
    means[["empirical"]].to_csv(destination / "exploratory.csv", float_format="%.5f")
    reductions.to_csv(destination / "reductions.csv", index=False, float_format="%.9f")
    print(f"{evaluation}: mean log loss in bits per withheld judgment")
    print(means.round(5).to_string())
    print(reductions.to_string(index=False))
    if evaluation == "validation":
        profiles(folder, config.get("revealed", 5)).to_csv(destination / "profiles.csv", index=False)
        panels = pd.read_csv(folder / "panel_checks.csv")
        panels["corpus"] = panels.pop("source").map({0: "SNLI", 1: "MNLI"})
        columns = ["observed", "low", "median", "high"]
        panels[columns] *= 100
        panels[["corpus", "model", *columns]].to_csv(destination / "three_way_percent.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.destination)
