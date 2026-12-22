"""Verify the paired estimates and export the report's loss comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..units import read_scores, score_scale


def validation_checks(folder):
    """Reconstruct the component profiles, fifth-vote means and Table 3."""
    with np.load(folder / "mixture.npz") as fit:
        alpha = fit["alpha"]
        profiles = alpha / alpha.sum(axis=-1, keepdims=True)
    print("Mean component probabilities by corpus (SNLI, MNLI) and label (E, N, C)")
    print(profiles.mean(axis=0).round(3))

    histories = read_scores(folder / "calibration.csv").query("model == 'mixture' and n == 4")
    gains = histories[["predicted", "realized"]].mul(histories.probability, axis=0)
    print("Frequency-weighted fifth-vote gains in bits")
    print(gains.groupby(histories.source).sum())

    simulations = pd.read_csv(folder / "generators.csv").query("predictor == 'mixture'")
    risk = simulations.pivot(index=["generator", "seed"], columns="rule", values="risk")
    delta = risk[["mixture", "empirical"]].sub(risk.uniform, axis=0) * score_scale(folder)
    print("Simulated policy differences from equal allocation in bits")
    print(delta.groupby(level="generator").agg(["mean", "sem"]))


def summarize(run, destination):
    config = json.loads((run / "config.json").read_text())
    folder = run / "artifacts"
    split = pd.read_csv(folder / "split.csv")
    assert split.uid.is_unique and split.groupby("premise_hash").split.nunique().max() == 1
    assert split.split.value_counts().to_dict() == {"train": 1863, "validation": 631, "reserved": 619}
    replays = read_scores(folder / "replays.csv")
    seed_low, seed_high = config["replay_seeds"]
    seeds = list(range(seed_low, seed_high + 1))
    assert sorted(replays.seed.unique()) == seeds
    assert sorted(replays.budget.unique()) == config["budgets"]
    assert len(replays) == 8 * 2 * len(config["budgets"]) * len(seeds)
    data = replays.query("budget == 5 and predictor == 'mixture'").pivot(
        index="seed", columns="policy", values="loss")
    comparison = read_scores(folder / "contrasts.csv").pivot(
        index="seed", columns=["predictor", "policy"], values="loss")
    equal = data.uniform
    np.testing.assert_allclose(equal, comparison["mixture", "uniform"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.predictive_mixture, comparison["mixture", "mixture"],
                               atol=1e-12, rtol=0)
    observed = {
        "mixture_allocation": data.predictive_mixture - equal,
        "mixture_minus_source": equal - comparison["source", "uniform"],
        "empirical_minus_mixture": comparison["empirical", "uniform"] - equal,
        "empirical_allocation": comparison["empirical", "empirical"] - comparison["empirical", "uniform"],
        "empirical_policy_mixture_predictor": comparison["mixture", "empirical"] - equal,
        "quota_mixture": data.stratified - equal,
        "latent_mixture": data.latent - equal,
        "source_policy_mixture_predictor": data.predictive_source - equal,
    }
    boot = np.load(folder / "bootstrap.npy") * score_scale(folder)
    keys = config["bootstrap_columns"]
    assert boot.shape == (len(seeds), config["bootstrap_replicates"] + 1, len(keys))
    assert np.isfinite(boot).all()
    np.testing.assert_allclose(boot[:, 0], pd.DataFrame(observed)[keys], atol=1e-12, rtol=0)
    averages = boot.mean(axis=0)
    bounds = np.quantile(averages[1:], [.025, .975], axis=0)
    table = read_scores(folder / "intervals.csv").set_index("contrast").loc[keys]
    np.testing.assert_allclose(table[["difference", "low", "high"]].values.T,
                               np.vstack([averages[0], bounds]), atol=1e-12, rtol=0)

    np.testing.assert_allclose(table.mcse, boot[:, 0].std(axis=0, ddof=1) / np.sqrt(len(seeds)),
                               atol=1e-12, rtol=0)

    def paired(left, right):
        diff = boot[:, :, keys.index(left)] - boot[:, :, keys.index(right)]
        means = diff.mean(axis=0)
        return [means[0], *np.quantile(means[1:], [.025, .975]),
                diff[:, 0].std(ddof=1) / np.sqrt(len(seeds))]

    table.loc["single_vs_mixture"] = paired("source_policy_mixture_predictor", "mixture_allocation")
    destination.mkdir(parents=True, exist_ok=False)
    table["score_unit"] = "bits"
    table.to_csv(destination / "differences.csv", float_format="%.9f")
    summary = replays.groupby(["predictor", "policy", "budget"])[
        ["loss", "snli_loss", "mnli_loss", "snli_depth", "depth_sd", "at_cap"]].mean()
    summary["score_unit"] = "bits"
    summary.to_csv(destination / "policies.csv", float_format="%.9f")
    print(table.to_string())
    print("Mean losses at five votes per pair")
    print(comparison.mean().unstack())
    print("Mixture policy wins over equal allocation", (data.predictive_mixture < equal).sum())
    if config.get("evaluation_split", "validation") == "validation":
        validation_checks(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.destination)

