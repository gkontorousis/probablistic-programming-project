"""Model-implied value of acquisition under the fitted item-level mixture."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import load_data, split_premises
from .units import mark_scores
from .allocation import BUDGETS, CAP, CLASSES, SEEDS, acquisition_table, allocate, states, within_corpus


def sample_streams(rng, source, alpha, mass):
    # Each new item draws its own prior from the fixed posterior ensemble.
    draw = rng.integers(len(alpha), size=len(source))
    component = (rng.random(len(source)) > mass[draw, source, 0]).astype(int)
    gamma = rng.gamma(alpha[draw, source, component])
    p = gamma / gamma.sum(axis=1, keepdims=True)
    uniforms = rng.random((len(source), CAP))
    return (uniforms > p[:, 0, None]).astype(int) + (uniforms > p[:, :2].sum(axis=1)[:, None])


def simulate(output, source, alpha, mass):
    counts, step = states()
    tables = [
        acquisition_table(counts, step, alpha[:, s].reshape(-1, 3), mass[:, s].ravel())
        for s in (0, 1)
    ]
    q, predictive, latent, entropy, static = map(np.stack, zip(*tables))
    active = counts.sum(axis=1) < CAP
    # Verify the information identity via a second calculation using entropy.
    after = entropy[:, step[active]]
    drop = entropy[:, active] - (q[:, active] * after).sum(axis=2)
    np.testing.assert_allclose(drop, predictive[:, active], atol=1e-12)
    np.testing.assert_allclose(q.sum(axis=2), np.ones_like(entropy))
    assert q.shape[-1] == len(CLASSES)
    policies = {"uniform": -np.broadcast_to(counts.sum(axis=1), entropy.shape),
                "predictive_mixture": predictive, "latent": latent, "entropy": entropy,
                "corpus_depth": static, "stratified": predictive}
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        available = sample_streams(rng, source, alpha, mass)
        ties = rng.random(len(source))
        for rule, priorities in policies.items():
            allocator = within_corpus if rule == "stratified" else allocate
            for budget, state, depth in allocator(available, source, step, priorities, ties, rng):
                # Conditional expected future log loss under the generating model.
                risk = entropy[source, state]
                rows.append(dict(seed=seed, policy=rule, budget=budget, risk=risk.mean(),
                                 snli_risk=risk[source == 0].mean(), mnli_risk=risk[source == 1].mean(),
                                 snli_depth=depth[source == 0].mean()))
    with (output / "risks.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for budget in BUDGETS:
        means = {p: np.array([r["risk"] for r in rows if r["policy"] == p and r["budget"] == budget])
                 for p in policies}
        for policy, losses in means.items():
            delta = losses - means["uniform"]
            if budget == 1:
                np.testing.assert_allclose(delta, 0)
            print(budget, policy, "risk, delta, paired MCSE (bits/vote)",
                  *np.round([losses.mean(), delta.mean(), delta.std(ddof=1) / np.sqrt(len(delta))], 7))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    mark_scores(args.output)
    _, source, premises, _ = load_data(args.data)
    _, dev = split_premises(source, premises)
    assert dev.sum() == 631
    with np.load(args.fit) as fit:
        alpha, mass = fit["alpha"], fit["mass"]
    assert alpha.shape == (4000, 2, 2, 3)
    np.testing.assert_allclose(mass.sum(axis=2), 1)
    simulate(args.output, source[dev], alpha, mass)


if __name__ == "__main__":
    main()
