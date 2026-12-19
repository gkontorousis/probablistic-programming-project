# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.2.6", "scipy==1.16.3", "pymc==5.25.1", "pytensor==2.31.7",
#   "arviz==0.22.0", "pandas==2.3.3", "matplotlib==3.10.9", "xarray==2026.12.0",
# ]
# ///
"""Run with uv run chaosnli-pilot.py [directory-containing-original-jsonl-files]."""

import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import arviz as az
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy.special import gammaln, softmax

REVISION = "eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b"
URL = f"https://huggingface.co/datasets/earino/chaosnli/resolve/{REVISION}/raw/"
FILES = {
    "chaosNLI_snli.jsonl": "99f9015ddda7d85f66a087452bc30d53974314fe27e7d589e2f41ad44bd509c1",
    "chaosNLI_mnli_m.jsonl": "8eb49b589488e7b1a9ec95fb8a864bd50f0509b4f808eed0aed3f8167617664d",
}


def load_data(directory):
    rows = []
    for name, checksum in FILES.items():
        if directory is None:
            with urlopen(URL + name, timeout=60) as response:
                data = response.read()
        else:
            data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        rows.extend(json.loads(line) for line in data.splitlines())

    for row in rows:
        assert row["label_count"] == [row["label_counter"].get(k, 0) for k in "enc"]
        assert sum(row["label_count"]) == 100
        assert max(Counter(row["old_labels"]).values()) == 3
    assert len({row["uid"] for row in rows}) == len(rows)
    examples = [row["example"] for row in rows]
    premises = np.array([ex["premise"] for ex in examples])
    source = np.array([int(ex["source"].startswith("mnli")) for ex in examples])
    counts = np.array([row["label_count"] for row in rows])
    overlaps = []
    for ex in examples:
        premise, hypothesis = [
            set(re.findall(r"\w+", ex[key].lower())) for key in ("premise", "hypothesis")
        ]
        assert premise and hypothesis
        overlaps.append(len(premise & hypothesis) / len(premise | hypothesis))
    print("Pairs by source", np.bincount(source), "unique premises", len(set(premises)))
    print("Repeated premises", sum(n > 1 for n in Counter(premises).values()))
    return counts, source, premises, np.array(overlaps)


def split_premises(source, premises):
    rng = np.random.default_rng(42)
    split = np.full(len(premises), -1)
    for dataset in (0, 1):
        unique = rng.permutation(np.unique(premises[source == dataset]))
        parts = np.split(unique, [int(len(unique) * .6), int(len(unique) * .8)])
        for index, part in enumerate(parts):
            split[np.isin(premises, part)] = index
    assert (split >= 0).all()
    print("Training, validation, reserved", np.bincount(split))
    return split == 0, split == 1


def single_prior(counts, groups, hierarchical):
    size = np.bincount(groups)
    n_groups = len(size)
    if hierarchical:
        theta = pm.Normal("theta", 0, 1, shape=3)
        tau = pm.HalfNormal("tau", .5)
        log_a = pm.Normal("log_a", theta, tau, shape=(n_groups, 3))
    else:
        log_a = pm.Normal("log_a", 0, 1, shape=(n_groups, 3))
    alpha = pm.Deterministic("alpha", pt.exp(log_a))

    # Sum log rising factorials via histograms. Each vote count c contributes
    # log(alpha+j) once for every j < c. Omit data-only multinomial factors.
    j = np.arange(100)
    hist = np.array([
        (counts[groups == g, :, None] > j).sum(axis=0) for g in range(n_groups)
    ])
    positive = (hist * pt.log(alpha[:, :, None] + j)).sum()
    negative = (size[:, None] * pt.log(alpha.sum(axis=1)[:, None] + j)).sum()
    pm.Potential("counts", positive - negative)


def mixture_prior(counts, source):
    weight = pm.Beta("w", 2, 2, shape=2)
    center = pm.Normal("center", 0, 1, shape=(2, 2))
    gap = pm.HalfNormal("gap", 1, shape=(2, 2))
    neutral = pm.Normal("neutral", 0, 1, shape=(2, 2))
    signed = gap * np.array([1, -1])
    log_alpha = pt.stack([center + signed, neutral, center - signed], axis=-1)
    alpha = pm.Deterministic("alpha", pt.exp(log_alpha))
    for s in (0, 1):
        values, freq = np.unique(counts[source == s], axis=0, return_counts=True)
        sums = alpha[s].sum(axis=-1)
        logp = (pt.gammaln(alpha[s] + values[:, None, :]) - pt.gammaln(alpha[s])).sum(axis=-1)
        logp += pt.gammaln(sums) - pt.gammaln(100 + sums)
        terms = pt.logaddexp(pt.log(weight[s]) + logp[:, 0], pt.log1p(-weight[s]) + logp[:, 1])
        pm.Potential(f"obs{s}", pt.dot(terms, freq))


def fit(name, counts, groups):
    start = time.monotonic()
    with pm.Model():
        if name == "mixture":
            mixture_prior(counts, groups)
        else:
            single_prior(counts, groups, name == "hierarchy")
        trace = pm.sample(
            1000, tune=1000, chains=4, cores=1, random_seed=47,
            target_accept=.93 if name == "mixture" else .95, progressbar=False,
        )
    print(name, "seconds", round(time.monotonic() - start, 1),
          "divergences", int(trace.sample_stats.diverging.sum()),
          "max R-hat", az.rhat(trace).to_dataarray().max().item(),
          "min bulk ESS", az.ess(trace, method="bulk").to_dataarray().min().item())
    alpha = trace.posterior.alpha.values
    alpha = alpha.reshape(-1, *alpha.shape[2:])
    weights = trace.posterior.w.values.reshape(-1, 2) if name == "mixture" else None
    return alpha, weights


def predictions(alpha, weights, y, n):
    # Freeze the population posterior. Update the item's component probabilities
    # and its label distribution within each training draw.
    if weights is None:
        denominator = alpha.sum(axis=-1, keepdims=True) + n
        intercept = (alpha / denominator).mean(axis=0)
        slope = (1 / denominator).mean(axis=0)
        return intercept[:, None, :] + slope[:, None, :] * y

    result = []
    for s in (0, 1):
        a = alpha[:, s, None, :, :]
        sums = a.sum(axis=-1)
        params = a + y[:, None, :]
        log_weights = np.log(np.stack([weights[:, s], 1 - weights[:, s]], axis=-1))
        logp = (gammaln(params) - gammaln(a)).sum(axis=-1) + gammaln(sums) - gammaln(sums + n)
        responsibilities = softmax(log_weights[:, None, :] + logp, axis=-1)
        means = params / (sums + n)[:, :, :, None]
        result.append((responsibilities[:, :, :, None] * means).sum(axis=2).mean(axis=0))
    return np.stack(result)


def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def interval(delta, premises):
    _, index = np.unique(premises, return_inverse=True)
    sizes = np.bincount(index)
    totals = np.bincount(index, weights=delta)
    boot = np.random.default_rng(29).integers(0, len(sizes), size=(5000, len(sizes)))
    diffs = totals[boot].sum(axis=1) / sizes[boot].sum(axis=1)
    return np.round([delta.mean(), *np.quantile(diffs, [.025, .975])], 6)


def evaluate(counts, premises, models):
    c = counts[:, None, :]
    for n in (1, 5, 10, 20):
        y = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)])
        # The full counts determine the evaluation weights and withheld votes.
        # Predictions only receive the candidate revealed counts and group ID.
        probability = np.exp(log_choose(c, y).sum(axis=2) - log_choose(100, n))
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        losses = {}
        for name, (alpha, weights, groups) in models.items():
            probs = predictions(alpha, weights, y, n)
            np.testing.assert_allclose(probs.sum(axis=2), 1)
            log_scores = (probability[:, :, None] * (c-y) * np.log(probs[groups])).sum(axis=(1, 2))
            losses[name] = -log_scores / (100-n)
            print(n, name, f"{losses[name].mean():.6f}")
        for name in ("hierarchy", "mixture"):
            print(name, "minus source", interval(losses[name] - losses["source"], premises))


def check_fit(counts, source, models):
    rng = np.random.default_rng(733)

    def statistics(x):
        return np.corrcoef(x[:, 1], x[:, 2])[0, 1], np.mean(x.min(axis=1) >= 10)

    for s in (0, 1):
        observed = counts[source == s]
        print("Source", s, "N-C correlation and fraction with all counts >= 10", statistics(observed))
        for name in ("source", "mixture"):
            alpha, weights, _ = models[name]
            values = []
            for i in range(0, len(alpha), 4):
                if weights is None:
                    p = rng.dirichlet(alpha[i, s], size=len(observed))
                else:
                    k = (rng.random(len(observed)) > weights[i, s]).astype(int)
                    z = rng.gamma(alpha[i, s, k])
                    p = z / z.sum(axis=1, keepdims=True)
                values.append(statistics(rng.multinomial(100, p)))
            print(name, np.quantile(values, [.025, .5, .975], axis=0))


def main():
    counts, source, premises, overlaps = load_data(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    train, dev = split_premises(source, premises)
    threshold = np.median(overlaps[train])
    groups = 2 * source + (overlaps >= threshold)
    print("Jaccard threshold", threshold, "training group sizes", np.bincount(groups[train]))
    pooled = np.zeros_like(source)
    models = {"Laplace": (np.ones((1, 1, 3)), None, pooled[dev])}
    for name, features in [
        ("hierarchy", groups), ("global", pooled), ("source", source),
        ("independent", groups), ("mixture", source),
    ]:
        alpha, weights = fit(name, counts[train], features[train])
        models[name] = (alpha, weights, features[dev])
    evaluate(counts[dev], premises[dev], models)
    check_fit(counts[train], source[train], models)


if __name__ == "__main__":
    main()
