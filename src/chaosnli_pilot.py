"""Supplementary fixed-depth analysis. Run with python -m src.chaosnli_pilot."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln, softmax

from .data import load_data, split_premises
from .models import fit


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
            log_scores = (probability[:, :, None] * (c-y) * np.log2(probs[groups])).sum(axis=(1, 2))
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
    print("Log losses and differences in bits per vote")
    evaluate(counts[dev], premises[dev], models)
    check_fit(counts[train], source[train], models)


if __name__ == "__main__":
    main()
