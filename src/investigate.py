"""Validation-only checks for the fixed-budget ChaosNLI study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .data import load_data, split_premises
from .units import mark_scores, read_scores
from .allocation import CAP, SEEDS, acquisition_table, allocate, replay_panels, states

CONTRASTS = ("mixture_allocation", "mixture_minus_source", "empirical_minus_mixture",
             "empirical_allocation", "empirical_policy_mixture_predictor",
             "quota_mixture", "latent_mixture", "source_policy_mixture_predictor")


def resample_premises(premises, source, repetitions=1000):
    """Return per-row cluster multiplicities, stratified by corpus."""
    rng = np.random.default_rng(29)
    weights = np.zeros((repetitions, len(source)), dtype=np.int32)
    for s in (0, 1):
        mask = source == s
        keys, inverse = np.unique(premises[mask], return_inverse=True)
        draws = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=repetitions)
        weights[:, mask] = draws[:, inverse]
    return weights


def bootstrap_policy(priorities, ties, losses, weights):
    """Replay greedy allocation on cluster-resampled pools, preserving vote streams.

    A candidate can be acquired only after all its predecessors. Thus a run
    of priorities above the current threshold is bought together. Sort those
    runs by their entry priority, then tie rank. Duplicates share streams and
    tie rank, with consecutive copies processed one at a time within a run.
    """
    # priorities[i,j] is the value of buying vote j+2, given j+1 votes.
    running_min = np.minimum.accumulate(priorities, axis=1)
    start = np.ones_like(running_min, dtype=bool)
    start[:, 1:] = running_min[:, 1:] < running_min[:, :-1]
    item, first = np.where(start)
    end = np.where(item == np.roll(item, -1), np.roll(first, -1), CAP - 1)
    order = np.lexsort((ties[item], -priorities[item, first]))
    item, first, end = item[order], first[order], end[order]
    length = (end - first).astype(np.int32)
    change = losses[item, end] - losses[item, first]
    # A complete replay spends 4*N votes after the initial N votes.
    sizes = weights.sum(axis=1)
    cost = 4 * sizes
    result = np.empty(len(weights))
    for i in range(0, len(weights), 64):
        batch = weights[i:i + 64]
        limit = cost[i:i + 64]
        copies = batch[:, item]
        spent = np.cumsum(copies * length, axis=1, dtype=np.int32)
        cut = (spent >= limit[:, None]).argmax(axis=1)
        left = limit - np.where(cut > 0, spent[np.arange(len(batch)), cut - 1], 0)
        full, partial = divmod(left, length[cut])
        # Compare with buying four extra votes everywhere on these same streams.
        base = np.einsum("ij,j->i", batch, losses[:, 0] - losses[:, 4])
        used = copies * (np.arange(len(item)) < cut[:, None])
        complete = np.einsum("ij,j->i", used, change)
        tail = losses[item[cut], first[cut] + partial] - losses[item[cut], first[cut]]
        result[i:i + len(batch)] = (base + complete + full * change[cut] + tail) / sizes[i:i + 64]
    assert np.isfinite(result).all()
    return result


def state_paths(available, step):
    path = np.empty_like(available)
    path[:, 0] = step[0, available[:, 0]]
    for col in range(1, available.shape[1]):
        path[:, col] = step[path[:, col - 1], available[:, col]]
    return path


def empirical_prior(train_counts, train_source):
    """One equal-weight Dirichlet kernel per training item in its corpus."""
    return [(train_counts[train_source == s] + 0.5, np.ones(sum(train_source == s))) for s in (0, 1)]


def fitted_prior(path):
    with np.load(path) as fit:
        return [(fit["alpha"][:, s].reshape(-1, 3), fit["mass"][:, s].ravel()) for s in (0, 1)]


def prediction_tables(priors, counts, step):
    q, gain = {}, {}
    for model, prior in priors.items():
        tables = [acquisition_table(counts, step, alpha, mass) for alpha, mass in prior]
        q[model] = np.stack([t[0] for t in tables])
        gain[model] = np.stack([t[1] for t in tables])
        if model == "mixture":
            gain["latent"] = np.stack([t[2] for t in tables])
    return q, gain


def panel_check(counts, source, priors, output):
    """Replicate observed panel statistics with each fitted predictive prior."""
    def describe(x):
        selected = x[x.max(axis=1) < 60]
        present = selected >= 20
        return [np.mean(x.min(axis=1) >= 10), len(selected) / len(x),
                *[(present == pattern).all(axis=1).mean() for pattern in
                  [(1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]]]

    metrics = ["all10", "below60", "EN", "NC", "EC", "ENC"]
    rng = np.random.default_rng(733)
    rows = []
    for s in (0, 1):
        obs = counts[source == s]
        for model, prior in priors.items():
            alpha, mass = prior[s]
            samples = []
            for _ in range(1000):
                index = rng.choice(len(alpha), len(obs), p=mass/mass.sum())
                x = rng.gamma(alpha[index])
                samples.append(describe(rng.multinomial(100, x / x.sum(axis=1, keepdims=True))))
            for metric, value, series in zip(metrics, describe(obs), np.array(samples).T):
                lo, mid, hi = np.quantile(series, [.025, .5, .975])
                rows.append(dict(source=s, model=model, metric=metric, observed=value,
                                 low=lo, median=mid, high=hi))
    pd.DataFrame(rows).to_csv(output / "panel_checks.csv", index=False)


def logchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def calibration(counts, source, grid, step, q, gain, output):
    """Integrate exactly over the prefix, next and distinct future votes."""
    rows = []
    for n in (1, 3, 4, 5, 9):
        ids = np.where(grid.sum(axis=1) == n)[0]
        for s in (0, 1):
            panels = counts[source == s, None, :]
            y = grid[ids]
            prob = np.exp(logchoose(panels, y).sum(axis=2) - logchoose(100, n))
            np.testing.assert_allclose(prob.sum(axis=1), 1)
            remainder = panels - y
            joint = remainder[..., :, None] * (remainder[..., None, :] - np.eye(3))
            joint = (joint * prob[:, :, None, None]).mean(axis=0) / ((100 - n) * (99 - n))
            freq = prob.mean(axis=0)
            np.testing.assert_allclose(joint.sum(axis=(1, 2)), freq, atol=1e-12)
            for model, table in q.items():
                ratio = table[s, step[ids]] / table[s, ids, None, :]
                actual = (joint * np.log2(ratio)).sum(axis=(1, 2))
                for k, idx in enumerate(ids):
                    if freq[k] > 0:
                        rows.append(dict(source=s, model=model, n=n, prefix="-".join(map(str, grid[idx])),
                                         probability=freq[k], predicted=gain[model][s, idx],
                                         realized=actual[k] / freq[k]))
    pd.DataFrame(rows).to_csv(output / "calibration.csv", index=False)


def compare(counts, source, premises, step, q, gain, fit, output):
    n = len(source)
    weights = np.vstack([np.ones(n, dtype=np.int32), resample_premises(premises, source)])
    rows, boot = [], []
    reference = read_scores(fit / "replays.csv")
    ref = reference.loc[(reference.predictor == "mixture") & (reference.budget == 5)]
    ref = ref.pivot(index="seed", columns="policy", values="loss")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        available, hidden = replay_panels(counts, rng)
        ties = rng.random(n)
        paths = state_paths(available, step)
        losses = {model: -(hidden[:, None, :] * np.log2(table[source[:, None], paths])).sum(axis=2)/80
                  for model, table in q.items()}
        for policy in ("uniform", "mixture", "empirical"):
            if policy == "uniform":
                depth = np.full(n, 5)
            else:
                depth = next(d for b, _, d in allocate(available, source, step, gain[policy], ties, rng)
                             if b == 5)
            for model, loss in losses.items():
                score = loss[np.arange(n), depth-1]
                rows.append(dict(seed=seed, policy=policy, predictor=model, loss=score.mean(),
                                 snli=score[source == 0].mean(), mnli=score[source == 1].mean()))
                if model == "mixture" and policy in ("uniform", "mixture"):
                    key = "uniform" if policy == "uniform" else "predictive_mixture"
                    np.testing.assert_allclose(score.mean(), ref.loc[seed, key], atol=1e-12)
        priorities = gain["mixture"][source[:, None], paths[:, :-1]]
        replay = bootstrap_policy(priorities, ties, losses["mixture"], weights)
        np.testing.assert_allclose(replay[0], ref.loc[seed, "predictive_mixture"]-ref.loc[seed,"uniform"],
                                   atol=1e-12)
        if seed == SEEDS.start:
            # Audit duplicate handling against the literal priority queue.
            for j in range(1, 11):
                ix = np.repeat(np.arange(n), weights[j])
                order = np.argsort(ties[ix], kind="stable").argsort()
                d = next(d for b, _, d in allocate(available[ix], source[ix], step, gain["mixture"], order, rng)
                         if b == 5)
                direct = (losses["mixture"][ix, d-1]-losses["mixture"][ix, 4]).mean()
                np.testing.assert_allclose(replay[j], direct, atol=1e-12)
        fixed = np.stack([losses["mixture"][:, 4] - losses["source"][:, 4],
                          losses["empirical"][:, 4] - losses["mixture"][:, 4]], axis=1)
        fixed_avg = np.einsum("ij,jk->ik", weights, fixed) / weights.sum(axis=1)[:, None]
        empirical_priorities = gain["empirical"][source[:, None], paths[:, :-1]]
        flexible = bootstrap_policy(empirical_priorities, ties, losses["empirical"], weights)
        empirical_policy = bootstrap_policy(empirical_priorities, ties, losses["mixture"], weights)
        # Quotas constrain every resampled pool, including duplicated premises.
        quota = np.zeros(len(weights))
        for s in (0, 1):
            mask = source == s
            local = weights[:, mask]
            delta = bootstrap_policy(priorities[mask], ties[mask], losses["mixture"][mask], local)
            quota += delta * local.sum(axis=1) / weights.sum(axis=1)
        controls = []
        for rule, key in (("latent", "latent"), ("source", "predictive_source")):
            values = gain[rule][source[:, None], paths[:, :-1]]
            delta = bootstrap_policy(values, ties, losses["mixture"], weights)
            np.testing.assert_allclose(delta[0], ref.loc[seed, key] - ref.loc[seed, "uniform"], atol=1e-12)
            controls.append(delta)
        np.testing.assert_allclose(quota[0], ref.loc[seed, "stratified"] - ref.loc[seed, "uniform"], atol=1e-12)
        boot.append(np.column_stack([replay, fixed_avg, flexible, empirical_policy, quota, *controls]))
        if seed % 20 == 0:
            print("Completed seed", seed)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "contrasts.csv", index=False)
    print("Log losses and differences in bits per vote")
    print(frame.groupby(["predictor", "policy"])[["loss", "snli", "mnli"]].mean())
    draws = np.array(boot)
    np.save(output / "bootstrap.npy", draws)
    results = []
    for j, name in enumerate(CONTRASTS):
        means = draws[:, :, j].mean(axis=0)
        low, high = np.quantile(means[1:], [.025, .975])
        mcse = draws[:, 0, j].std(ddof=1) / np.sqrt(len(SEEDS))
        results.append(dict(contrast=name, difference=means[0], low=low, high=high, mcse=mcse))
    summary = pd.DataFrame(results)
    summary.to_csv(output / "intervals.csv", index=False)
    print(summary.to_string(index=False))


def generator_check(priors, source, step, q, gain, output):
    """Hold the predictor fixed while changing only the synthetic population."""
    rows = []
    for generator in ("mixture", "empirical"):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            p = np.empty((len(source), 3))
            for s, (alpha, mass) in enumerate(priors[generator]):
                mask = source == s
                components = rng.choice(len(mass), size=mask.sum(), p=mass/mass.sum())
                x = rng.gamma(alpha[components])
                p[mask] = x / x.sum(axis=1, keepdims=True)
            draws = rng.random((len(source), CAP))
            available = ((draws > p[:, :1]).astype(int) + (draws > p[:, :2].sum(axis=1)[:, None]))
            ties = rng.random(len(source))
            for rule in ("uniform", "mixture", "empirical"):
                if rule == "uniform":
                    state = state_paths(available[:, :5], step)[:, -1]
                else:
                    state = next(x for b, x, _ in allocate(available, source, step, gain[rule], ties, rng)
                                 if b == 5)
                truth = q[generator][source, state]
                for predictor in ("mixture", "empirical"):
                    forecast = q[predictor][source, state]
                    risk = -(truth * np.log2(forecast)).sum(axis=1).mean()
                    rows.append(dict(generator=generator, seed=seed, predictor=predictor, rule=rule,
                                     risk=risk))
    table = pd.DataFrame(rows)
    table.to_csv(output / "generators.csv", index=False)
    print("Risk in bits per vote")
    print(table.groupby(["generator", "predictor", "rule"]).risk.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit", type=Path, default=Path("runs/validation-allocation-01/artifacts"))
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    mark_scores(args.output)
    counts, source, premises, _ = load_data(args.data)
    train, dev = split_premises(source, premises)
    assert (train.sum(), dev.sum(), (~(train | dev)).sum()) == (1863, 631, 619)
    assert len(np.unique(premises[dev])) == 526
    priors = {model: fitted_prior(args.fit / f"{model}.npz") for model in ("source", "mixture")}
    priors["empirical"] = empirical_prior(counts[train], source[train])
    grid, step = states()
    q, gain = prediction_tables(priors, grid, step)
    panel_check(counts[train], source[train], priors, args.output)
    calibration(counts[dev], source[dev], grid, step, q, gain, args.output)
    generator_check(priors, source[dev], step, q, gain, args.output)
    compare(counts[dev], source[dev], premises[dev], step, q, gain, args.fit, args.output)


if __name__ == "__main__":
    main()
