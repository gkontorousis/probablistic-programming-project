"""Fixed-budget acquisition experiment on the ChaosNLI validation split."""

import argparse
import csv
import heapq
import itertools
from pathlib import Path

import numpy as np
from scipy.special import digamma, gammaln, logsumexp, softmax, xlogy

from .data import load_data, split_premises
from .models import fit
from .units import LN2, mark_scores

CAP = 20
BUDGETS = (1, 2, 5, 10)
SEEDS = range(1000, 1100)
CLASSES = np.arange(3)


def states():
    """Index all count triples and every possible one-vote update."""
    counts = np.array([v for v in itertools.product(range(CAP + 1), repeat=3) if sum(v) <= CAP])
    ids = {tuple(v): i for i, v in enumerate(counts)}
    step = np.full_like(counts, -1)
    for i, v in enumerate(counts):
        if v.sum() < CAP:
            step[i] = [ids[tuple(v + e)] for e in np.eye(3, dtype=int)]
    assert ids[(0, 0, 0)] == 0
    return counts, step


def posterior_table(counts, alpha, mass):
    """Integrate a discrete prior over (training draw, component) for one item."""
    total = alpha.sum(axis=1)
    log_prior = np.log(mass / mass.sum()) + gammaln(total) - gammaln(alpha).sum(axis=1)
    probabilities, moments, entropy, evidence = [], [], [], []
    for start in range(0, len(counts), 32):
        y = counts[start:start + 32]
        beta = alpha[None, :, :] + y[:, None, :]
        strength = beta.sum(axis=2)
        # The multinomial coefficient cancels within an item.
        log_weight = log_prior + gammaln(beta).sum(axis=2) - gammaln(strength)
        weights = softmax(log_weight, axis=1)
        mean = beta / strength[:, :, None]
        probabilities.append(np.einsum("bd,bdi->bi", weights, mean))
        # Second moments E[p_i p_j] of the item-specific Dirichlet mixture.
        scaled = mean * (weights / (strength + 1))[:, :, None]
        second = np.einsum("bdi,bdj->bij", scaled, beta)
        second[:, CLASSES, CLASSES] += scaled.sum(axis=1)
        moments.append(second)
        conditional_h = digamma(strength + 1) - (mean * digamma(beta + 1)).sum(axis=2)
        entropy.append((weights * conditional_h).sum(axis=1) / LN2)
        combinatorial = gammaln(y.sum(axis=1) + 1) - gammaln(y + 1).sum(axis=1)
        evidence.append(np.exp(combinatorial + logsumexp(log_weight, axis=1)))
    return tuple(np.concatenate(parts) for parts in (probabilities, moments, entropy, evidence))


def acquisition_table(counts, step, alpha, mass):
    q, joint, expected_h, evidence = posterior_table(counts, alpha, mass)
    depth = counts.sum(axis=1)
    active = depth < CAP
    np.testing.assert_allclose(q.sum(axis=1), 1)
    np.testing.assert_allclose(joint, joint.transpose(0, 2, 1))
    np.testing.assert_allclose(joint.sum(axis=2), q)
    np.testing.assert_allclose(joint[active] / q[active, :, None], q[step[active]])
    np.testing.assert_allclose(np.bincount(depth, weights=evidence), 1, atol=1e-10)
    entropy = -xlogy(q, q).sum(axis=1) / LN2
    latent = entropy - expected_h
    independent = q[:, :, None] * q[:, None, :]
    predictive = (joint * np.log2(joint / independent)).sum(axis=(1, 2))
    assert np.all(predictive >= -1e-10) and np.all(predictive <= latent + 1e-10)
    # Integrate over possible votes to control for corpus and depth alone.
    by_depth = np.bincount(depth, weights=evidence * predictive)
    return q, predictive, latent, entropy, by_depth[depth]


def make_tables(training_counts, training_source, output):
    counts, step = states()
    probabilities, scores = {}, {"uniform": -counts.sum(axis=1)[None, :].repeat(2, axis=0)}
    for model in ("source", "mixture"):
        alpha, weights = fit(model, training_counts, training_source, save_to=output)
        if weights is None:
            alpha = alpha[:, :, None, :]
            mass = np.ones(alpha.shape[:3])
        else:
            mass = np.stack([weights, 1 - weights], axis=2)
        np.savez(output / f"{model}.npz", alpha=alpha, mass=mass)
        tables = [
            acquisition_table(counts, step, alpha[:, s].reshape(-1, 3), mass[:, s].ravel())
            for s in (0, 1)
        ]
        q, predictive, latent, entropy, static = map(np.stack, zip(*tables))
        probabilities[model] = q
        scores[f"predictive_{model}"] = predictive
        if model == "mixture":
            scores.update(latent=latent, entropy=entropy, corpus_depth=static)
    print("Verified posterior identities for both models and corpora across", len(counts), "states")
    return step, probabilities, scores


def replay_panels(counts, rng):
    # A random permutation reconstructs an exchangeable panel from its histogram.
    panel = np.array([rng.permutation(np.repeat(CLASSES, c)) for c in counts])
    hidden = np.stack([(panel[:, CAP:] == k).sum(axis=1) for k in CLASSES], axis=1)
    np.testing.assert_array_equal(hidden.sum(axis=1), 100 - CAP)
    return panel[:, :CAP], hidden


def allocate(available, source, step, priorities, ties, rng):
    """Reveal the next vote only after selecting the item. No scoring panel is passed."""
    size = len(source)
    state = step[0, available[:, 0]]
    depth = np.ones(size, dtype=int)
    queue = []
    if priorities is not None:
        queue = [(-priorities[s, state[i]], ties[i], i) for i, s in enumerate(source)]
        heapq.heapify(queue)
    spent = size
    for budget in BUDGETS:
        while spent < budget * size:
            if priorities is None:
                i = rng.integers(size)
                while depth[i] == CAP:
                    i = rng.integers(size)
            else:
                _, _, i = heapq.heappop(queue)
            state[i] = step[state[i], available[i, depth[i]]]
            depth[i] += 1
            spent += 1
            if priorities is not None and depth[i] < CAP:
                heapq.heappush(queue, (-priorities[source[i], state[i]], ties[i], i))
        assert depth.sum() == budget * size and depth.max() <= CAP
        yield budget, state.copy(), depth.copy()


def within_corpus(available, source, step, priorities, ties, rng):
    """Spend exactly the same average budget in each corpus."""
    masks = [source == s for s in (0, 1)]
    streams = [allocate(available[m], source[m], step, priorities, ties[m], rng) for m in masks]
    for budget in BUDGETS:
        state = np.empty_like(source)
        depth = np.empty_like(source)
        for mask, stream in zip(masks, streams):
            _, state[mask], depth[mask] = next(stream)
        yield budget, state, depth


def run_replays(counts, source, step, probabilities, scores, output):
    policies = {**scores, "random": None, "stratified": scores["predictive_mixture"]}
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        available, hidden = replay_panels(counts, rng)
        ties = rng.random(len(counts))
        for rule, priorities in policies.items():
            allocator = within_corpus if rule == "stratified" else allocate
            for budget, state, depth in allocator(available, source, step, priorities, ties, rng):
                if rule == "uniform":
                    assert np.all(depth == budget)
                for model, table in probabilities.items():
                    q = table[source, state]
                    losses = -(hidden * np.log2(q)).sum(axis=1) / (100 - CAP)
                    rows.append(dict(seed=seed, budget=budget, policy=rule, predictor=model,
                                     loss=losses.mean(), snli_loss=losses[source == 0].mean(),
                                     mnli_loss=losses[source == 1].mean(), depth_sd=depth.std(),
                                     snli_depth=depth[source == 0].mean(), at_cap=(depth == CAP).mean()))
    with (output / "replays.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for model in probabilities:
        for budget in BUDGETS:
            data = [r for r in rows if r["budget"] == budget and r["predictor"] == model]
            uniform = np.array([r["loss"] for r in data if r["policy"] == "uniform"])
            for rule in policies:
                losses = np.array([r["loss"] for r in data if r["policy"] == rule])
                delta = losses - uniform
                if budget == 1:
                    np.testing.assert_allclose(delta, 0)
                print(model, budget, rule, "mean, delta, paired MCSE (bits/vote)",
                      *np.round([losses.mean(), delta.mean(), delta.std(ddof=1)/np.sqrt(len(delta))], 7))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    mark_scores(args.output)
    counts, source, premises, _ = load_data(args.data)
    train, dev = split_premises(source, premises)
    assert (train.sum(), dev.sum(), (~(train | dev)).sum()) == (1863, 631, 619)
    assert set(premises[train]).isdisjoint(premises[dev])
    tables = make_tables(counts[train], source[train], args.output)
    run_replays(counts[dev], source[dev], *tables, args.output)


if __name__ == "__main__":
    main()
