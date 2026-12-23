"""Five-vote predictions, paired log losses and the premise bootstrap (§§4.3–4.4)."""

import numpy as np
import pandas as pd

from .prediction import REVEALED

WITHHELD = 80
SEEDS = range(1000, 1100)
BOOTSTRAP_SEED = 29
BOOTSTRAP_REPLICATES = 1000
# Preserve the original artifact convention. The report expresses reductions positively.
CONTRASTS = ("mixture_minus_source", "empirical_minus_mixture")


def partition_panels(counts, rng):
    """Randomize the 100 new votes. Reveal the first five and score the last 80."""
    labels = np.arange(3)
    panels = np.array([rng.permutation(np.repeat(labels, c)) for c in counts])
    if panels.shape[1] != 100:
        raise ValueError("Expected 100 judgments per pair")
    revealed = (panels[:, :REVEALED, None] == labels).sum(axis=1)
    hidden = (panels[:, -WITHHELD:, None] == labels).sum(axis=1)
    return revealed, hidden


def pair_losses(table, source, revealed, hidden):
    """Keep each five-vote prediction fixed across the scoring panel (Eq. 9)."""
    q = table[source, revealed[:, 0], revealed[:, 1]]
    return -(hidden * np.log2(q)).sum(axis=1) / WITHHELD


def resample_premises(premises, source, repetitions=BOOTSTRAP_REPLICATES):
    """Give all hypotheses for a premise the same multiplicity in each resample."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.zeros((repetitions, len(source)), dtype=np.int32)
    for s in (0, 1):
        mask = source == s
        keys, inverse = np.unique(premises[mask], return_inverse=True)
        draws = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=repetitions)
        weights[:, mask] = draws[:, inverse]
    return weights


def compare(counts, source, premises, tables, output):
    """Use the same vote partitions and premise samples for every predictor."""
    n = len(counts)
    # Row zero is the original split. Each other row is reused over all 100 partitions.
    weights = np.vstack([np.ones(n, dtype=np.int32), resample_premises(premises, source)])
    sizes = weights.sum(axis=1)
    rows, boot = [], []
    for seed in SEEDS:
        revealed, hidden = partition_panels(counts, np.random.default_rng(seed))
        losses = {}
        for model, table in tables.items():
            loss = pair_losses(table, source, revealed, hidden)
            losses[model] = loss
            rows.append(dict(seed=seed, predictor=model, loss=loss.mean(),
                             snli=loss[source == 0].mean(), mnli=loss[source == 1].mean()))
        paired = np.column_stack([losses["mixture"] - losses["source"],
                                  losses["empirical"] - losses["mixture"]])
        # A premise may have multiple hypotheses, so resampled pair counts can vary.
        boot.append(np.einsum("ij,jk->ik", weights, paired) / sizes[:, None])

    scores = pd.DataFrame(rows)
    scores.to_csv(output / "contrasts.csv", index=False)
    print("Mean losses in bits per withheld judgment")
    print(scores.groupby("predictor")[["snli", "mnli", "loss"]].mean())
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
