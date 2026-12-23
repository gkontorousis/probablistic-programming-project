"""Posterior prediction for a new pair, equations (7) and (8)."""

import numpy as np
from scipy.special import gammaln, softmax

REVEALED = 5


def fitted_prior(path):
    """Flatten (draw, component) within each corpus, preserving the joint weights."""
    with np.load(path) as fit:
        return [(fit["alpha"][:, s].reshape(-1, 3), fit["mass"][:, s].ravel())
                for s in (0, 1)]


def empirical_prior(train_counts, train_source):
    """One equally weighted Dirichlet per training pair in the same corpus (§4.3)."""
    return [(train_counts[train_source == s] + 0.5, np.ones(sum(train_source == s)))
            for s in (0, 1)]


def posterior_table(counts, alpha, mass):
    """One next-vote probability vector per row of revealed counts, in E, N, C order."""
    # Eq. (7). M(y) and the common draw weight cancel under normalization.
    log_prior = np.log(mass / mass.sum()) + gammaln(alpha.sum(axis=1)) - gammaln(alpha).sum(axis=1)
    beta = alpha[None, :, :] + counts[:, None, :]
    strength = beta.sum(axis=2)
    log_weight = log_prior + gammaln(beta).sum(axis=2) - gammaln(strength)
    weights = softmax(log_weight, axis=1)

    # Eq. (8). Average the updated Dirichlet means over draws and components.
    q = np.einsum("bd,bdi->bi", weights, beta / strength[:, :, None])
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    if not np.all(q > 0):
        raise ValueError("Every response must retain positive probability")
    return q


def prediction_tables(priors):
    """Cache the 21 possible five-vote histograms. The third count is 5 - E - N."""
    grid = np.array([(e, n, REVEALED - e - n) for e in range(REVEALED + 1)
                     for n in range(REVEALED - e + 1)])
    tables = {}
    for model, corpora in priors.items():
        table = np.full((2, REVEALED + 1, REVEALED + 1, 3), np.nan)
        for s, (alpha, mass) in enumerate(corpora):
            table[s, grid[:, 0], grid[:, 1]] = posterior_table(grid, alpha, mass)
        tables[model] = table
    return tables
