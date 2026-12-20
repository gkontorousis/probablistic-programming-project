"""Retain chain structure and check the predictive quantities used to buy votes."""

from itertools import combinations

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEPTHS = (1, 4, 9)
RECOVERY_SEED = 841


def save_diagnostics(trace, name, output):
    """Keep numeric arrays with leading (chain, draw) dimensions, without pickle."""
    stats = trace.sample_stats
    arrays = {f"{prefix}__{key}": value.values
              for prefix, ds in [("posterior", trace.posterior), ("stats", stats)]
              for key, value in ds.data_vars.items() if value.dtype.kind in "biuf"}
    np.savez_compressed(output / f"{name}_chains.npz", **arrays)
    summary = az.summary(trace, round_to="none")
    summary.to_csv(output / f"{name}_parameters.csv")
    pd.DataFrame({
        "chain": stats.chain.values,
        "divergences": stats.diverging.sum("draw").values,
        "max_depth": stats.tree_depth.max("draw").values,
        "depth_limit_hits": stats.reached_max_treedepth.sum("draw").values,
        "bfmi": az.bfmi(trace),
        "mean_acceptance": stats.acceptance_rate.mean("draw").values,
    }).to_csv(output / f"{name}_sampler.csv", index=False)
    print(name, "minimum tail ESS", summary.ess_tail.min(), "minimum BFMI", min(az.bfmi(trace)))


def moments(grid, alpha, mass):
    from .allocation import posterior_table
    q, joint, _, evidence = posterior_table(grid, alpha.reshape(-1, 3), mass.ravel())
    gain = (joint * np.log2(joint / (q[:, :, None] * q[:, None, :]))).sum(axis=(1, 2))
    return joint, gain, evidence


def compare_moments(grid, reference, candidate):
    """Weight errors by the probability of reaching each prefix at fixed depth."""
    joint, gain, prob = reference
    other, estimate, _ = candidate
    for depth in DEPTHS:
        keep = grid.sum(axis=1) == depth
        w = prob[keep]
        np.testing.assert_allclose(w.sum(), 1)
        tv = np.abs(joint[keep] - other[keep]).sum(axis=(1, 2)) / 2
        error = abs(gain[keep] - estimate[keep])
        yield dict(depth=depth, joint_tv=np.sum(w * tv), gain_mae=np.sum(w * error),
                   mean_gain=np.sum(w * gain[keep]),
                   rank_correlation=spearmanr(gain[keep], estimate[keep]).statistic)


def stability(output):
    """Compare every pair of chains, keeping corpus and vote depth fixed."""
    from .allocation import states
    grid, _ = states()
    grid = grid[np.isin(grid.sum(axis=1), DEPTHS)]
    rows = []
    with np.load(output / "mixture_chains.npz") as draws:
        alpha, weight = draws["posterior__alpha"], draws["posterior__w"]
    for s in (0, 1):
        chains = [moments(grid, a[:, s], np.stack([w[:, s], 1 - w[:, s]], axis=-1))
                  for a, w in zip(alpha, weight)]
        for i, j in combinations(range(len(chains)), 2):
            for metric in compare_moments(grid, chains[i], chains[j]):
                rows.append(dict(source=s, chain_a=i, chain_b=j, **metric))
    pd.DataFrame(rows).to_csv(output / "chain_stability.csv", index=False)


def recovery(source, output):
    """One fixed-parameter recovery experiment, using training corpus sizes only."""
    from .allocation import states
    from .models import fit
    output.mkdir()
    rng = np.random.default_rng(RECOVERY_SEED)
    # Two synthetic corpora with different concentrations and component weights.
    alpha = np.array([[[.8, 1., .25], [.2, 1., 1.]],
                      [[6., 3., .6], [.6, 2., 1.5]]])
    mass = np.array([[.7, .3], [.55, .45]])
    z = (rng.random(len(source)) > mass[source, 0]).astype(int)
    gamma = rng.gamma(alpha[source, z])
    p = gamma / gamma.sum(axis=1, keepdims=True)
    counts = rng.multinomial(100, p)
    np.savez_compressed(output / "truth.npz", alpha=alpha, mass=mass, p=p,
                        counts=counts, source=source, component=z, seed=RECOVERY_SEED)
    fitted, weights = fit("mixture", counts, source, save_to=output)
    grid, _ = states()
    grid = grid[np.isin(grid.sum(axis=1), DEPTHS)]
    rows = []
    for s in (0, 1):
        truth = moments(grid, alpha[s], mass[s])
        posterior = moments(grid, fitted[:, s], np.stack([weights[:, s], 1-weights[:, s]], axis=-1))
        for metric in compare_moments(grid, truth, posterior):
            rows.append(dict(source=s, **metric))
    pd.DataFrame(rows).to_csv(output / "recovery.csv", index=False)

