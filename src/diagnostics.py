"""Sampler diagnostics (§4.2) and the three-way disagreement check (§5.3)."""

import arviz as az
import numpy as np
import pandas as pd

PANEL_SEED = 733
PANEL_REPLICATES = 1000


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


def panel_check(counts, source, priors, output):
    """Replicate observed panel statistics with each fitted predictive prior."""
    def three_way_share(x):
        selected = x[x.max(axis=1) < 60]
        return (selected.min(axis=1) >= 20).mean()

    # Keep the original source, mixture, empirical sampling order for seed 733.
    rng = np.random.default_rng(PANEL_SEED)
    rows = []
    for s in (0, 1):
        obs = counts[source == s]
        for model, prior in priors.items():
            alpha, mass = prior[s]
            samples = []
            for _ in range(PANEL_REPLICATES):
                index = rng.choice(len(alpha), len(obs), p=mass/mass.sum())
                x = rng.gamma(alpha[index])
                panels = rng.multinomial(100, x / x.sum(axis=1, keepdims=True))
                samples.append(three_way_share(panels))
            lo, mid, hi = np.quantile(samples, [.025, .5, .975])
            rows.append(dict(source=s, model=model, metric="ENC", observed=three_way_share(obs),
                             low=lo, median=mid, high=hi))
    pd.DataFrame(rows).to_csv(output / "panel_checks.csv", index=False)
