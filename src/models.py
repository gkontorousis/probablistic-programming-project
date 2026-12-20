"""Collapsed PyMC population models for 100-judgment training panels."""

import time

import arviz as az
import numpy as np
import pymc as pm
import pytensor.tensor as pt

SAMPLING = dict(draws=1000, tune=1000, chains=4, cores=1, random_seed=47)
ACCEPT = {"source": 0.95, "mixture": 0.93}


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


def sample_model(name, counts, groups):
    if name not in ("mixture", "global", "source", "hierarchy", "independent"):
        raise ValueError(f"Unknown model {name}")
    if counts.shape != (len(groups), 3) or (counts < 0).any() or not (counts.sum(1) == 100).all():
        raise ValueError("Expected three nonnegative counts summing to 100 per panel")
    start = time.monotonic()
    with pm.Model():
        if name == "mixture":
            mixture_prior(counts, groups)
        else:
            single_prior(counts, groups, name == "hierarchy")
        trace = pm.sample(
            **SAMPLING, target_accept=ACCEPT.get(name, .95), progressbar=False,
        )
    print(name, "seconds", round(time.monotonic() - start, 1),
          "divergences", int(trace.sample_stats.diverging.sum()),
          "max R-hat", az.rhat(trace).to_dataarray().max().item(),
          "min bulk ESS", az.ess(trace, method="bulk").to_dataarray().min().item())
    return trace


def fit(name, counts, groups, *, save_to=None):
    trace = sample_model(name, counts, groups)
    if save_to is not None:
        from .diagnostics import save_diagnostics
        save_diagnostics(trace, name, save_to)
    alpha = trace.posterior.alpha.values
    alpha = alpha.reshape(-1, *alpha.shape[2:])
    weights = trace.posterior.w.values.reshape(-1, 2) if name == "mixture" else None
    return alpha, weights
