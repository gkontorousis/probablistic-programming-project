# Validation experiment 1 · Which votes help prediction?

**Preliminary · Pending manual review.** [Review findings](validation-v1-review.md) · [Run settings and SHA-256 digests](validation-v1-provenance.json)

**The strongest result is better prediction at equal depth.** With five judgments per pair, the two-component mixture lowered log loss by 1.12% relative to a single Dirichlet per corpus. Using the mixture to redistribute those same votes lowered loss by another 0.08% on average. Its interval includes zero. A simpler allocation rule was competitive, even though the simpler model gave worse predictions.

[Project plan](../project-plan.md) · [Draft notes](../report-draft.md) · [Reproduction commands](../../README.md) · [Supporting data audit](../eda/chaosnli.md)

## Design

| Corpus | Training pairs | Validation pairs | Reserved pairs |
|---|---:|---:|---:|
| SNLI | 903 | 308 | 303 |
| Matched MNLI | 960 | 323 | 316 |
| Total | 1,863 | 631 | 619 |

The validation pairs share 526 distinct premises. We fit both population models on the 100 new judgments per training pair. Each validation replay starts with one judgment per pair. The policies spend 2,524 more at the primary budget, for 3,155 total. No item can receive more than 20. Each policy faces the same vote order and the same separate 80-vote scoring panel. We average negative log predictive probability over all hidden judgments using natural logarithms. Each item has equal weight. The reserved panels were excluded from the analyses.

## Prediction and allocation

Differences are first condition minus reference, in nats per hidden vote. Negative values favor the first condition. The first two rows give each pair five votes. The others compare a policy with equal allocation at five votes on average. **All policy rows use the mixture predictor except the last**, where both conditions use the empirical predictor.

| Change | First loss | Difference | 95% premise bootstrap range | Replay MCSE |
|---|---:|---:|---:|---:|
| Mixture vs. single prior | 0.756031 | −0.008547 | [−0.010790, −0.006469] | 0.000137 |
| Empirical vs. mixture | 0.752797 | −0.003234 | [−0.004774, −0.001519] | 0.000089 |
| **Mixture gain policy** | **0.755400** | **−0.000631** | **[−0.002141, +0.000933]** | **0.000312** |
| Mixture gain with corpus quotas | 0.755418 | −0.000613 | [−0.001808, +0.000877] | 0.000233 |
| Information about latent probabilities | 0.754914 | −0.001117 | [−0.002597, +0.000394] | 0.000318 |
| Single-prior gain policy | 0.754944 | −0.001087 | [−0.001463, −0.000693] | 0.000114 |
| Empirical gain policy | 0.754399 | −0.001632 | [−0.002825, −0.000447] | 0.000244 |
| Empirical gain policy, empirical predictor | 0.751311 | −0.001486 | [−0.002838, −0.000202] | 0.000272 |

**The choice of reference matters.** The single-prior policy improves over equal allocation in these validation resamples. Compared directly with the mixture policy its difference is −0.000456 [−0.002061, +0.001153]. The empirical policy improves on the mixture policy by −0.001001 [−0.001798, −0.000244], but its difference from the single-prior policy is −0.000545 [−0.001814, +0.000701]. These paired comparisons all keep the mixture predictor fixed. We computed them by subtracting results within the same resampled pools. There is little evidence here to justify choosing the more complex policy over the single-prior rule.

The empirical prior gives each observed training panel a Dirichlet component with a half-count added per label. We introduced it after examining validation data. These secondary comparisons are exploratory and unadjusted for multiple comparisons. The primary contrast stays fixed.

### What the error bars measure

1. The Monte Carlo standard error (MCSE) uses the sample standard deviation of the 100 paired replay differences divided by 10. It describes uncertainty due to vote shuffling on this specific collection of items. Those shuffles repeatedly use the same people’s judgments.
2. The premise bootstrap resamples premises within each corpus, keeping associated hypotheses together. Within a replay, each repeated copy uses the same vote order and tie priority as the original. We rerun the policy with a budget of five times the resampled item count, average over replays, then take the 2.5th and 97.5th percentiles across 1,000 pools. The intervals are conditional sensitivity estimates. They omit refitting, new reader panels, possible dependence from shared workers and model selection.
3. The main result is compatible with a benefit of 0.00214 or a cost of 0.00093 nats. An interval spanning zero leaves the sign unresolved. The improvement from switching predictors at equal depth is roughly 13.5 times the observed improvement from reallocating votes.

### Where the votes go

| Policy with mixture predictor | SNLI votes per pair | SNLI loss | MNLI loss | Pooled loss |
|---|---:|---:|---:|---:|
| Equal | 5.00 | 0.651621 | 0.855592 | 0.756031 |
| Mixture gain | 5.75 | 0.640772 | 0.864704 | 0.755400 |
| Mixture gain with corpus quotas | 5.00 | 0.651155 | 0.854840 | 0.755418 |
| Single-prior gain | 5.22 | 0.647079 | 0.857799 | 0.754944 |
| Highest predictive entropy | 2.66 | 0.734917 | 0.848334 | 0.792973 |

The shared mixture policy shifts votes toward SNLI. Its improvement there almost cancels the deterioration on MNLI. Fixing the budget separately within each corpus leaves almost the same pooled score and slightly improves both corpus means relative to equal allocation. A curator who values both corpora can impose quotas at little apparent cost on these panels.

## Inference and recovery

All three fits used four sequential chains, 1,000 warmup steps and 1,000 retained draws per chain. Target acceptance was 0.95 for the single prior and 0.93 for the mixture. The posterior files preserve chain and draw dimensions. Across all fits we saw zero divergences and zero maximum tree-depth hits.

| Training fit | Max rank R-hat | Min bulk ESS | Min tail ESS | Min energy BFMI | Fit time |
|---|---:|---:|---:|---:|---:|
| Single prior | 1.0026 | 2,735 | 2,815 | 1.060 | 1.7 s |
| Mixture | 1.0039 | 1,877 | 1,936 | 0.993 | 27.7 s |
| Mixture on simulated panels | 1.0040 | 1,952 | 2,136 | 0.992 | 25.8 s |

The traces of the mixture weights and concentrations overlap across chains with occasional excursions. To check the acquisition decision directly, we computed gain tables separately for each of four chains. Across six chain pairs, two corpora and depths 1, 4 and 9, the lowest within-depth Spearman correlation was 0.9964. At depth four, the maximum probability-weighted absolute difference in gains was 0.000042 nats. Agreement within a depth does not guarantee identical decisions when comparing items at different depths.

### Can we recover a known two-vote distribution?

We generated one training-sized dataset with 903 and 960 items in two synthetic populations. The respective mixture weights were (0.70, 0.30) and (0.55, 0.45). Component concentrations in E, N, C order were (0.8, 1, 0.25) and (0.2, 1, 1) for the first population, and (6, 3, 0.6) and (0.6, 2, 1.5) for the second. We sampled an item’s component, its probability vector and a panel of 100 votes, then refit the mixture using only the counts and population indicators.

For every possible prefix of a given depth, we compared the fitted and true joint laws of the next two votes. Total variation (TV) is half the sum of the nine absolute probability errors. Both TV and absolute gain error are averaged using the true prefix probabilities. Spearman correlation ranks the possible prefixes equally within each population.

| Population | Votes seen | Mean joint TV | Mean absolute gain error | True mean gain | Rank correlation |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 0.01592 | 0.002883 | 0.064917 | 1.000 |
| 1 | 4 | 0.01175 | 0.000532 | 0.018831 | 0.936 |
| 1 | 9 | 0.00751 | 0.000115 | 0.006152 | 0.964 |
| 2 | 1 | 0.01048 | 0.000646 | 0.045448 | 1.000 |
| 2 | 4 | 0.00803 | 0.000439 | 0.014134 | 0.996 |
| 2 | 9 | 0.00610 | 0.000137 | 0.004749 | 0.997 |

The two-vote distributions are close in this simulation, yet some gain rankings change even with a correctly specified model. There are only three possible single-vote histories. Perfect rank correlation there is a weak check. One synthetic population pair cannot establish repeated-sample coverage or calibration across the prior.

## What remains uncertain

The mixture overproduces three-way disagreement in training. At four revealed votes its predicted average gain is close to the validation average, but some patterns reverse order. In simulation, changing the population from the fitted mixture to the empirical prior cuts the mixture policy’s gain from 0.00408 to 0.00205 nats. These checks make sensitivity to the population model a plausible explanation for the weak observed policy gain. They cannot identify a single cause. See the [one-step and simulation checks](../eda/chaosnli.md#how-the-model-can-misprice-a-vote).

## Reproducibility

The recorded Git revision `97273b2` was the base at execution time. The implementation was still in the working tree. All nine recorded source hashes match the preliminary snapshot. The [sanitized manifest](validation-v1-provenance.json) preserves the original settings and identifies the saved artifacts. Its analysis-script hashes describe the scripts at review time. A fresh run can differ in timing and sampler metadata even with identical results.

The run took 124.4 seconds on the local CPU. The data split uses seed 42, fitting 47, replay and generator seeds 1000–1099, bootstrap 29, training panel checks 733 and recovery 841. The replay, simulation, panel, calibration, generator and contrast tables reproduced the saved validation outputs exactly. All four shared bootstrap contrasts matched across all 100 replays and 1,001 pools. The [summary script](../../src/eda/summarize.py) independently recomputes all eight observed contrasts from replay tables and checks their recorded intervals.

Raw files and charts are local and ignored by Git. The [README](../../README.md) gives the commands to regenerate them. Look under `runs/validation-v1/` for `record.md`, `config.json` and `run.log`. The `artifacts/` directory contains `intervals.csv`, `chain_stability.csv`, `recovery/truth.npz` and `recovery/recovery.csv`. The corresponding local figures are `docs/experiments/allocation-intervals.svg` and `docs/experiments/mixture-traces.png`.
