# Validation experiment 1 · Which votes help prediction?

**Preliminary · Pending manual review.** [Review findings](validation-v1-review.md) · [Run settings and SHA-256 digests](validation-bits-01-provenance.json)

**The strongest result is better prediction at equal depth.** With five judgments per pair, the two-component mixture lowered log loss by 1.12% relative to a single Dirichlet per corpus. Using the mixture to redistribute those same votes lowered loss by another 0.08% on average. Its interval includes zero. A simpler allocation rule was competitive, even though the simpler model gave worse predictions.

[Project plan](../project-plan.md) · [Draft notes](../report-draft.md) · [Reproduction commands](../../README.md) · [Supporting data audit](../eda/chaosnli.md)

## Design

| Corpus | Training pairs | Validation pairs | Reserved pairs |
|---|---:|---:|---:|
| SNLI | 903 | 308 | 303 |
| Matched MNLI | 960 | 323 | 316 |
| Total | 1,863 | 631 | 619 |

The validation pairs share 526 distinct premises. We fit both population models on the 100 new judgments per training pair. Each validation replay starts with one judgment per pair. The policies spend 2,524 more at the primary budget, for 3,155 total. No item can receive more than 20. Each policy faces the same vote order and the same separate 80-vote scoring panel. We average negative log predictive probability over all hidden judgments using base-2 logarithms. Each item has equal weight. The reserved panels were excluded from the analyses.

## Prediction and allocation

Differences are first condition minus reference, in bits per hidden vote. Negative values favor the first condition. The first two rows give each pair five votes. The others compare a policy with equal allocation at five votes on average. **All policy rows use the mixture predictor except the last**, where both conditions use the empirical predictor.

| Change | First loss | Difference | 95% premise bootstrap range | Replay MCSE |
|---|---:|---:|---:|---:|
| Mixture vs. single prior | 1.090722 | −0.012331 | [−0.015566, −0.009333] | 0.000197 |
| Empirical vs. mixture | 1.086057 | −0.004665 | [−0.006888, −0.002191] | 0.000128 |
| **Mixture gain policy** | **1.089811** | **−0.000911** | **[−0.003088, +0.001345]** | **0.000450** |
| Mixture gain with corpus quotas | 1.089838 | −0.000884 | [−0.002608, +0.001265] | 0.000337 |
| Information about latent probabilities | 1.089111 | −0.001612 | [−0.003747, +0.000568] | 0.000459 |
| Single-prior gain policy | 1.089154 | −0.001568 | [−0.002110, −0.001000] | 0.000164 |
| Empirical gain policy | 1.088367 | −0.002355 | [−0.004076, −0.000645] | 0.000352 |
| Empirical gain policy, empirical predictor | 1.083913 | −0.002145 | [−0.004094, −0.000291] | 0.000392 |

**The choice of reference matters.** The single-prior policy improves over equal allocation in these validation resamples. Compared directly with the mixture policy its difference is −0.000658 [−0.002973, +0.001664]. The empirical policy improves on the mixture policy by −0.001444 [−0.002594, −0.000352], but its difference from the single-prior policy is −0.000786 [−0.002617, +0.001012]. These paired comparisons all keep the mixture predictor fixed. We computed them by subtracting results within the same resampled pools. There is little evidence here to justify choosing the more complex policy over the single-prior rule.

The empirical prior gives each observed training panel a Dirichlet component with a half-count added per label. We introduced it after examining validation data. These secondary comparisons are exploratory and unadjusted for multiple comparisons. The primary contrast stays fixed.

### What the error bars measure

1. The Monte Carlo standard error (MCSE) uses the sample standard deviation of the 100 paired replay differences divided by 10. It describes uncertainty due to vote shuffling on this specific collection of items. Those shuffles repeatedly use the same people’s judgments.
2. The premise bootstrap resamples premises within each corpus, keeping associated hypotheses together. Within a replay, each repeated copy uses the same vote order and tie priority as the original. We rerun the policy with a budget of five times the resampled item count, average over replays, then take the 2.5th and 97.5th percentiles across 1,000 pools. The intervals are conditional sensitivity estimates. They omit refitting, new reader panels, possible dependence from shared workers and model selection.
3. The main result is compatible with a benefit of 0.00309 or a cost of 0.00135 bits. An interval spanning zero leaves the sign unresolved. The improvement from switching predictors at equal depth is roughly 13.5 times the observed improvement from reallocating votes.

### Where the votes go

| Policy with mixture predictor | SNLI votes per pair | SNLI loss | MNLI loss | Pooled loss |
|---|---:|---:|---:|---:|
| Equal | 5.00 | 0.940091 | 1.234358 | 1.090722 |
| Mixture gain | 5.75 | 0.924439 | 1.247504 | 1.089811 |
| Mixture gain with corpus quotas | 5.00 | 0.939418 | 1.233273 | 1.089838 |
| Single-prior gain | 5.22 | 0.933538 | 1.237543 | 1.089154 |
| Highest predictive entropy | 2.66 | 1.060261 | 1.223887 | 1.144019 |

The shared mixture policy shifts votes toward SNLI. Its improvement there almost cancels the deterioration on MNLI. Fixing the budget separately within each corpus leaves almost the same pooled score and slightly improves both corpus means relative to equal allocation. A curator who values both corpora can impose quotas at little apparent cost on these panels.

## Inference and recovery

All three fits used four sequential chains, 1,000 warmup steps and 1,000 retained draws per chain. Target acceptance was 0.95 for the single prior and 0.93 for the mixture. The posterior files preserve chain and draw dimensions. Across all fits we saw zero divergences and zero maximum tree-depth hits.

| Training fit | Max rank R-hat | Min bulk ESS | Min tail ESS | Min energy BFMI | Fit time |
|---|---:|---:|---:|---:|---:|
| Single prior | 1.0026 | 2,735 | 2,815 | 1.060 | 1.7 s |
| Mixture | 1.0039 | 1,877 | 1,936 | 0.993 | 27.4 s |
| Mixture on simulated panels | 1.0040 | 1,952 | 2,136 | 0.992 | 26.0 s |

The traces of the mixture weights and concentrations overlap across chains with occasional excursions. To check the acquisition decision directly, we computed gain tables separately for each of four chains. Across six chain pairs, two corpora and depths 1, 4 and 9, the lowest within-depth Spearman correlation was 0.9964. At depth four, the maximum probability-weighted absolute difference in gains was 0.000061 bits. Agreement within a depth does not guarantee identical decisions when comparing items at different depths.

### Can we recover a known two-vote distribution?

We generated one training-sized dataset with 903 and 960 items in two synthetic populations. The respective mixture weights were (0.70, 0.30) and (0.55, 0.45). Component concentrations in E, N, C order were (0.8, 1, 0.25) and (0.2, 1, 1) for the first population, and (6, 3, 0.6) and (0.6, 2, 1.5) for the second. We sampled an item’s component, its probability vector and a panel of 100 votes, then refit the mixture using only the counts and population indicators.

For every possible prefix of a given depth, we compared the fitted and true joint laws of the next two votes. Total variation (TV) is half the sum of the nine absolute probability errors. Both TV and absolute gain error are averaged using the true prefix probabilities. Spearman correlation ranks the possible prefixes equally within each population.

| Population | Votes seen | Mean joint TV | Mean absolute gain error | True mean gain | Rank correlation |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 0.01592 | 0.004160 | 0.093656 | 1.000 |
| 1 | 4 | 0.01175 | 0.000768 | 0.027168 | 0.936 |
| 1 | 9 | 0.00751 | 0.000165 | 0.008876 | 0.964 |
| 2 | 1 | 0.01048 | 0.000932 | 0.065567 | 1.000 |
| 2 | 4 | 0.00803 | 0.000634 | 0.020391 | 0.996 |
| 2 | 9 | 0.00610 | 0.000198 | 0.006851 | 0.997 |

The two-vote distributions are close in this simulation, yet some gain rankings change even with a correctly specified model. There are only three possible single-vote histories. Perfect rank correlation there is a weak check. One synthetic population pair cannot establish repeated-sample coverage or calibration across the prior.

## What remains uncertain

The mixture overproduces three-way disagreement in training. At four revealed votes its predicted average gain is close to the validation average, but some patterns reverse order. In simulation, changing the population from the fitted mixture to the empirical prior cuts the mixture policy’s gain from 0.00589 to 0.00296 bits. These checks make sensitivity to the population model a plausible explanation for the weak observed policy gain. They cannot identify a single cause. See the [one-step and simulation checks](../eda/chaosnli.md#how-the-model-can-misprice-a-vote).

## Reproducibility

The full run in bits, `runs/validation-bits-01/`, took 124.9 seconds. It used the original validation split and seeds. The [manifest](validation-bits-01-provenance.json) identifies the exact working-tree sources and artifacts. The base revision `f163154` contains the [original study](validation-v1-provenance.json). The implementation of the unit change was in the working tree when the new run started.

The split, training posterior samples, synthetic truth and training panel checks matched the original run exactly. We converted the original scores by dividing by $\ln 2$ and compared them to the new calculations. All 6,400 replay rows and all 800,800 bootstrap differences matched to within $2\times10^{-15}$ bits. The generator, calibration, recovery and chain stability tables also agreed to numerical precision. Thus the change of units leaves the signs, relative improvements and interval interpretations unchanged.

The [summary script](../../src/eda/summarize.py) reconstructs the eight contrasts, checks their interval bounds and verifies the paired Monte Carlo standard errors. The split uses seed 42, fitting 47, replay and generator seeds 1000–1099, bootstrap 29, panel checks 733 and recovery 841.

Raw files and charts are local and ignored by Git. The [README](../../README.md) gives the commands to regenerate them. Look under `runs/validation-bits-01/` for `record.md`, `config.json` and `run.log`. The `artifacts/` directory contains `intervals.csv`, `chain_stability.csv`, `recovery/truth.npz` and `recovery/recovery.csv`. The corresponding local figures are `docs/experiments/allocation-intervals.svg` and `docs/experiments/mixture-traces.png`.
