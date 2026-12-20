# ChaosNLI data audit and validation results

[Project plan](../project-plan.md) · [Validation experiment and diagnostics](../experiments/validation-v1.md) · [Adaptive allocation](#adaptive-allocation) · [Fixed-depth analysis](#validation-results) · [Data audit](#data-integrity-and-selection)

**December 20, 2026.** The validation comparison uses 631 pairs. The descriptive vote summaries and predictive checks use training pairs. The full-file audit covers integrity and split membership only.

## Robustness and uncertainty

[Analysis code](../../src/investigate.py) · [Reproduce the study](../../README.md) · [Expanded validation results](../experiments/validation-v1.md)

All loss, gain and interval values here use **bits per vote**. The consolidated run `runs/validation-bits-01/` contains `record.md`, `artifacts/contrasts.csv` and `artifacts/bootstrap.npy`. This table covers the first four of eight contrasts. See the [run manifest](../experiments/validation-bits-01-provenance.json) for column order.

At five votes per item on average, the primary allocation difference is compatible with a small loss or a small gain. The predictor differences are larger and more consistent. Each row compares the same paired streams. The empirical prior uses one Dirichlet component per 100-vote training panel within corpus, adding 0.5 to each count.

| Contrast in bootstrap array order | Mean difference in bits | 95% premise interval |
|---|---:|---:|
| Mixture allocation minus equal, mixture predictor | −0.000911 | [−0.003088, +0.001345] |
| Mixture minus corpus predictor, equal allocation | −0.012331 | [−0.015566, −0.009333] |
| Empirical minus mixture predictor, equal allocation | −0.004665 | [−0.006888, −0.002191] |
| Empirical allocation minus equal, empirical predictor | −0.002145 | [−0.004094, −0.000291] |

The array has dimensions 100 replays × 1,001 pools × 8 contrasts. Pool zero is the validation set. For each other pool, draw the original number of premises with replacement within corpus (seed 29) and retain each premise's hypotheses together. Each copy reuses its vote stream and tie priority. Recompute the budget from the resampled item count and allocate again. Average over the 100 streams before taking percentiles. The accelerated allocation groups consecutive purchases by their running minimum priority. For the mixture policy it agreed with the priority queue on every original replay and ten resampled pools on the first replay. These approximate intervals condition on the training fit and sampled panels. They omit model selection, repeated annotators, and refitting. The empirical comparisons are exploratory. We added the empirical prior after inspecting validation results. With the mixture predictor held fixed, switching from equal allocation to the empirical policy changes the loss by −0.002355. The −0.002145 in the table uses the empirical predictor for both allocations.

### What the fitted components represent

The posterior summaries below come from the 4,000 saved mixture draws (`runs/validation-bits-01/artifacts/mixture.npz`). Normalize each concentration vector before averaging over draws. The last column averages its sum before normalization. The components differ in both the typical split and how dispersed items can be around it.

| Corpus | Component | Mean weight | E | N | C | Mean concentration |
|---|---|---:|---:|---:|---:|---:|
| SNLI | E above C | 0.716 | 0.387 | 0.483 | 0.130 | 1.79 |
| SNLI | C above E | 0.284 | 0.074 | 0.484 | 0.442 | 2.18 |
| MNLI | E above C | 0.529 | 0.626 | 0.310 | 0.064 | 10.08 |
| MNLI | C above E | 0.471 | 0.146 | 0.488 | 0.366 | 4.26 |

Neutral is the most probable label on average in both SNLI components. The MNLI component favoring entailment is much more concentrated, so a handful of votes can have less influence there. These are descriptions of fitted distributions over sentence pairs. They do not identify which readers share an interpretation.

### How the model can misprice a vote

- Simulated training panels (`runs/validation-bits-01/artifacts/panel_checks.csv`) use 1,000 replications (seed 733), drawing independently from each fitted prior per item. For panels with maximum count below 60, measure the fraction with every count at least 20. SNLI gives 6.82% observed, 18.50% mixture median and 7.57% empirical median. MNLI gives 13.30%, 20.46% and 14.25%. The empirical prior uses these training panels as component centers, making agreement unsurprising.
- One-step check (`runs/validation-bits-01/artifacts/calibration.csv`) integrates over all prefixes of lengths 1, 3, 4, 5 and 9 by sampling without replacement. Each possible next vote updates the prediction for a distinct remaining vote. The mixture predicts a mean fifth-vote benefit of 0.02766 bits on SNLI and 0.02005 on MNLI. Panel averages are 0.02721 and 0.02046. MNLI histories (0,4,0) and (1,3,0) have predicted benefits 0.04183 and 0.03116, yet measured benefits 0.02453 and 0.03022. These illustrative estimates lack individual intervals. [Figure source](../../src/eda/plot_robustness.py)
- Crossed simulation (`runs/validation-bits-01/artifacts/generators.csv`) uses 100 pools per generator (seeds 1000–1099), fresh independent items in validation corpus proportions and the generator's conditional distribution for scoring. With the mixture predictor and allocation rule fixed, the change from equal allocation is −0.005888 (MCSE 0.000327) under the mixture and −0.002961 (0.000328) under the empirical generator. The separate multi-budget simulation below uses a different sequence of random draws. Neither simulation identifies the cause of the real-panel discrepancy.

**Verification.** A matrix product warning (`runs/validation-robustness-01/record.md`) led to checking the same sums with explicit NumPy contractions. The five-vote simulator failure (`runs/validation-robustness-02/record.md`) was traced to indexing beyond the available prefix and fixed by using its actual length. Run 03 completed with finite outputs. Shared CSV results match run 01 and the largest absolute difference in their three shared bootstrap columns was below $8\times10^{-16}$ bits after conversion. The consolidated rerun in bits separately matched all 800,800 converted bootstrap values to within $2\times10^{-15}$ bits.

## Adaptive allocation

Across 100 paired validation replays with five votes per pair on average, the single-prior predictor with equal allocation scored 1.103053 bits per hidden vote. The mixture with equal allocation scored 1.090722. Holding the mixture predictor fixed and allocating by predictive information gain brought the loss to 1.089811. This policy beat equal allocation in 57 of 100 replays.

The [figure script](../../src/eda/plot_allocation.py) generates `docs/eda/allocation.svg` with the budget curves and corpus comparisons. The tables here preserve the values in Git.

### Policy comparison at five votes

All policies used the same 3,155-vote budget, starting with one vote on each of 631 pairs. Each replay used a common 20-vote pool and a disjoint 80-vote scoring panel per pair. All rows below use the **same mixture predictor**. Differences are relative to equal allocation. MCSE is the standard error across the paired replay differences.

| Policy | Mean loss | Difference | Paired MCSE |
|---|---:|---:|---:|
| Equal allocation | 1.090722 | 0 | — |
| Predictive information, mixture | 1.089811 | −0.000911 | 0.000450 |
| Predictive information, equal corpus budgets per pair | 1.089838 | −0.000884 | 0.000337 |
| Predictive information, single-prior allocator | 1.089154 | −0.001568 | 0.000164 |
| Information about latent probabilities | 1.089111 | −0.001612 | 0.000459 |
| Corpus and vote depth alone | 1.091568 | +0.000846 | 0.000383 |
| Random eligible item | 1.104139 | +0.013417 | 0.000546 |
| Predictive entropy | 1.144019 | +0.053297 | 0.001181 |

The two lowest observed means differ by just 0.000043 bits. The data give little reason to rank them. The main predictive information policy performed worse than both on average. Entropy spent the maximum 20 votes on roughly 9.6% of pairs. High disagreement can persist even when another vote adds little information.

### What the pooled average hides

The shared-budget predictive policy spent 5.75 votes per SNLI pair on average. Relative to equal allocation, SNLI loss fell by 0.01565 while MNLI loss rose by 0.01315. Giving each corpus exactly five votes per pair on average retained a similar aggregate gain and largely removed this trade-off. Both corpus means then improved slightly. A pooled score alone would obscure who benefits.

### What the fitted model predicts

For each synthetic item, the simulation draws a training posterior sample, a component, a probability vector and then votes. It uses the same corpus composition, cap and budget as the validation replays. We score expected future log loss using conditional entropy under the fitted model. The real replay uses the empirical log loss on hidden votes. Compare paired changes within each setting.

| Mean votes | Mixture predictive policy minus equal, synthetic | Same contrast, validation |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | −0.007066 | −0.001761 |
| 5 | −0.006084 | −0.000911 |
| 10 | −0.002324 | −0.000836 |

At five votes the simulation's paired MCSE is 0.000356. The fitted model implies a larger benefit than observed. This comparison tests the consequences of the fitted model's assumptions. It cannot identify a cause for the gap. The [three-way disagreement check](#what-the-models-reproduced) points to one potential source of model error.

### Scope and reproducibility

- Both predictors reweight training draw and component pairs jointly for each new item. For each of 1,771 possible count triples per corpus, the code checks probability normalization and joint symmetry. It also checks that conditioning the two-vote joint on one vote reproduces the updated prediction at every depth below 20. The simulation independently checks the entropy-drop formula.
- Replays use seeds 1000–1099. MCSE captures simulation error conditional on these data and fits. The 100 replays reuse the same validation items. They provide no independent estimate of generalization to fresh premises.
- The allocation and fixed-depth tables use different scoring protocols. The fixed-depth analysis averages predictions equally across training draws after updating components within each draw and scores every unrevealed vote. The allocation analysis reweights draws as well and reserves a common scoring panel. Use the equal-allocation row within the allocation analysis for all policy contrasts.
- [Validation implementation](../../src/allocation.py) with local output `runs/validation-bits-01/artifacts/replays.csv`.
- [Synthetic implementation](../../src/allocation_check.py) with local output `runs/validation-bits-01/artifacts/risks.csv`.
- [Plot code](../../src/eda/plot_allocation.py) reads the two CSVs and produces the budget and corpus figure. The example commands below use fresh output directories. The simulation consumes the validation fit. To reproduce all comparisons together, use the [validation workflow](../../README.md).

```bash
uv run python -m src.allocation runs/validation-replay/artifacts
uv run python -m src.allocation_check runs/synthetic-replay/artifacts runs/validation-replay/artifacts/mixture.npz
uv run python -m src.investigate runs/robustness-replay/artifacts --fit runs/validation-replay/artifacts
```

## Data integrity and selection

Both JSONL files matched the authors' SHA-256 checksums. The files contained 1,514 SNLI and 1,599 matched MNLI pairs, 3,113 distinct IDs, complete sentence texts and 311,300 new judgments. Every three-category count vector summed to 100 and agreed with its named counts in entailment, neutral, contradiction order. The two-label abductive task is outside this comparison. [Authors' downloader](https://github.com/easonnie/ChaosNLI/blob/master/scripts/download_data.py) · [Data mirror](https://huggingface.co/datasets/earino/chaosnli/tree/eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw)

All five-person selection panels had exactly three of five votes for the leading label. The experiment therefore estimates performance on examples selected for disagreement, given access to densely labeled training items. Five votes sampled from the new 100 can have any majority. Using the selection votes for prediction would introduce a selection effect. The remaining votes are a finite sample from the annotation process.

The audit found 2,627 distinct premise strings, 455 of which occurred more than once. The split groups exact premise strings within each corpus. This yielded 1,863 training pairs, 631 validation pairs from 526 premises and 619 reserved pairs. The reserved pairs were checked for data integrity and excluded from fitting, scoring and model selection.

| Corpus | Pairs | Unique premises | Premises occurring more than once |
|---|---:|---:|---:|
| SNLI | 1,514 | 1,268 | 228 |
| Matched MNLI | 1,599 | 1,359 | 227 |
| Total | 3,113 | 2,627 | 455 |

The audit found no empty premise or hypothesis and no duplicate premise–hypothesis pair within either file. A random row split could place the same premise on both sides of a comparison. The premise is also the resampling unit for uncertainty intervals.

## What the overlap groups captured

The overlap feature uses lowercase tokens extracted with `\w+` and measures Jaccard similarity between the two token sets. A value at or above the training median of 0.1875 put an item in the high group. The table shows training means of the 100-vote proportions, rounded separately.

| Corpus | Overlap | Pairs | Entailment | Neutral | Contradiction |
|---|---|---:|---:|---:|---:|
| SNLI | Low | 464 | 0.290 | 0.500 | 0.210 |
| SNLI | High | 439 | 0.318 | 0.514 | 0.168 |
| MNLI | Low | 464 | 0.340 | 0.438 | 0.222 |
| MNLI | High | 496 | 0.452 | 0.362 | 0.186 |

## Validation results

**Fixed-depth prediction.** Mean negative log probability per withheld vote in bits on the 631 validation pairs. Lower is better. Each column gives the number of votes revealed on each validation pair.

| Model | 1 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|
| Add-one smoothing | 1.396174 | 1.148301 | 1.063824 | 1.008696 |
| One learned prior | 1.329319 | 1.108762 | 1.041589 | 0.998385 |
| One prior per corpus | 1.314661 | 1.103119 | 1.038760 | 0.997082 |
| Four independent corpus × overlap priors | 1.315680 | 1.103069 | 1.038687 | 0.996995 |
| Partially pooled corpus × overlap priors | 1.315671 | 1.103047 | 1.038673 | 0.996992 |
| Two-component mixture per corpus | **1.295256** | **1.090778** | **1.032211** | **0.994357** |

At five votes, the mixture scored **0.01234 bits lower** than the corpus baseline, a reduction of about 1.1%. The paired 95% interval for mixture minus baseline was **[−0.01557, −0.00916]**. The reduction was 0.01854 on MNLI and 0.00584 on SNLI. It decreased from 0.019405 at one vote to 0.002725 at twenty across the combined sample.

The partially pooled overlap model differed from the corpus baseline by −0.00007 bits at five votes (95% interval −0.001247 to +0.001077). The high and low overlap groups differed in their training label frequencies, especially on MNLI. Once the corpus and five votes were available, the binary overlap feature added little predictive information.

Intervals use 5,000 paired bootstrap resamples of the 526 validation premises, retaining all pairs for each sampled premise. They condition on the fitted models and exclude training-set and model-selection uncertainty. The reserved test split will assess how well the validation findings generalize.

## What the models reproduced

We generated 1,000 replicated datasets per corpus and model using every fourth posterior draw and seed 733. Each replicate preserved the training sample size and 100 votes per item. The entries below show the observed statistic and the replicate median with its central 95% interval.

| Training statistic | Observed | One prior per corpus | Mixture per corpus |
|---|---:|---:|---:|
| SNLI neutral–contradiction correlation | −0.370 | −0.526 [−0.575, −0.473] | −0.454 [−0.517, −0.385] |
| MNLI neutral–contradiction correlation | −0.078 | −0.462 [−0.510, −0.417] | −0.098 [−0.180, −0.023] |
| SNLI pairs with ≥10 votes for each label | 8.1% | 18.2% [15.6%, 21.2%] | 18.1% [15.4%, 21.0%] |
| MNLI pairs with ≥10 votes for each label | 21.9% | 36.4% [32.8%, 40.0%] | 30.8% [27.4%, 34.5%] |

The correlations compare label shares across items. Because the shares sum to one, a correlation alone cannot establish how individual readers reason. The observed MNLI correlation fell inside the mixture's predictive interval. The observed SNLI correlation fell just outside it. Both models overestimated broad three-way support in both corpora.

## Sampling diagnostics

Four sequential NUTS chains used 1,000 warmup iterations and 1,000 retained draws per chain. Times are elapsed fit times in seconds, including compilation where applicable. The second execution reused the local compilation cache.

| Model | First fit | Repeat fit | Divergences | Max rank R-hat | Min bulk ESS |
|---|---:|---:|---:|---:|---:|
| Global | 7.9 | 1.4 | 0 | 1.0018 | 2,605 |
| Corpus | 2.8 | 1.3 | 0 | 1.0026 | 2,735 |
| Independent overlap groups | 2.0 | 1.9 | 0 | 1.0023 | 2,578 |
| Centered hierarchy | 23.3 | 3.3 | 0 | 1.0017 | 3,363 |
| Mixture | 49.4 | 27.2 | 0 | 1.0039 | 1,877 |

The timings in this table describe the two historical fits. Converting rounded values can change the last decimal. The fixed-depth table above uses the directly recomputed scores in bits. Add-one smoothing has a closed-form prediction.

## Fixed-depth run record

The table uses the fixed-depth rerun in `runs/fixed-depth-bits-01/run.log`. Per-corpus reductions are approximate conversions from the separate analysis. Run `uv run python -m src.chaosnli_pilot` from the repository root to print validation scores, sampler diagnostics and predictive checks. To use local files, append the directory containing `chaosNLI_snli.jsonl` and `chaosNLI_mnli_m.jsonl`. Per-corpus loss differences and overlap means come from the supplementary calculations listed below.

### Configuration

- **Data.** [Pinned mirror](https://huggingface.co/datasets/earino/chaosnli/tree/eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw) at `eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b`. File names and verified SHA-256 digests are in [FILES](../../src/data.py#L14).
- **Partition.** NumPy generator seed 42, sorted unique exact premise strings permuted within SNLI and then MNLI. Cut at the integer parts of 60% and 80% of the distinct premises in each corpus. The resulting pair counts were 1,863 / 631 / 619. Only training pairs contributed to fitting and the overlap threshold.
- **Inference.** Seed 47 for each fit, one CPU worker, target acceptance 0.95 for single-prior models and 0.93 for the mixture. Independent models used standard normal log concentrations. The hierarchy used global standard normal log means and a shared half-normal scale with standard deviation parameter 0.5. See the [mixture specification](../project-plan.md#model-and-inference).
- **Evaluation.** Enumerate revealed counts at 1, 5, 10 and 20 votes using exact hypergeometric weights. Use seed 29 for 5,000 paired premise bootstrap replicates and seed 733 for posterior predictive replication.
- **Environment.** Local arm64 macOS CPU, Python 3.12.13, PyMC 5.25.1, PyTensor 2.31.7, ArviZ 0.22.0, NumPy 2.2.6, SciPy 1.16.3, pandas 2.3.3, Matplotlib 3.10.9 and xarray 2026.12.0. The [project metadata](../../pyproject.toml) pins these packages.

<details>
<summary>Execution commands and artifact locations</summary>

The execution-time Git revision was unavailable. The tracked script is available at `0e0c3c8b2314ae6b371007c291cfeb541ffa1c71`. The historical commands below use placeholders for machine-specific paths. They describe a temporary working directory that held the standalone scripts. Use the module command above to reproduce the combined analysis from this repository. The tables in this document preserve the results. Console output was captured in the session without a persistent raw log.

```bash
cd "$PILOT_DIR"
run_chaos_pilot() {
    env MPLCONFIGDIR="$PILOT_DIR"/mpl PYTENSOR_FLAGS=base_compiledir="$PILOT_DIR"/pt MPLBACKEND=Agg .venv/bin/python -u "$@"
}
run_chaos_pilot pilot.py
run_chaos_pilot evaluate.py
run_chaos_pilot mixture.py
run_chaos_pilot compare.py
run_chaos_pilot "$PROJECT_ROOT/chaosnli-pilot.py" .
```

| Driver | Investigation and outputs relative to the working directory |
|---|---|
| `pilot.py` | Fit the global, corpus, independent group and hierarchical priors. Saved `global.npy`, `source.npy`, `independent.npy` and `hier.npy`. Checked the compressed likelihood against the log-gamma expression. |
| `evaluate.py` | Compared those fits with add-one smoothing. Printed per-budget losses and paired differences. |
| `mixture.py` | Fit the two-component model and saved `mix.npz` containing concentrations and weights. |
| `compare.py` | Printed mixture losses, per-corpus differences and predictive checks against the corpus baseline. |
| `chaosnli-pilot.py .` | Repeated the combined analysis from the verified local files. Printed aggregate scores, diagnostics, paired intervals and predictive checks. |

</details>
