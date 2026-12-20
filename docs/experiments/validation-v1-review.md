# Preliminary validation review

**Preliminary snapshot · Manual review pending for the entire project**

The implementation, tests, [validation results in bits](validation-v1.md), [run manifest](validation-bits-01-provenance.json), figures, documentation and [eight-page report](../../report/report.pdf) all await manual review. Seven fixture tests passed and the recorded hashes matched 10 source files, four analysis scripts, 24 artifacts and the run configuration. These automated checks do not constitute approval for submission or test evaluation. All 619 test pairs remain reserved.

## Review of the original validation snapshot

December 20, 2026 · [Findings](validation-v1.md) · [Provenance](validation-v1-provenance.json) · [Working paper notes](../report-draft.md)

The [methods reviewer](../../.codex/agents/critical-reviewer.toml) and [implementation reviewer](../../.codex/agents/critical-implementation-reviewer.toml) assessed the existing validation study independently. Both found the evidence sufficient for a preliminary research snapshot. The review left the models, source code, budgets, experimental outputs and ICML manuscript unchanged. No new fitting, test scoring or oracle experiment took place.

**Unit update after review.** The review below records the original snapshot. Score values are now expressed in bits per vote for comparison with the [verified rerun](validation-v1.md#reproducibility). The rerun also added an automated MCSE check and an optional `--paper` figure export. The historical timing and verification notes below apply to the reviewed revision.

## What the evidence supports

At five judgments per item, the fitted mixture reduced validation log loss relative to the corpus-specific single prior by **0.012331 bits per vote**. Holding the mixture predictor fixed, adaptive allocation changed loss by **−0.000911** with a conditional 95% premise bootstrap range of **[−0.003088, +0.001345]**. The range allows a small benefit or cost. It cannot establish equivalence. The predictor comparison and the allocation comparison answer separate questions.

### Research review

| Finding | Response in this version |
|---|---|
| **Major.** The main effect is small, and selection on validation limits generalization. | The [draft](../report-draft.md) separates the original comparison from exploratory empirical-prior results. The bootstrap reuses panels and conditions on a fixed training fit. Replays measure vote-order variability. |
| **Major.** A better probability forecast need not choose better purchases. The global budget also shifts votes between corpora. | Added the direct single-prior versus mixture allocation comparison to the draft. With a common mixture predictor the difference is −0.000658 [−0.002973, +0.001664]. The corpus-quota result also spans zero. Avoid declaring a winning policy or a demonstrated targeting benefit. |
| **Major.** Originality is limited to the combination of the ordering constraint, per-item prediction and the controlled allocation task. The ordering constraint alone was never isolated. | The draft distinguishes the target from inference of latent labels in [Gruber et al.](https://aclanthology.org/2024.unimplicit-1.2/) and selection for classifier training in [Baumler et al.](https://aclanthology.org/2023.findings-acl.658/). The information criterion builds on [Bickford Smith et al.](https://proceedings.mlr.press/v206/bickfordsmith23a.html). |
| **Minor.** The simulated panel check draws independently from a fitted predictive prior per item. | Clarified the replication procedure. A single synthetic recovery fit checks implementation under one known model. The crossed simulation shows sensitivity. Neither identifies the cause of the real-panel discrepancy. |

The review used [Field and Welsh](https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf) as a precedent for resampling clusters. Exact interval coverage for this budget-coupled statistic remains unverified. The [rank-based sampling diagnostics](https://doi.org/10.1214/20-BA1221) address computational stability, while [simulation-based calibration](https://arxiv.org/abs/1804.06788) would require repeated draws and refits beyond the single recovery example.

**Open question about attainable improvement.** A predictor given the true item probabilities would measure irreducible uncertainty for new independent votes under a specified population law. A hindsight allocation using hidden labels would give a different, optimistic benchmark for a particular replay. Neither identifies the best achievable sequential policy with only the permitted vote history. The present study estimates no oracle ceiling or fraction of recoverable loss.

### Implementation review

| Finding | Response in this version |
|---|---|
| **Major.** The recorded base revision `97273b2` predates the uncommitted implementation. A checkout of that revision cannot reproduce the run. | Added a [sanitized manifest](validation-v1-provenance.json) of observed settings, dependencies, seeds and hashes. Verified all nine recorded source hashes against the staged snapshot. Raw artifacts stay local. |
| **Minor.** Aggregate score tables and the bootstrap difference tensor do not contain complete replay streams. | Corrected the [README](../../README.md). Seeds, data ordering and the original random-number implementation are needed to reconstruct stream order, tie priorities and cluster multiplicities. |
| **Minor.** The [summary script](../../src/eda/summarize.py) imports MCSE values for the eight original comparisons. | Independently checked all eight against the sample standard deviation of the 100 original-pool differences divided by ten. Maximum absolute discrepancy was below $10^{-15}$. An automated regression test for a perturbed MCSE remains a follow-up. |
| **Minor.** The working paper's time and figure have separate provenance. | The paper's 27.8 s comes from `validation-allocation-01`. The consolidated `validation-v1` run took 27.7 s for that fit. The bundled [figure](../../report/fifth-vote.pdf) used the mixture rows at depth four from `validation-robustness-03/artifacts/calibration.csv`, byte-identical to the v1 table. The [plot script](../../src/eda/plot_robustness.py) writes an SVG for analysis. It does not update the paper PDF. |

## Verification and handoff

- Six fixture tests passed in the repository and in an isolated export of the staged files using the existing Python environment. The export also regenerated the two summary CSVs byte for byte from the saved validation run.
- The split manifest contains 3,113 unique item IDs with no premise hash spanning partitions. All 619 reserved pairs remain excluded from fitting, tuning and scoring.
- All numerical CSV values and posterior samples checked were finite. PyMC's unused `largest_eigval` and `smallest_eigval` sampler fields contain expected missing values. The validation summaries do not depend on them.
- The ICML sources, checked-in PDF and model files are frozen. Git's whitespace check flags existing spacing in the ICML template and final blank lines in several Python files. These were preserved to keep the reviewed snapshot intact.

**Pending human decisions**

1. Review the derivation, evaluation target, practical effect sizes and language around exploratory results before selecting final claims.
2. Verify the full workflow in a new environment from the committed snapshot. The isolated verification reused the installed environment and saved outputs.
3. Reconcile the ICML paper with the reviewed Markdown and confirm figure provenance before submission. Decide on the final protocol before authorizing any test evaluation.
