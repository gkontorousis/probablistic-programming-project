# Which sentence pair deserves the next vote?

**Preliminary version · Pending manual review.** See the [review record](experiments/validation-v1-review.md) for the limits of the current evidence and the outstanding decisions.

**Research question.** With a budget averaging five human judgments per sentence pair, can a Bayesian model improve prediction of future NLI judgments by deciding which pair to annotate next?

**Due December 22, 2026 at 23:59 Montréal time.** Submit reproducible source code and a 5–8 page conference-style report. [Course requirements](../project-requirements.md)

We will measure two effects separately. First, does a mixture of disagreement patterns improve prediction when every pair receives five votes? Second, with the predictor held fixed, does redistributing those votes help? The second question is the main experiment.

**Validation finding.** At five votes each, the mixture reduced log loss by 0.01233 bits per vote (95% premise bootstrap interval for the difference −0.01557 to −0.00933). Redistributing votes with this predictor changed loss by −0.00091 (−0.00309 to +0.00135). The evidence for improving prediction is stronger than the evidence for changing the annotation policy. The 619 test pairs remain unscored.

See the [validation findings](experiments/validation-v1.md) for measured effects, uncertainty and inference diagnostics. The [report draft](report-draft.md) develops the argument for the paper. The [data audit](eda/chaosnli.md) covers the dataset and supporting analyses.

[Model](#model-and-inference) · [Acquisition rule](#which-vote-to-buy) · [Evaluation](#evaluation) · [Implementation checklist](#implementation-checklist) · [Related work](#related-work)

## Motivation and data

In natural language inference (NLI), readers decide whether a premise entails a hypothesis, leaves it unresolved (neutral), or contradicts it. Consider “Two people are sitting at a restaurant” and “The people are having dinner.” Some readers might infer dinner. Others might allow for lunch.

If five votes split 3–2–0 across entailment, neutral and contradiction, what probability should we assign to the next reader choosing contradiction? A single Dirichlet prior adds the same set of pseudocounts to every item in a corpus. A mixture lets the votes themselves shift how much weight each of two sets of pseudocounts receives. Now compare that pair with another whose votes are unanimous. Which prediction would improve more from one additional judgment? Disagreement can persist even when its distribution is well estimated.

ChaosNLI provides 100 judgments per pair for 1,514 SNLI and 1,599 matched MNLI items. Selection required exactly three votes for the leading label in a separate five-person panel. We draw revealed and withheld votes from the 100-person panel. Our conclusions apply to similarly selected examples when densely annotated training data are available. [ChaosNLI data audit](eda/chaosnli.md#data-integrity-and-selection)

Split on exact premise text within each corpus, keeping all hypotheses for a premise together. Use 1,863 pairs to fit the models, 631 for validation and 619 for the final test. Only the evaluator sees the withheld counts.

## Model and inference

For an item $i$ from corpus $s$, let $z_i$ be its latent component, $p_i$ its three response probabilities and $c_i$ its observed counts. Assume readers' votes are exchangeable given $p_i$. The components describe patterns across items. Aggregate counts cannot identify groups of readers or establish why they disagree.

$$
w_s \sim \operatorname{Beta}(2,2),\qquad
z_i \sim \operatorname{Categorical}(w_s,1-w_s),
$$
$$
p_i \mid z_i,s \sim \operatorname{Dirichlet}(a_{s,z_i}),\qquad
c_i \mid p_i \sim \operatorname{Multinomial}(100,p_i).
$$

For each corpus and component, draw independent $b,u\sim\mathcal N(0,1)$ and $d\sim\operatorname{HalfNormal}(1)$. In entailment, neutral, contradiction order, set

$$
\log a_{s,z}=(b+t_z d,\ u,\ b-t_z d), \qquad t_1=+1,\quad t_2=-1.
$$

The first component favors entailment over contradiction on average and the second reverses that ordering. Either can favor neutral overall. The restriction distinguishes the components and could limit the model's fit. The comparison measures the combined effect of the mixture and its priors.

### Why these components?

In [Jiang and de Marneffe, Table 4](https://aclanthology.org/2022.tacl-1.78.pdf#page=9), among 604 high-disagreement MNLI items, 291 show E–N and 205 N–C, compared with 32 E–C and 76 three-way patterns. The model allows neutral to be common in either component. This descriptive pattern motivates the ordering without establishing that two components suffice.

As an exploratory check, use an equal-weight mixture of $\operatorname{Dirichlet}(c_j+0.5\mathbf 1)$ over training panels $j$ in the same corpus. Each component smooths one observed distribution, allowing more shapes than two broad components. It reuses the same training labels and requires no extra fitting. It can inherit sampling noise. Keep this comparison secondary because validation results motivated it.

### Fitting

Use Python 3.12, PyMC, NumPy, SciPy and ArviZ. Write $D(c;a)$ for the Dirichlet–multinomial probability mass and $(w_{s,1},w_{s,2})=(w_s,1-w_s)$. Integrate out each $p_i$ by conjugacy and sum over $z_i$ exactly. Each item contributes

$$
\log \sum_{z=1}^2 w_{s,z}D(c_i;a_{s,z})
$$

to the log likelihood. Evaluate this expression with log-sum-exp. The 14 remaining population parameters have a continuous, differentiable, nonconjugate posterior. Use PyMC's No-U-Turn Sampler (NUTS) for this step. [PyMC marginalization example](https://www.pymc.io/projects/examples/en/latest/mixture_models/dirichlet_mixture_of_multinomials.html)

### Prediction for a new pair

Use the training posterior as a fixed prior for each new item. The information revealed about one item affects only that item. For each training draw $d$ and component $z$, let $y$ be the revealed counts. Normalize jointly across draws and components within the item.

$$
r_{dz}(y) =
\frac{w_{s,z}^{(d)}D(y;a_{s,z}^{(d)})}
{\sum_{e,j}w_{s,j}^{(e)}D(y;a_{s,j}^{(e)})},
\qquad
\beta_{dz}=a_{s,z}^{(d)}+y,\qquad B_{dz}=\sum_a\beta_{dz,a}.
$$

The predictive probability of label $a$ is $q_a=\sum_{d,z}r_{dz}\beta_{dz,a}/B_{dz}$. This update gives more weight to population draws that make the observed votes plausible. The corpus-specific baseline uses the same equations with one component and independent standard normal log concentrations.

Training uses natural log densities. All scoring and acquisition formulas below use base-2 logarithms, so $H$, $I$ and log loss are in bits. A unit change rescales every priority by the same positive constant.

## Which vote to buy

Consider two conditionally independent votes on the same item, $A$ (the next purchased vote) and $V$ (a future vote to predict). They share an unknown item probability vector. Their joint probability given $y$ is the second moment of that vector.

$$
J_{ab}=P(A=a,V=b\mid y)=\sum_{d,z}r_{dz}
\frac{\beta_{dz,a}(\beta_{dz,b}+\mathbf 1[a=b])}{B_{dz}(B_{dz}+1)}.
$$

The model's expected decrease in log loss for a future vote is the mutual information between the two votes.

$$
U(y)=H(V\mid y)-\sum_a q_a H(V\mid y,A=a)
=\sum_{a,b} J_{ab}\log_2\frac{J_{ab}}{q_a q_b}.
$$

At each step, choose the eligible item with the largest $U$. Only that item's priority needs updating. With equally weighted items, the expected reduction in mean loss is $U/N$. This rule looks one step ahead. Its predictions depend on model fit, and a greedy decision need not maximize the value of the entire budget. [Prediction-oriented Bayesian active learning](https://proceedings.mlr.press/v206/bickfordsmith23a.html)

Two distinctions matter. Predictive entropy $H(q)$ measures how hard the next vote is to guess. Information about the latent probabilities, $H(q)-E[H(p)\mid y]$, measures how much the next vote teaches us about $p$. The primary rule values the reduction in uncertainty about another reader's vote.

## Evaluation

**Model-based check.** Simulate independent items with the validation corpus composition. For each, draw a population sample, component and probability vector, then simulate a stream of 20 votes. Under this model the conditional expected future log loss is the entropy of the updated prediction. Compare each policy with equal allocation in this setting and on real panels. The difference tests how far the model-implied benefit carries over. A discrepancy can reflect misspecification, finite-panel variability or the particular mix of items.

**Primary comparison.** Score predictive information gain against equal allocation at a mean of five votes using the same mixture predictor. Report policy minus equal-allocation loss in bits per hidden vote. Negative values favor the policy. The corpus-specific predictor provides a second comparison to isolate model quality from allocation.

1. In each replay, permute the 100 votes for each item independently. Place 80 in a common hidden scoring panel. Give every policy the same ordered stream of 20 purchasable votes per item and the same tie-breaking priorities. This simulates exchangeable arrival from aggregate counts.
2. Reveal one vote on every item. Spend the remaining $4N$ votes sequentially, with at most 20 total per item. At the primary budget this costs 3,155 votes on validation or 3,095 on test. Training panels are fixed and excluded from that cost.
3. Evaluate each allocation with both fitted predictors. For hidden counts $h_i$, compute $-\sum_i h_i^\top \log_2 q_i/(80N)$. Keep all items equally weighted. Also report average budgets of 1, 2 and 10, losses by corpus, and the distribution of spending.
4. Use 100 paired replays (seeds 1000–1099). For replay differences $\Delta_r$, report their average and Monte Carlo standard error $s_\Delta/\sqrt{100}$. This describes simulation uncertainty on these panels. Also resample whole premises within corpus 1,000 times (seed 29), rerun the shared allocation and compute a percentile interval on replay-averaged differences. Keep the training fit fixed. [Simulation study guidance](https://doi.org/10.1002/sim.8086)

| Allocation | What it tests |
|---|---|
| Equal votes per item | Does adaptation beat a strong simple policy? |
| Uniform random eligible item | What does uncontrolled variation in vote depth cost? |
| Highest predictive entropy | Does disagreement alone identify valuable votes? |
| Highest information about $p_i$ | Does learning the latent probabilities align with predicting future votes? |
| Predictive gain with one prior per corpus | Does the decision depend on mixture structure? |
| Predictive gain with the mixture | Main adaptive policy |
| Expected predictive gain by corpus and depth | Average $U(y)$ over model-generated count vectors at that depth. This uses corpus and count of votes alone. |
| Mixture predictive gain within each corpus | Spend exactly $5N_s$ votes in each corpus at the primary budget. This isolates targeting individual items from moving votes between corpora. |

Interpret the adaptive comparison alongside the strongest simple control. A gain over equal allocation that disappears with separate corpus budgets would weaken the case for targeting individual items. A gain in prediction with equal budgets can stand even if adaptation adds little.

## Implementation checklist

### 1. Training and acquisition

- [x] Verify the pinned environment, data hashes and premise split. Use the shared [data loader](../src/data.py) and [PyMC models](../src/models.py).
- [x] Implement joint draw and component weighting, two-vote moments, eight policies and a common scoring panel in [src/allocation.py](../src/allocation.py). Verify normalization, symmetry, the one-vote update identity and budget accounting.
- [x] Save a manifest with item IDs, corpus, premise hashes and split membership. The [validation command](../src/validation.py) only passes training and validation panels to the experiments. Reserve all 619 test items.

### 2. Validation and model checks

- [x] Compare all eight rules with two predictors on validation and check the fitted models' ability to reproduce the training data. [Validation comparisons](experiments/validation-v1.md#prediction-and-allocation) · [Posterior predictive checks](eda/chaosnli.md#what-the-models-reproduced)
- [x] Simulate votes from the fitted mixture. Verify the predictive information identity using the change in conditional entropy and estimate the expected allocation gain under the model. [Simulation code](../src/allocation_check.py) · [Simulation results](eda/chaosnli.md#what-the-fitted-model-predicts)
- [x] Test the primary difference with a premise bootstrap. Compare the flexible prior, simulate both populations and measure fifth-vote gains on human panels. [Implementation](../src/investigate.py) · [Diagnostics](eda/chaosnli.md#robustness-and-uncertainty)
- [x] Preserve the [sampler configuration](eda/chaosnli.md#configuration) and retain chain identities and sampler statistics. Check traces, divergences, rank-normalized R-hat, bulk and tail effective sample sizes, and stability of acquisition rankings across chains.
- [x] Fit a fixed-parameter simulated training set and check recovery of the two-vote probabilities, acquisition values and rankings. [Diagnostics and recovery](experiments/validation-v1.md#inference-and-recovery)

### 3. Final experiment (reserved)

This stage is deferred. Use validation for development and keep model or policy choices motivated by it clearly labeled as exploratory.

- [ ] Freeze the primary contrast, model settings, cap, budgets and replay seeds. Run once on the 619 reserved pairs. Save paired results for each replay, corpus and policy.
- [ ] Report both the gain from the predictor under equal allocation and the gain from changing allocation with the predictor fixed. Include the corpus-quota control and the best-performing comparison policy even if the primary rule loses.
- [ ] Produce the budget curve, corpus comparison, predictive check plot and diagnostics table. Keep conclusions conditional on the evaluated panels unless the full allocation is rerun within a premise bootstrap.

### 4. Package the submission

- [x] Have the validation command create a fresh `runs/<run-id>/` containing the log, configuration, split manifest, posterior draws, metrics and artifact paths. Record the exact command, Git revision, environment, data checksums, seeds, runtime and status in `record.md`. [Workspace rules](../AGENTS.md)
- [x] Provide a pinned environment and a [README](../README.md) covering data acquisition, tests, fitting, scoring and figure generation.
- [ ] Run the full validation command from a fresh checkout with a new environment. The staged export passed unit tests and summary reconstruction using the existing environment and saved results.
- [x] Draft the paper using validation evidence and link the derivations to the literature.
- [ ] Add the locked test results, verify the final claims and rebuild the paper.

### Writing workflow

Update [draft notes](report-draft.md) and keep numerical evidence in [experiment summaries](experiments/validation-v1.md). The separate [ICML paper](../report/report.tex) uses `./report/compile.sh` from the repository root. It writes `report/report.pdf`.

## Schedule

| Date | Deliverable |
|---|---|
| December 19 | Validation replays and model-based simulation |
| December 20 | Validation pipeline, diagnostics, recovery experiment and results tables |
| December 21 | Full writing day for the 5–8 page paper |
| December 22 | Reproducibility check, PDF review and submission by 23:59 |

## Related work

Gruber et al. use a mixture to study the stability of latent NLI class boundaries as label depth varies. This study targets the next reader’s response and tests whether a better predictor also allocates votes more effectively. [Gruber et al., 2024](https://aclanthology.org/2024.unimplicit-1.2/)

Crowd labeling often targets a correct class. Our reward is the log score of another judgment. Work on experimental design under model error motivates varying the simulated population while holding the predictor fixed. [Chen et al., 2015](https://jmlr.org/papers/v16/chen15a.html) · [Callahan and Catanach, 2026](https://proceedings.mlr.press/v300/callahan26a.html)

The acquisition rule specializes expected predictive information gain to two votes on one item. Related work allocates samples to control the largest distribution estimation error or selects examples to train a classifier. Here the objective is mean held-out log loss over a fixed set of items. [Bickford Smith et al., 2023](https://proceedings.mlr.press/v206/bickfordsmith23a.html) · [Shekhar et al., 2020](https://proceedings.mlr.press/v119/shekhar20a.html) · [Baumler et al., 2023](https://aclanthology.org/2023.findings-acl.658/)

ChaosNLI provides dense judgments on ambiguous examples. Distributed NLI studies prediction from text. Here the predictor receives a small sample of votes on the item being scored. [Nie et al., 2020](https://aclanthology.org/2020.emnlp-main.734.pdf) · [Zhou et al., 2022](https://aclanthology.org/2022.findings-acl.79/)

Population label distribution studies explore sharing information across sparsely annotated items. Dirichlet–multinomial mixtures are an established model for count data. Our contribution is to constrain the components using the entailment–contradiction distinction and test their predictive value within each corpus. [Liu et al., 2019](https://cdn.aaai.org/ojs/5286/5286-64-8387-1-10-20190926.pdf) · [Weerasooriya et al., 2020](https://arxiv.org/abs/2003.07406) · [Holmes et al., 2012](https://doi.org/10.1371/journal.pone.0030126)

Work on annotation budgets examines both the number of labels available during training and prediction of held-out raters. We hold training depth fixed and vary the number of judgments revealed for a new item. [Kohli, 2026](https://aclanthology.org/2026.pandora-1.4/) · [Wen et al., 2026](https://doi.org/10.3390/info17121236)

NLI disagreement can reflect ambiguity, task design and annotator behavior. Majority labels hide variation relevant to evaluating these models, which motivates scoring individual withheld judgments. [Jiang and de Marneffe, 2022](https://aclanthology.org/2022.tacl-1.78/) · [Baan et al., 2022](https://aclanthology.org/2022.emnlp-main.124/)
