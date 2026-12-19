# Is ChaosNLI a good graduate probabilistic programming project?

*Feasibility review, December 19, 2026 · [Course requirements](project-requirements.md) · [Original proposal](chaosnli-project-proposal.md) · [Pilot code](chaosnli-pilot.py)*

**Yes. I would keep the data and change the main question.** The original hierarchy is technically sound and already clears the mathematical bar I would expect from the brief. Its weakest point is the interpretation of a win against a global baseline. A model that knows only which dataset an example came from achieves almost the same score. A small change to the model gives the paper a clearer contribution and fits comfortably on the available CPU.

> Given five votes on a new sentence pair, does allowing two patterns of disagreement within each corpus improve predictions of the remaining votes? How does the benefit change with the annotation budget?

Here, a pattern means a distribution over sentence pairs. In one component, entailment is more common on average than contradiction. In the other, the ordering reverses. Either component can have a high neutral rate. These are statistical patterns in votes. The data do not identify annotator types or establish the psychological causes of disagreement.

## How this meets the brief

| Course expectation | Assessment |
|---|---|
| Original probabilistic model of language | Strong fit if the paper motivates and tests the NLI-specific constraints on the two components. The underlying mixture family is established. A fixed smoothing exercise alone would be thin. |
| Generative process and inference | Model latent item probabilities and component membership, derive a marginalized likelihood, sample population parameters using NUTS, and derive a posterior prediction for a new item. This gives enough material for a graduate methods section. |
| Evaluation and explanation | Compare against a strong source-specific model, show what the model fails to reproduce, and quantify paired differences. A small or negative final effect is interpretable. |
| Reproducible code and paper | The pilot verifies feasibility. The submission still needs a documented run, saved results and figures, and a 5–8 page paper. |

The course brief supplies no point-by-point grading rubric. My judgment is that this supports a good graduate submission if the student can explain the derivation and complete the evaluation. A priority claim about inventing a new model family would be hard to defend.

## Literature and the contribution

- **The task and data.** Nie, Zhou and Bansal collected dense judgments for examples selected for earlier disagreement. Zhou, Nie and Bansal subsequently evaluated neural approaches to predicting opinion distributions from text. Our task gives the model a few current votes on the very item being evaluated. The comparison should hold that information fixed across methods. [Nie et al., 2020, §3.1](https://aclanthology.org/2020.emnlp-main.734.pdf) · [Zhou et al., 2022](https://aclanthology.org/2022.findings-acl.79/)
- **Sparse opinions and pooling.** Liu et al. studied population label distributions and clustering, and Weerasooriya et al. examined sharing labels across similar items when each has few observations. This literature anticipates much of the original motivation. The useful question is which assumptions about sharing improve prediction and by how much. [Liu et al., 2019](https://cdn.aaai.org/ojs/5286/5286-64-8387-1-10-20190926.pdf) · [Weerasooriya et al., 2020](https://arxiv.org/abs/2003.07406)
- **Closest work on budgets.** Kohli subsampled ChaosNLI to study how annotation depth affects trained neural models across metrics. Wen et al. also predicted held-out raters on the same item in emotion datasets. Varying the number of votes alone has clear precedents. Here the training panels stay dense while the information available for a new NLI item varies. [Kohli, 2026](https://aclanthology.org/2026.pandora-1.4/) · [Wen et al., 2026](https://doi.org/10.3390/info17121236)
- **Model family.** Dirichlet–multinomial mixtures have a long history in count modeling. The course-level contribution is the explicit entailment–contradiction constraint, the test of whether it helps beyond corpus identity, and the analysis of where it breaks down. This targeted review establishes precedent for the ingredients. It cannot establish priority for the combination. [Holmes et al., 2012](https://doi.org/10.1371/journal.pone.0030126)
- **Interpretation and scoring.** Jiang and de Marneffe document multiple sources of NLI disagreement, including annotation artifacts. Baan et al. explain why evaluating only against a majority label can obscure uncertainty. This supports scoring the withheld votes and keeping semantic interpretations modest. [Jiang and de Marneffe, 2022](https://aclanthology.org/2022.tacl-1.78/) · [Baan et al., 2022](https://aclanthology.org/2022.emnlp-main.124/)

## Data audit

I downloaded both JSONL files from the authors' pinned mirror and matched their SHA-256 checksums. The files contained 1,514 SNLI and 1,599 matched MNLI pairs, 3,113 distinct IDs, complete sentence texts and 311,300 new judgments. Every three-category count vector summed to 100 and agreed with its named counts in entailment, neutral, contradiction order. The two-label abductive task is outside this comparison. [Authors' downloader](https://github.com/easonnie/ChaosNLI/blob/master/scripts/download_data.py) · [Data mirror](https://huggingface.co/datasets/earino/chaosnli/tree/eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw)

All original panels had exactly three of five votes for the leading label. The experiment therefore estimates performance on examples selected for disagreement, given access to densely labeled training items. Five votes sampled from the new 100 can have any majority. Substituting the original five introduces a selection effect. The remaining votes are a finite sample from the annotation process.

I found 2,627 distinct premise strings, 455 of which occurred more than once. I split distinct premises within each corpus using seed 42. This yielded 1,863 training pairs, 631 validation pairs from 526 premises and 619 reserved pairs. The reserved pairs were checked for data integrity and excluded from fitting, scoring and model selection.

## Validation pilot

Mean negative log probability per withheld vote in nats. Lower is better. Each column gives the number of votes revealed on each validation pair.

| Model | 1 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|
| Add-one smoothing | 0.967754 | 0.795942 | 0.737387 | 0.699175 |
| One learned prior | 0.921414 | 0.768535 | 0.721975 | 0.692028 |
| One prior per corpus | 0.911254 | 0.764624 | 0.720014 | 0.691125 |
| Four independent corpus × overlap priors | 0.911960 | 0.764589 | 0.719963 | 0.691064 |
| Proposed four-group hierarchy | 0.911953 | 0.764574 | 0.719953 | 0.691062 |
| Two-component mixture per corpus | **0.897803** | **0.756070** | **0.715474** | **0.689236** |

At five votes the original hierarchy beat the global model by 0.00396 nats, but its difference from the corpus model was −0.00005 (95% interval −0.00086 to +0.00075). There were 439–496 training pairs per group, leaving little room for partial pooling to help. The comparison between independent groups and the hierarchy isolates that effect more closely. Overlap used lowercase word-set Jaccard similarity with a training median of 0.1875.

The mixture reduced loss relative to the corpus model by **0.00855 nats at five votes**, about **1.1%** (95% interval for the reduction 0.00635–0.01079). The reduction was 0.01285 on MNLI and 0.00405 on SNLI. The gain shrank from 0.01345 at one vote to 0.00189 at twenty. Intervals use 5,000 paired bootstrap resamples of whole validation premises conditional on these fitted models. They exclude training-set and model-selection uncertainty. These exploratory results need confirmation on the reserved split.

### Why the mixture helps, and what it misses

A single Dirichlet fixes the covariance structure once its mean and total concentration are specified. On MNLI training items, the correlation across pairs between neutral and contradiction vote shares was −0.078. In 1,000 simulated training panels, the corpus model produced a median of −0.462 (central 95% range −0.510 to −0.417). The mixture produced −0.098 (−0.180 to −0.023). An observed entailment vote can now shift the inferred component and change how the remaining probability is divided between neutral and contradiction.

Both models still spread too much mass across all three labels. In SNLI, only 8.1% of training pairs received at least ten votes for **each** label. Both models predicted about 18% at the median. Report this limitation alongside predictive accuracy. One informative model failure is enough for the discussion.

## Mathematics worth showing

For corpus $s$, draw an item component $z_i$ with probabilities $(w_s,1-w_s)$, then draw $p_i$ from a Dirichlet with vector $a_{s,z_i}$ and $c_i$ from a multinomial with 100 trials and probabilities $p_i$. Use a Beta(2,2) prior for each $w_s$. For each corpus and component, use independent standard normals $b,u$ and a half-normal $d$ with unit scale. In entailment, neutral, contradiction order, set

$$
\log a_{s,z}=(b+t_z d,\ u,\ b-t_z d),\qquad t_1=+1,\quad t_2=-1.
$$

This makes the two components distinguishable and imposes a substantive restriction. One component must favor entailment over contradiction on average, and the other must favor contradiction over entailment. The restriction could be too strong for some corpora. It says nothing about which label wins on a particular item.

Let $D(c;a)$ denote the Dirichlet–multinomial probability mass and $A_z$ the sum of entries of $a_{s,z}$. Integrating out the item probabilities and summing over the two components gives each item's likelihood $\sum_z w_{s,z}D(c_i;a_{s,z})$. Evaluate it on the log scale. This leaves 14 continuous parameters across both corpora. For each training posterior draw, update the component weights with the $n$ revealed votes $y$ and predict one more vote using

$$
r_z(y)=\frac{w_{s,z}D(y;a_{s,z})}{\sum_j w_{s,j}D(y;a_{s,j})},
\qquad
q_k(y)=\sum_z r_z(y)\frac{a_{s,z,k}+y_k}{A_z+n}.
$$

Average $q$ over draws before taking logs. This freezes the population posterior, as in the proposal. A fully joint Bayesian update would additionally reweight population draws by the marginal probability of $y$. The score evaluates one future vote at a time. The joint probability of a whole count vector is a different quantity.

**Exact evaluation is inexpensive.** At five votes there are just 21 possible revealed count triples, and at twenty there are 231. For a panel $c$, average the per-vote loss $-(c-y)^T\log q(y)/(100-n)$ over every feasible triple with weight $\prod_k {c_k \choose y_k}/{100 \choose n}$. This is sampling without replacement with the random subsampling error integrated out. Only the evaluator sees $c$. Raw frequencies can give infinite log loss, so add-one smoothing is the main fixed baseline.

## Feasibility and scope

Run `uv run chaosnli-pilot.py` from this directory, or append a directory containing the original two JSONL files. The pilot prints validation results without scoring the reserved split. I used Python 3.12 and PyMC 5.25.1 locally. Four sequential NUTS chains each used 1,000 warmup and 1,000 retained draws. The mixture took about 49 seconds including initial compilation, with zero divergences, maximum rank-normalized R-hat 1.004 and minimum bulk ESS 1,877. The centered version of the original hierarchy took about 23 seconds with zero divergences and maximum R-hat 1.002. These timings apply to the pilot's aggregated likelihoods. Local compute is sufficient.

| Date | Target |
|---|---|
| Dec 19 | Choose the question, work through the derivation, simulate one known two-component dataset and check recovery of predictive probabilities. Fix five votes as primary and the corpus model as the main comparator. |
| Dec 20 | Recheck diagnostics and one prior sensitivity setting on development data. Freeze the analysis, evaluate the reserved pairs once, save results, and generate a budget curve and posterior predictive check. |
| Dec 21 | Reserve the full day for the paper. Aim for six pages covering motivation and related work, derivation, inference, experimental design, results and limitations. |
| Dec 22 | Reproduce from the README, check figures and citations, and submit before 23:59. |

If time tightens, keep add-one smoothing, the corpus model and the mixture. Put the lexical-overlap investigation in a short exploratory paragraph. The strongest submission will explain why the single prior misses a particular pattern, how the mixture changes predictions and where both models still fail.
