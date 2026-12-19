# Suggested Project on Human Judgment in Natural Language Inference

This proposal explores hierarchical Bayesian estimation of human judgment distributions using ChaosNLI. Topic selection is open. The proposal has yet to be discussed with the professor. See the [project requirements](project-requirements.md) for the assignment brief and personal constraints.

## Project overview

### Working title

**When Five Labels Aren't Enough: Hierarchical Bayesian Estimation of Human Opinions in Natural Language Inference**

Alternative titles:

- **Hierarchical Bayesian Modeling of Annotator Disagreement in Natural Language Inference**
- **Recovering Human Label Distributions from Sparse NLP Annotations**
- **Uncertainty-Aware Estimation of Human Judgments in Natural Language Inference**

### Central idea

Many NLP datasets represent each example using a single correct label. However, human annotators frequently disagree because natural language can be ambiguous, subjective or open to interpretation.

Instead of treating disagreement as noise that should be eliminated, the project would model the **underlying distribution of human judgments**.

The motivating problem is that collecting numerous human annotations for every example is expensive. If we observe only a handful of annotations, can a Bayesian model recover a better estimate of what a larger population of annotators would say?

#### Primary research question

> Can a hierarchical Bayesian generative model recover human judgment distributions from sparse annotations more accurately than conventional frequency-based and globally pooled estimation methods?

#### Secondary research questions

1. Does sharing statistical information across similar examples improve predictions?
2. Does conditioning a prior on linguistic characteristics improve distribution estimation?
3. How does prediction quality change as the number of available annotations increases?
4. Can the model quantify uncertainty about human disagreement?
5. How much variation exists between different NLI datasets and types of sentence pairs?

---

## Background: Natural Language Inference

Natural Language Inference (NLI) is a standard NLP task in which a model receives two sentences:

- A **premise**, assumed to be true.
- A **hypothesis**, whose relationship to the premise must be determined.

The three conventional relationships are:

| Label | Meaning |
|---|---|
| Entailment | The hypothesis follows from the premise. |
| Neutral | The premise does not provide enough information to determine the hypothesis. |
| Contradiction | The hypothesis conflicts with the premise. |

### Illustrative example

**Premise:** Two people are sitting at a restaurant.

**Hypothesis:** The people are having dinner.

Different annotators may reason differently:

- Some may consider dinner to be implied.
- Others may consider the information insufficient because the people could be having lunch.
- A few might choose contradiction based on another interpretation.

Imagine that 100 annotators produced the following hypothetical distribution:

$$
\mathbf p=(0.35,0.60,0.05)
$$

where the entries represent entailment, neutral and contradiction.

A traditional dataset might retain only the majority label, **neutral**, discarding information about disagreement.

The proposed project instead attempts to estimate the entire probability vector.

Suppose only five annotations were available:

$$
\mathbf y=(3,2,0)
$$

The empirical frequency estimate would be:

$$
\hat{\mathbf p}=(0.6,0.4,0)
$$

But this is highly uncertain and potentially unrepresentative.

A Bayesian approach uses both those observations and information learned from other examples to construct a posterior distribution over plausible values of $\mathbf p$.

---

## Dataset: ChaosNLI

### Primary dataset

**ChaosNLI — Collective Human Opinions on Natural Language Inference Data**

Developed by Nie, Zhou and Bansal (EMNLP 2020).

- [Original repository](https://github.com/easonnie/ChaosNLI)
- [Original paper](https://aclanthology.org/2020.emnlp-main.734/)
- [PDF](https://aclanthology.org/2020.emnlp-main.734.pdf)

This dataset is particularly suitable because every example has 100 human annotations, allowing us to simulate situations in which only a small number are available and evaluate predictions against the remaining judgments. [aclanthology.org](https://aclanthology.org/2020.emnlp-main.734/?utm_source=chatgpt.com)

#### Dataset composition

| Subset | Examples | Annotators per example | Labels |
|---|---:|---:|---:|
| ChaosNLI-SNLI | 1,514 | 100 | 3 |
| ChaosNLI-MNLI | 1,599 | 100 | 3 |
| ChaosNLI-αNLI | 1,532 | 100 | 2 |
| Total | 4,645 | 100 | — |

For this project, use **SNLI and MNLI only**, providing:

- 3,113 sentence pairs.
- 311,300 human judgments.
- A shared three-category label space.

The abductive NLI subset should be excluded because it uses a different task and label structure. [GitHub](https://github.com/easonnie/ChaosNLI?utm_source=chatgpt.com)

#### Dataset format

The dataset documentation describes JSONL records with fields including:

```python
{
    "uid": "...",
    "label_count": [76, 20, 4],
    "label_dist": [0.76, 0.20, 0.04],
    "example": {
        "premise": "...",
        "hypothesis": "...",
        "source": "..."
    },
    "old_label": "...",
    "old_labels": [...]
}
```

The ordering of the three labels is:

```python
["entailment", "neutral", "contradiction"]
```

The sentence texts are included in the records, so separate data acquisition should not be necessary for extracting basic linguistic features. [GitHub](https://github.com/easonnie/ChaosNLI?utm_source=chatgpt.com)

#### Data acquisition

The original repository's current documentation provides a downloader:

```bash
git clone https://github.com/easonnie/ChaosNLI.git
cd ChaosNLI
python scripts/download_data.py
```

The repository now directs users to a Hugging Face community mirror because the original Dropbox download is unavailable. Verify the download in the new project's environment before proceeding. [GitHub](https://github.com/easonnie/ChaosNLI?utm_source=chatgpt.com)

#### Important dataset limitation

The SNLI and MNLI examples were deliberately selected from examples exhibiting disagreement in their original five annotations.

Therefore:

- They are not necessarily representative of all NLI examples.
- They are especially relevant to studying ambiguous examples.
- Generalization claims must be limited to similar populations.
- The empirical distribution of 100 judgments is not absolute ground truth; it is a relatively well-sampled estimate of collective opinion.

An annotation-budget experiment on this dataset can still be meaningful, provided this sampling characteristic is acknowledged. [aclanthology.org](https://aclanthology.org/2020.emnlp-main.734.pdf?utm_source=chatgpt.com#page=3)

---

## Proposed probabilistic generative model

### Problem formulation

For each example $i$:

- $x_i$: premise and hypothesis, possibly represented by linguistic features.
- $g_i$: observed group assignment.
- $n_i$: number of annotations available.
- $\mathbf y_i$: observed annotation counts.
- $\mathbf p_i$: unknown underlying probability distribution of human judgments.

For three labels:

$$
\mathbf p_i=(p_{i,E},p_{i,N},p_{i,C})
$$

subject to:

$$
p_{i,E}+p_{i,N}+p_{i,C}=1
$$

The fundamental distinction is that $\mathbf p_i$ is **latent**. We do not observe the population-level judgment probabilities directly; we observe individual human responses drawn from those probabilities.

---

### Model 1: Non-hierarchical Dirichlet–Multinomial

The simplest Bayesian generative model is:

$$
\mathbf p_i \sim \operatorname{Dirichlet}(\boldsymbol\alpha)
$$

$$
\mathbf y_i \mid \mathbf p_i
\sim \operatorname{Multinomial}(n_i,\mathbf p_i)
$$

The Dirichlet distribution is appropriate because it is a distribution over probability vectors.

The Multinomial distribution describes how $n_i$ independent categorical judgments are generated, conditional on $\mathbf p_i$.

If $\boldsymbol\alpha$ is known, the posterior has a closed form:

$$
\mathbf p_i \mid \mathbf y_i,\boldsymbol\alpha
\sim
\operatorname{Dirichlet}(\boldsymbol\alpha+\mathbf y_i)
$$

The posterior predictive probability of the next annotation for class $k$ is:

$$
P(y_{\text{new}}=k\mid\mathbf y_i,\boldsymbol\alpha)
=
\frac{\alpha_k+y_{i,k}}
{\sum_j\alpha_j+n_i}
$$

This is essentially Bayesian smoothing.

#### Limitation

Every sentence pair has the same prior distribution, regardless of its content or linguistic characteristics.

Also, if the prior is fixed, exact inference is available, so MCMC would not be necessary for this model alone.

---

### Model 2: Globally pooled Bayesian model

Instead of manually specifying the Dirichlet concentration parameters, learn them from the training data.

For instance:

$$
\theta_k\sim\mathcal N(0,1)
$$

$$
\alpha_k=\exp(\theta_k)
$$

$$
\mathbf p_i\sim\operatorname{Dirichlet}(\boldsymbol\alpha)
$$

$$
\mathbf y_i\sim\operatorname{Multinomial}(n_i,\mathbf p_i)
$$

The model learns a shared distribution of human judgments across training examples.

Unlike the fixed-prior model, we have uncertainty over the global concentration parameters themselves.

MCMC can estimate:

$$
p(\boldsymbol\alpha\mid \mathcal D_{\text{train}})
$$

This provides an important intermediate model and baseline for evaluating the proposed hierarchical extension.

---

### Model 3: Proposed hierarchical Bayesian model

The proposed original contribution is to allow the Dirichlet prior to depend on groups of sentence pairs.

Groups should be based on observable information available before seeing the annotations being predicted.

#### Candidate grouping variables

1. Dataset source: SNLI or MNLI.
2. Lexical overlap between the premise and hypothesis.

A simple implementation creates four groups:

| Group | Dataset | Lexical overlap |
|---|---|---|
| 1 | SNLI | Low |
| 2 | SNLI | High |
| 3 | MNLI | Low |
| 4 | MNLI | High |

The four-group approach is deliberately simple to minimize implementation risks.

#### Lexical overlap

One possible feature is Jaccard similarity:

$$
\operatorname{Overlap}(P,H)
=
\frac{|W_P\cap W_H|}
{|W_P\cup W_H|}
$$

where $W_P$ and $W_H$ are the word sets of the premise and hypothesis.

Define high versus low overlap using a threshold determined from the training set, such as its median.

Do not use the annotation entropy, final label distribution or withheld labels to define the groups.

#### Hierarchical prior

A possible model specification is:

$$
\theta_k\sim\mathcal N(0,1)
$$

$$
\tau\sim\operatorname{HalfNormal}(0.5)
$$

$$
z_{g,k}\sim\mathcal N(0,1)
$$

$$
\log\alpha_{g,k}=\theta_k+\tau z_{g,k}
$$

$$
\mathbf p_i\sim
\operatorname{Dirichlet}(\boldsymbol\alpha_{g_i})
$$

$$
\mathbf y_i\sim
\operatorname{Multinomial}(n_i,\mathbf p_i)
$$

The non-centered parameterization using $z_{g,k}$ is recommended for more stable MCMC sampling.

#### Interpretation

- $\theta_k$: global tendencies across all groups.
- $\tau$: magnitude of variation between groups.
- $z_{g,k}$: group-specific deviations.
- $\boldsymbol\alpha_g$: group-specific prior over label probabilities.
- $\mathbf p_i$: item-specific human judgment distribution.
- $\mathbf y_i$: collected human annotations.

The hierarchy allows **partial pooling**.

Rather than either assuming all examples have identical priors or estimating completely independent priors for every group, the model allows groups to be different while borrowing statistical information across them.

#### Why this is a generative model

The model explicitly describes how observations could be generated:

1. Sample population-level parameters.
2. Sample group-level deviations.
3. Construct group-specific Dirichlet parameters.
4. Sample an individual item's latent judgment distribution.
5. Generate individual annotations from that distribution.

More precisely, it is a **conditional generative model of human annotations given observed linguistic features**, not a generative model of the sentence texts themselves.

---

## What makes the model original?

The project does not need to invent a new probability distribution or MCMC algorithm.

The proposed contribution is the combination of:

1. A generative model of collective human judgment.
2. A hierarchical Bayesian prior conditioned on linguistic properties.
3. Partial pooling of knowledge across different groups of language examples.
4. An empirical investigation of label distribution recovery under different annotation budgets.

### Appropriate novelty claim

> We investigate whether feature-conditioned hierarchical Bayesian priors improve the estimation of human opinion distributions when only a small number of annotations are available.

### Inappropriate novelty claim

> We introduce the first hierarchical Bayesian model of annotator disagreement.

There is an extensive literature on Bayesian annotation modeling and human label variation. We should not claim that the general modeling approach is unprecedented without verifying this.

The originality is in the specific model formulation and experimental investigation, which is an appropriate ambition for a course project, subject to the professor's expectations.

---

## Inference procedure: MCMC

The student specifically wants to use MCMC.

### Why MCMC is appropriate here

With a fixed Dirichlet prior, the posterior over an individual probability vector is analytically tractable.

However, the hierarchical model introduces unknown:

- Global concentration parameters.
- Group-specific effects.
- The degree of variation between groups.

Their joint posterior generally does not have a convenient closed-form solution.

MCMC can approximate this posterior through sampling.

### Marginalize the individual latent variables

For computational efficiency, avoid explicitly sampling a separate three-dimensional latent probability vector for every training example.

Because the Dirichlet distribution is conjugate to the Multinomial, we can integrate out $\mathbf p_i$:

$$
p(\mathbf y_i\mid\boldsymbol\alpha_{g_i})
=
\int
p(\mathbf y_i\mid\mathbf p_i)
p(\mathbf p_i\mid\boldsymbol\alpha_{g_i})
\,d\mathbf p_i
$$

This results in the Dirichlet–Multinomial distribution:

$$
\mathbf y_i\sim
\operatorname{DirichletMultinomial}
(n_i,\boldsymbol\alpha_{g_i})
$$

This is mathematically equivalent to the original generative model but substantially reduces the number of variables MCMC must sample.

PyMC explicitly supports this distribution and provides examples of marginalizing Dirichlet–Multinomial models. [PyMC example gallery](https://www.pymc.io/projects/examples/en/latest/mixture_models/dirichlet_mixture_of_multinomials.html?utm_source=chatgpt.com)

### Recommended sampler

Use:

- **PyMC**
- **Hamiltonian Monte Carlo through the No-U-Turn Sampler (NUTS)**
- **ArviZ** for posterior analysis and diagnostics

Suggested initial settings:

| Setting | Development run | Final run |
|---|---:|---:|
| Chains | 2 | 4 |
| Warmup iterations | 300 | 1,000 |
| Posterior draws per chain | 300 | 1,000 |
| Target acceptance | 0.9 | 0.9–0.95 |

These are starting values, not guaranteed sufficient settings. Adjust based on diagnostics.

#### Diagnostics to report

- Trace plots.
- $\hat R$, ideally below approximately 1.01.
- Effective sample size.
- Number of divergent transitions.
- Posterior distributions of important parameters.
- Runtime.

### Posterior prediction

For a new test example with observed annotation counts $\mathbf y_i$, and one posterior sample of its group's prior parameters:

$$
\mathbf p_i^{(s)}
\sim
\operatorname{Dirichlet}
(\boldsymbol\alpha_{g_i}^{(s)}+\mathbf y_i)
$$

We can estimate its predictive probability vector by averaging the conditional posterior means over MCMC draws:

$$
\hat p_{i,k}
=
\frac{1}{S}
\sum_{s=1}^{S}
\frac{\alpha_{g_i,k}^{(s)}+y_{i,k}}
{\sum_j\alpha_{g_i,j}^{(s)}+n_i}
$$

This incorporates uncertainty over the learned prior parameters.

For the primary experiment, freeze the learned population-level posterior after training and update individual test-item probabilities using their observed counts. This is a practical modular prediction procedure. Strictly speaking, a fully joint Bayesian update would also allow the new observed counts to update the hyperparameters, which is unnecessary for the initial scope.

Credible intervals over an item's latent probabilities can be obtained from posterior samples.

---

## Experimental design

This is one of the strongest aspects of the proposed project: the evaluation can be constructed using real human judgments without collecting new annotations.

### Training and testing

Split the 3,113 examples into separate sets, such as:

- 80% training.
- 20% testing.

Use a fixed seed and stratify by dataset source or group when appropriate.

The model learns population-level parameters using the training examples and their full annotation counts.

The test examples are completely excluded from fitting the model.

For each test example:

1. Randomly reveal a small subset of its 100 annotations.
2. Predict its underlying distribution using those annotations.
3. Evaluate the prediction using the remaining hidden annotations.

This evaluates whether information learned from densely annotated training examples transfers to sparsely annotated test examples.

#### Annotation budgets

Investigate:

$$
n\in\{1,5,10,20\}
$$

Optionally include $n=0$ to illustrate prior-only prediction.

Because the dataset provides aggregated counts, randomly sample without replacement from those counts using a multivariate hypergeometric distribution or an equivalent sampling procedure.

Repeat the subsampling multiple times, preferably around 10–20 times, and average results. Use identical test splits and revealed annotations for every competing model.

#### Important leakage precautions

Never:

- Fit the priors using held-out test examples.
- Use withheld votes to calculate input features.
- Use the complete 100-vote distribution when making a test prediction.
- Tune the model based repeatedly on test results.
- Use different random revealed annotations for competing methods.

---

### Baselines

The minimum evaluation should compare the following approaches:

| Model | Description |
|---|---|
| Empirical frequencies | Normalize the observed annotation counts. |
| Laplace smoothing | Apply a fixed Dirichlet prior with concentration 1 for each category. |
| Globally pooled Bayesian model | Learn a single shared prior using MCMC. |
| Proposed hierarchical model | Learn partially pooled, group-specific priors using MCMC. |

For Laplace smoothing:

$$
\hat p_k=\frac{y_k+1}{n+K}
$$

where $K=3$.

If time permits, add an **independent group model** that estimates each group's prior separately without partial pooling. This would distinguish the benefit of group conditioning from the benefit of hierarchical sharing.

Raw empirical frequencies can assign zero probability to a label that appears among withheld votes. This results in infinite log loss. Either report that behavior honestly or define and document a small numerical probability floor. Do not silently modify the baseline.

#### Are neural network baselines necessary?

No.

The project concerns **estimating human judgment distributions given sparse observed annotations**.

A BERT or LLM-based system predicting labels from text alone solves a related but different problem, and would introduce avoidable compute and experimental complexity.

---

### Evaluation metrics

#### Primary metric: Held-out negative log-likelihood

Given a predicted distribution $\hat{\mathbf p}_i$ and withheld counts $\mathbf r_i$:

$$
\operatorname{NLL}_i
=
-\frac{1}{\sum_k r_{i,k}}
\sum_k r_{i,k}\log\hat p_{i,k}
$$

Lower is better.

This measures how much probability the estimated distribution assigns to human judgments that were not revealed to the model.

#### Secondary metric: Jensen–Shannon divergence

Compare the predicted distribution with the empirical distribution of the withheld annotations.

$$
\operatorname{JSD}(\mathbf p,\mathbf q)
=
\frac12 D_{\mathrm{KL}}(\mathbf p\Vert\mathbf m)
+
\frac12 D_{\mathrm{KL}}(\mathbf q\Vert\mathbf m)
$$

where:

$$
\mathbf m=\frac{\mathbf p+\mathbf q}{2}
$$

Lower is better.

Be careful to distinguish Jensen–Shannon divergence from its square root, Jensen–Shannon distance, in library implementations.

#### Optional metrics

- Brier score.
- Error in estimated annotation entropy.
- Majority-label accuracy.
- Synthetic credible-interval coverage.

Classification accuracy should not be the primary metric because recovering the entire human opinion distribution is the central objective.

---

### Synthetic experiment

Perform a small controlled experiment before using the real dataset.

1. Choose known global and group-specific Dirichlet parameters.
2. Generate item-specific latent probability vectors.
3. Generate synthetic annotation counts.
4. Fit the proposed model using MCMC.
5. Compare inferred parameters and latent probabilities against the values used to generate the observations.

This tests whether the implementation can recover known quantities and provides a valuable illustration of the full generative modeling and inference process.

It also provides a way to evaluate posterior uncertainty when the true latent probabilities are actually known, unlike in the real dataset.

---

### Expected hypotheses

These are hypotheses, not established results.

- **H1:** Bayesian estimation improves over unsmoothed empirical frequencies at small annotation budgets.
- **H2:** A learned population prior improves over fixed Laplace smoothing.
- **H3:** Group-conditioned hierarchical priors improve over a globally pooled prior when group distributions meaningfully differ.
- **H4:** The relative benefit of Bayesian priors decreases as the number of observed annotations increases.
- **H5:** Posterior uncertainty decreases as more annotations become available.

A negative result is acceptable. If lexical overlap does not improve prediction, this is still a scientifically meaningful finding about the usefulness of the proposed inductive bias.

---

## Relevant papers and reading plan

### Paper 1 — Essential

#### Nie, Zhou and Bansal (2020)

**What Can We Learn from Collective Human Opinions on Natural Language Inference Data?**

EMNLP 2020.

- [Paper](https://aclanthology.org/2020.emnlp-main.734/)
- [PDF](https://aclanthology.org/2020.emnlp-main.734.pdf)

This is the most important paper because it introduces ChaosNLI and motivates distributional evaluation instead of relying solely on majority labels. It also documents the dataset collection and shows difficulties conventional NLI systems encounter on examples with disagreement. [arxiv.org](https://arxiv.org/abs/2010.03532?utm_source=chatgpt.com)

**Read for:**

- Motivation.
- Dataset construction.
- Human disagreement.
- Evaluation metrics.
- Dataset limitations.

### Paper 2 — Essential

#### Zhou, Nie and Bansal (2022)

**Distributed NLI: Learning to Predict Human Opinion Distributions for Language Reasoning**

Findings of ACL 2022.

- [Paper](https://aclanthology.org/2022.findings-acl.79/)
- [PDF](https://aclanthology.org/2022.findings-acl.79.pdf)

This paper investigates methods for predicting distributions of human judgments, including MC Dropout, ensembles, recalibration and distribution distillation. [aclanthology.org](https://aclanthology.org/2022.findings-acl.79/?utm_source=chatgpt.com)

**Read for:**

- Existing approaches.
- Experimental design.
- Motivation for predicting distributions.
- How to distinguish our research problem from neural prediction of human opinions.

Our project differs by explicitly specifying a hierarchical probabilistic generative model and estimating item-level opinion distributions using sparse observed annotations.

### Paper 3 — Recommended

#### Baan et al. (2022)

**Stop Measuring Calibration When Humans Disagree**

EMNLP 2022.

- [Paper](https://aclanthology.org/2022.emnlp-main.124/)
- [PDF](https://aclanthology.org/2022.emnlp-main.124.pdf)

This investigates the shortcomings of evaluating calibration solely against majority labels when annotators disagree. [aclanthology.org](https://aclanthology.org/2022.emnlp-main.124/?utm_source=chatgpt.com)

**Read for:**

- Interpretation of uncertainty.
- Human disagreement.
- Choosing appropriate distributional evaluation metrics.

### Additional related-work search

Search Google Scholar, the ACL Anthology and Semantic Scholar using:

- `Bayesian hierarchical modeling annotator disagreement`
- `Dirichlet multinomial human annotation label distributions`
- `Bayesian estimation crowdsourced NLP labels`
- `probabilistic modeling human label variation`
- `ChaosNLI sparse annotations`
- `natural language inference lexical overlap annotation disagreement`
- `hierarchical Bayesian label distribution learning`

In particular, investigate the distinction between models that assume annotators are noisy observations of a single true label and models that treat disagreement itself as meaningful.

This distinction could strengthen the paper's motivation.

Do not spend more than two or three hours reviewing literature before starting implementation.

---

## Recommended implementation

### Technology stack

```text
Python
PyMC
ArviZ
NumPy
SciPy
Pandas
Matplotlib
scikit-learn
pytest
LaTeX
```

PyMC is preferred because the continuous hierarchical model and marginalized likelihood are straightforward to express using probabilistic programming.

#### Useful documentation

- [PyMC Dirichlet–Multinomial example](https://www.pymc.io/projects/examples/en/latest/mixture_models/dirichlet_mixture_of_multinomials.html)
- [PyMC documentation](https://www.pymc.io/projects/docs/en/stable/)
- [ArviZ documentation](https://python.arviz.org/en/stable/)
- [NeurIPS author instructions and templates](https://neurips.cc/)

### Suggested repository structure

```text
bayesian-nli-disagreement/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── configs/
│   ├── default.yaml
│   └── smoke_test.yaml
│
├── src/
│   ├── data.py
│   ├── features.py
│   ├── baselines.py
│   ├── models.py
│   ├── inference.py
│   ├── prediction.py
│   ├── evaluation.py
│   └── visualization.py
│
├── scripts/
│   ├── download_data.py
│   ├── run_synthetic.py
│   ├── fit_models.py
│   ├── evaluate_models.py
│   └── generate_figures.py
│
├── tests/
│   ├── test_data.py
│   ├── test_models.py
│   └── test_evaluation.py
│
├── results/
│   ├── metrics/
│   ├── posterior/
│   └── figures/
│
└── paper/
    ├── main.tex
    ├── references.bib
    └── figures/
```

Adapt this structure if it becomes unnecessarily elaborate. Reproducibility matters more than architectural sophistication.

#### Reproducibility requirements

The repository should include:

- Automated or documented dataset acquisition.
- Pinned or recorded dependency versions.
- Fixed random seeds.
- Clear training and evaluation commands.
- A fast smoke-test configuration.
- Saved model posterior samples.
- Saved experiment results.
- Scripts to regenerate figures and tables.
- Instructions for reproducing the paper's results.

#### Compute expectations

The marginalized model contains relatively few sampled parameters, even with thousands of examples.

Therefore:

- A GPU should not be necessary.
- The M5 MacBook Air should be a reasonable starting point.
- Cloud compute should not be purchased until an actual bottleneck is identified.

This is an expected feasibility advantage, not a measured benchmark. The project has not yet been implemented or timed on the laptop.

---

## Figures and tables for the research paper

Plan the experiments around producing useful scientific figures.

### Figure 1 — Probabilistic graphical model

Illustrate the hierarchy relating global parameters, group parameters, item-specific probabilities and observed annotations.

### Figure 2 — Dataset exploration

Show the distribution of human disagreement, potentially using annotation entropy across SNLI and MNLI.

This establishes the motivation for the model.

### Figure 3 — Performance versus annotation budget

The most important experimental figure.

- X-axis: number of revealed annotations.
- Y-axis: held-out negative log-likelihood or Jensen–Shannon divergence.
- One curve per competing model.

This directly answers the primary research question.

### Figure 4 — Posterior uncertainty

Select illustrative test examples and show:

- Observed annotation frequencies.
- Estimated posterior probabilities.
- Credible intervals.
- Withheld empirical judgment distributions.

Compare results as more annotations are revealed.

### Table 1 — Model comparison

| Model | NLL (1 vote) | NLL (5 votes) | NLL (10 votes) | NLL (20 votes) |
|---|---:|---:|---:|---:|
| Empirical frequencies | TBD | TBD | TBD | TBD |
| Laplace smoothing | TBD | TBD | TBD | TBD |
| Globally pooled Bayesian | TBD | TBD | TBD | TBD |
| Hierarchical Bayesian | TBD | TBD | TBD | TBD |

All values must come from actual experiments.

### Table 2 — Inference diagnostics

| Model | Max $\hat R$ | Min bulk ESS | Divergences | Runtime |
|---|---:|---:|---:|---:|
| Globally pooled | TBD | TBD | TBD | TBD |
| Hierarchical | TBD | TBD | TBD | TBD |

Additional plots can be moved to an appendix.

---

## Proposed research paper structure

Target approximately six pages of main content, subject to the actual formatting and page-count requirements.

| Section | Approximate length | Content |
|---|---:|---|
| Abstract | 0.2 pages | Problem, model, experiments and main results. |
| Introduction | 0.8 pages | Motivation and research question. |
| Related work | 0.7 pages | Human disagreement, distributional NLI, Bayesian annotation models. |
| Methodology | 1.5 pages | Generative process, graphical model, priors and likelihood. |
| Inference | 0.7 pages | Marginalization, MCMC and posterior prediction. |
| Experiments | 0.8 pages | Dataset, baselines, annotation budgets and metrics. |
| Results | 1.0–1.5 pages | Quantitative and qualitative findings. |
| Discussion and conclusion | 0.6 pages | Interpretation, limitations and future work. |

### Limitations worth discussing

- Dataset selection favors ambiguous examples.
- Annotators are assumed to be exchangeable conditional on item-level probabilities.
- The model does not explicitly represent individual annotator reliability or biases.
- Lexical overlap is a crude representation of linguistic relationships.
- The Dirichlet distribution imposes structural assumptions on label probabilities.
- There are only a few linguistic groups, so the degree of between-group variation may be estimated imprecisely.
- The 100 collected annotations approximate, rather than perfectly recover, population-level opinions.
- The method assumes access to densely annotated training examples.

These are legitimate scientific limitations and can strengthen the discussion rather than weaken the project.

---

## Draft four-day execution plan

This schedule was drafted on December 18. Update the milestones to reflect the time available if this topic is selected.

### Day 1 — December 18: Feasibility and implementation

- Read the core sections of the first two papers.
- Download and inspect ChaosNLI.
- Create the repository.
- Install dependencies.
- Implement data loading and lexical overlap.
- Implement annotation subsampling.
- Implement fixed-prior baselines.
- Implement globally pooled Dirichlet–Multinomial.
- Run a small synthetic MCMC experiment.

**End-of-day milestone:** Have working inference and at least one model producing posterior predictions.

**Critical decision point:** If the dataset is inaccessible or MCMC implementation is not working after several hours, simplify immediately.

### Day 2 — December 19: Complete models and experiments

- Implement the proposed hierarchy.
- Run prior predictive checks and synthetic recovery.
- Fit models on the real data.
- Check convergence.
- Correct sampling issues.
- Run initial benchmark experiments.
- Save posterior samples and results.
- Start writing methodology.

**End-of-day milestone:** Have the complete modeling pipeline and preliminary comparative results.

### Day 3 — December 20: Final evaluation and writing

- Run final MCMC configurations.
- Evaluate multiple annotation budgets.
- Generate figures and tables.
- Analyze successes and failures.
- Freeze the experimental scope.
- Write introduction, related work and experiments.

**End-of-day milestone:** All main results completed, and approximately half or more of the paper drafted.

### Day 4 — December 21: Finish the paper and repository

- Complete results, discussion and conclusion.
- Review all mathematical notation.
- Check citations.
- Produce the final PDF.
- Test repository reproducibility.
- Complete the README.
- Review deliverable requirements.

### December 22 — Submission buffer

- Fix remaining issues.
- Verify the report compiles.
- Verify all reported numbers against saved results.
- Submit before 23:59.

Avoid developing substantial new model features on December 22.

---

## Scope reduction strategy

If time becomes tight, retain:

1. One usable dataset.
2. A clearly formulated generative model.
3. MCMC inference.
4. A synthetic sanity check.
5. Fixed and globally pooled baselines.
6. A modest hierarchical extension.
7. An annotation-budget experiment.
8. A complete written report.

Remove, in this order:

- Additional linguistic features.
- Neural network comparisons.
- Additional datasets.
- Extensive prior sensitivity analysis.
- Optional calibration metrics.
- More complicated hierarchical structures.

If the hierarchical model has convergence problems, try stronger regularization, a non-centered parameterization, or a fixed pooling scale before abandoning it.

The project should not expand into:

- Fine-tuning language models.
- Developing a new sampler.
- Web application development.
- Large-scale data collection.
- Complex annotator-specific models requiring additional metadata.

---

## Optional Codex handoff

Use this prompt if you decide to assess the ChaosNLI proposal.

> I am completing an individual graduate-level probabilistic programming final project at McGill University, due December 22, 2026, at 23:59. The project requires an original generative probabilistic model, an appropriate inference procedure, empirical evaluation, reproducible source code, and a 5–8 page AI conference-style research report.
>
> My preferred inference method is MCMC, and my available computer is an M5 MacBook Air. I want a scientifically credible but deliberately manageable project that requires no large neural network training.
>
> The current proposed direction is hierarchical Bayesian estimation of human annotation distributions in natural language inference using ChaosNLI. See the accompanying project context for the research question, proposed mathematical model, datasets, evaluation procedure, baselines, relevant papers and implementation decisions.
>
> Assess feasibility by inspecting the available dataset, checking the mathematical formulation, reviewing directly relevant literature for overlapping approaches, and running a minimal synthetic experiment using PyMC and NUTS. Summarize the trade-offs to inform the topic choice.
>
> If I choose this topic, prioritize the smallest complete end-to-end experiment before adding sophistication. Ensure that the proposed model constitutes a meaningful extension over the baselines and that the evaluation contains no data leakage.
>
> Maintain a reproducible repository and document modeling decisions, mathematical assumptions, experiment configurations, numerical diagnostics, actual results and limitations as the project develops. These records will be used to write the final research report.
>
> Do not fabricate experimental outcomes or literature claims. If a modeling assumption or research direction turns out to be problematic, explain why and propose a simpler alternative.
>
> Given the deadline, prioritize feasibility, correct probabilistic reasoning, rigorous evaluation and completing the report over ambitious novelty.

---

## Proposal status

| Task | Status |
|---|---|
| Topic selection | Open |
| Public dataset identified | Complete |
| Dataset documentation inspected | Complete |
| Initial relevant literature identified | Complete |
| Generative model proposed | Complete |
| Inference method proposed | Complete |
| Baselines proposed | Complete |
| Experimental design proposed | Complete |
| Comprehensive novelty assessment | Pending |
| Professor's topic feedback | Not obtained |
| Dataset downloaded locally | Not verified |
| Implementation | Pending |
| MCMC feasibility benchmark | Pending |
| Experimental results | Pending |
| Written report | Pending |

---

## Other project directions considered

These notes capture the trade-offs discussed during topic exploration.

| Topic | Proposed direction | Reason not currently preferred |
|---|---|---|
| Time-series anomaly detection | Bayesian modeling of normal system behavior and anomalous server states | Abandoned in favor of other topics; time-series dynamics and anomaly evaluation introduce complexity. |
| Credit risk | Bayesian estimation of individual probabilities of default | Feasible and professionally relevant, but preference shifted toward language-related research. |
| Sports skill estimation | Bayesian estimation of latent player or fighter abilities | Interesting, but less directly related to the course. |
| MMA outcomes | Probabilistic fighter skill and matchup modeling | Requires historical data processing and careful modeling of fighter evolution. |
| LLM interpretability | Bayesian interpretation of in-context learning through latent task variables | More experimental uncertainty and potentially excessive compute and implementation effort. |
| Topic modeling | Latent probabilistic representations of text documents | Relevant, but requires choosing a meaningful extension beyond standard topic models. |
| NLP annotation disagreement | Hierarchical modeling of the distribution of human interpretations of text | Developed as the proposal above. |

### Previous anomaly detection discussion

We considered using generative probabilistic models to distinguish normal server behavior from anomalous behavior, including latent states corresponding to system conditions.

Potential benefits included:

- Interpretability.
- Uncertainty quantification.
- A natural application of anomaly detection.
- Relevance to ML engineering and infrastructure monitoring.

The Numenta Anomaly Benchmark (NAB) was considered. Some preliminary feasibility materials were prepared in earlier conversations.

However, the student explicitly decided to abandon this direction.

### Previous credit risk discussion

We considered building an original Bayesian credit default model, potentially using hierarchical effects to estimate default risk across borrower populations.

Potential advantages included:

- Natural Bernoulli likelihood.
- Interpretable risk factors.
- Posterior uncertainty in default probabilities.
- Conventional logistic regression baselines.
- Strong professional relevance to fintech and banking.

This remains a viable alternative if the project takes a different direction from NLP.

### Previous LLM discussion

We explored literature treating in-context learning as implicit Bayesian inference over latent concepts or tasks, including:

- Latent-variable interpretations of demonstration selection.
- Bayesian recovery of latent topics within language models.
- LLM-generated probabilistic programs.
- In-context learning in relatively small language models.

The main concern is that successful experimentation may depend on model choice, prompting, sufficient in-context learning capabilities and additional compute.

Given the deadline, this is unnecessarily risky.
