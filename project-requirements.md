# Probabilistic Programming Final Project Requirements

This reference contains the assignment wording, report expectations and personal constraints. The [project plan](docs/project-plan.md) describes the study and implementation.

## Course and deadline

**University:** McGill University  
**Program:** MSc Computer Science (Non-Thesis)  
**Course:** Probabilistic Programming  
**Professor:** Tim O'Donnell  
**Deadline:** Tuesday, December 22, 2026, at 23:59  
**Weight:** 40% of the course grade

### Course assignment

> Individual final modeling project (40%). Each student will develop an original probabilistic model of some aspect of language. The project must formulate and implement a generative model and an appropriate inference procedure, evaluate the resulting model, and explain the modeling choices and results. Deliverables will include source code, a reproducible repository, and a written report.

### Additional clarification from the professor

When asked whether the project needs to concern linguistics, the professor responded:

> basically, anything using bayesian inference/probabilistic modeling would be fine

> linguistics would be great ofc

> but happy to support any topic you are interested in

The professor did not plan to release further detailed project specifications but was available to discuss project ideas.

### Written report

Based on additional information obtained during the course:

- Approximately **5–8 pages**, with around five pages as the minimum expectation.
- Written in the style of an AI conference research paper, such as NeurIPS or ICLR.
- Expected to include a motivation, research question, related work, methodology, experimental evaluation, results, and discussion.
- Explain the mathematics as it arises. Define notation, state any identity or property needed to follow a derivation, and show how it applies to the model (professor’s guidance, paraphrased).
- This is a graduate course project, not a thesis or submission to an actual research conference.

### What the project must accomplish

| Requirement | Interpretation |
|---|---|
| Original model | Design a meaningful probabilistic model or modification of an existing model. |
| Generative model | Specify how latent variables and observed data are probabilistically generated. |
| Inference | Implement a procedure for recovering posterior distributions. |
| Implementation | Produce working source code, preferably using a probabilistic programming framework. |
| Evaluation | Empirically assess the model, ideally against relevant baselines. |
| Explanation | Justify the assumptions, distributions, priors, inference method and results. |
| Reproducibility | Provide a repository with documentation, dependencies, data acquisition and experiment instructions. |
| Written report | Produce a research-style paper explaining the complete investigation. |

Baselines, ablation studies and convergence diagnostics are optional ways to strengthen the evaluation.

---

## Personal objectives and constraints

The student has a software engineering background, graduate-level machine learning and NLP coursework, but relatively limited practical experience with Bayesian modeling and probabilistic programming.

### Objectives

- Complete a credible graduate-level research project.
- Demonstrate understanding of probabilistic generative modeling.
- Gain practical experience with Bayesian inference.
- Produce something potentially useful as a portfolio project for Machine Learning Engineer and applied AI positions.
- Avoid a project that consists entirely of reproducing an existing paper.
- Maintain sufficient depth for a 5–8 page research report.

### Constraints

- Available computer: **M5 MacBook Air**.
- Willing to spend approximately $100–200 on additional compute if necessary.
- Preferably, the project should run locally on CPU.
- Avoid training large neural networks or LLMs.
- Avoid complicated data acquisition, extensive feature engineering or uncertain dependencies.
- Reserve at least one full day to write and finish the paper.

**Prioritize a scientifically sound, reproducible project that can be completed by the deadline.**
