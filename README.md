# Learning Patterns of Human Disagreement with Dirichlet Mixtures

[Research report (PDF)](report/report.pdf)

This project studies how well five votes predict another reader’s natural language inference judgment. On 619 held-out ChaosNLI pairs, a two-component Dirichlet mixture reduced mean log loss by 1.31% relative to a single Dirichlet per corpus. An exploratory empirical prior reduced loss by a further 0.40%.

The original study included this five-vote comparison. We narrowed the report to prediction after the test results were available. The commands below reproduce that comparison on the same held-out pairs.

## Reproduce the results

Clone the repository with Git and run these commands from its root with [uv](https://docs.astral.sh/uv/) and Python 3.12. The experiments run on CPU. Each run and summary needs a fresh output directory. The tests run offline once the dependencies are installed.

```bash
uv sync --locked
# Run the small unit tests for the code.
uv run --locked python -m unittest discover -s tests -v
# Fit on training pairs and evaluate the validation split.
uv run --locked python -m src.evaluation validation runs/validation
# Evaluate the reserved test split using the fits saved by validation.
uv run --locked python -m src.evaluation test runs/test --fit-run runs/validation
uv run --locked python -m src.eda.summarize runs/validation runs/validation/summary
uv run --locked python -m src.eda.summarize runs/test runs/test/summary
```

The [data loader](src/data.py) downloads [ChaosNLI](https://aclanthology.org/2020.emnlp-main.734/) from a [pinned mirror](https://huggingface.co/datasets/earino/chaosnli/tree/eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw) and checks both SHA-256 digests. For offline data access, append `--data /path/to/data` to either `src.evaluation` command. The directory must contain `chaosNLI_snli.jsonl` and `chaosNLI_mnli_m.jsonl`.

## How the experiment works

1. [Split by premise](src/data.py) within SNLI and MNLI (seed 42). All hypotheses for a premise stay together. We use the matched MNLI subset throughout.
2. The [validation command](src/evaluation.py) fits the [single Dirichlet and two-component mixture](src/models.py) on all 100 new judgments for each of 1,863 training pairs. Each model uses four chains with 1,000 warmup and 1,000 retained draws per chain (seed 47). Validation also runs the [diagnostics and three-way disagreement check](src/diagnostics.py) on training data.
3. [Predict another reader's judgment](src/prediction.py) on 631 validation pairs and 619 held-out test pairs. The test command checks the split manifest and reuses the training posteriors from the validation run. The exploratory empirical prior uses one equally weighted, smoothed component per training pair in the same corpus. This comparison was added after examining validation results.
4. [Score every predictor](src/scoring.py) on the same 100 random partitions per split (seeds 1000–1099). Each partition reveals five of the 100 new judgments per pair, leaves 15 unused and scores the fixed prediction against the last 80. The five original votes used for dataset selection are excluded. We bootstrap each split separately by resampling premises within each corpus 1,000 times (seed 29).

## Find the reported numbers

Each run writes `record.md`, `config.json`, `run.log` and `artifacts/`. The [summary command](src/eda/summarize.py) checks the paired scores, intervals and Monte Carlo standard errors before exporting the following files. Scores are in bits per withheld judgment. In the raw files, `source` denotes the single Dirichlet predictor and corpus IDs 0 and 1 denote SNLI and MNLI.

| Report | Output |
|---|---|
| Sections 4.1–4.2, splits and inference | Validation `artifacts/split.csv`, `run.log`, and the parameter and sampler CSVs |
| Figure 1 and Section 5.1 | Validation `summary/profiles.csv` gives component weights, E/N/C response probabilities and the prior share of each five-vote forecast. Multiply by 100 for percentages. |
| Table 1 | Each split's `summary/table1.csv` contains the single Dirichlet and mixture scores. Pooled loss weights each pair equally. |
| Section 5.2, exploratory comparison | Each split's `summary/exploratory.csv` contains the empirical prior scores. |
| Sections 4.4 and 5.2, paired uncertainty | Each split's `summary/reductions.csv` gives the absolute and percentage reductions, 95% bootstrap bounds in bits and Monte Carlo standard errors. Positive reductions favor the second model in each comparison. |
| Figure 2 and Section 5.3 | Validation `summary/three_way_percent.csv` compares observed training percentages with the median and central 95% range of 1,000 simulated datasets per model and corpus (seed 733). |

The raw `artifacts/intervals.csv` uses the subtraction order in each row name. For example, `mixture_minus_source` is negative when the mixture improves prediction. The summary reverses the sign and endpoint order to report a positive reduction. Percentage changes use unrounded losses.

## Build the paper

Run `./report/compile.sh` from the repository root with a LaTeX installation including latexmk, BibTeX and TikZ. The command builds [report/report.pdf](report/report.pdf) from [report/report.tex](report/report.tex). The two figures and the table are typeset directly in the source. The summary commands export their values for verification.

## AI use disclosure

We used OpenAI Codex to write the code that ran the experiments and produced the results reported in the paper. We manually inspected and verified key parts of the implementation, including the [model definitions](src/models.py) and the [calculation of log loss](src/scoring.py).

Codex also helped us identify and review relevant papers, draft passages and refine the wording of the report. We substantially revised the report’s content and structure through several rounds of manual review and editing.
