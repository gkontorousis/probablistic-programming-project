# Which sentence pair deserves the next vote?

[Research report (PDF)](report/report.pdf)

This project asks how well a Bayesian model can predict another reader’s natural language inference judgment from a few votes, and whether that model can allocate a fixed annotation budget. On 619 held-out ChaosNLI pairs, a two-component Dirichlet mixture reduced log loss by 1.31% relative to a single Dirichlet per corpus at five votes each. Adaptive allocation reduced pooled loss by a further 0.26%.

## Reproduce the results

Clone the repository with Git and run these commands from its root with [uv](https://docs.astral.sh/uv/) and Python 3.12. The experiments run on CPU. Each run and summary needs a fresh output directory.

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

Both commands run through the [evaluation module](src/evaluation.py), and the first word selects the evaluation split. `validation` fits the [population models](src/models.py) on all 100 votes for each of 1,863 training pairs, evaluates 631 validation pairs, and runs the [inference checks](src/diagnostics.py) and [simulations](src/investigate.py). `test` evaluates 619 reserved pairs and requires `--fit-run` pointing to the completed validation run; it reuses the saved training posteriors and does not refit the population models. Both splits use the same [allocation and scoring procedure](src/allocation.py). The summary commands verify the paired estimates, bootstrap intervals and Monte Carlo standard errors.

## Find the reported numbers

Each run writes `record.md`, `config.json`, `run.log` and `artifacts/`. Scores are in bits per withheld judgment. The primary comparison uses the mixture predictor under both policies at an average of five revealed votes per pair. Negative differences favor the adaptive policy.

| Report | Output |
|---|---|
| Section 5, inference checks | `artifacts/chain_stability.csv` and `artifacts/recovery/recovery.csv` in the validation run, plus its log |
| Tables 1 and 2 | Validation and test `summary/differences.csv` and `summary/policies.csv`, plus the printed loss summaries |
| Figure 1 and Section 6.3 | Validation `artifacts/calibration.csv` and the printed fifth-vote means |
| Section 6.4 and Table 3 | Validation `artifacts/panel_checks.csv`, `artifacts/generators.csv` and the printed simulation summary |
