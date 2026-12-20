# Which sentence pair deserves the next vote?

**Preliminary validation version · Pending manual review.** The 619 test pairs remain reserved. See the [review findings](docs/experiments/validation-v1-review.md) and [run provenance](docs/experiments/validation-v1-provenance.json).

A Bayesian model predicts human judgments on natural language inference pairs. We test whether the same model can spend a fixed budget of additional votes effectively.

[Project plan](docs/project-plan.md) · [Validation findings](docs/experiments/validation-v1.md) · [Draft notes](docs/report-draft.md) · [Data audit](docs/eda/chaosnli.md)

## Reproduce the validation study

Use Python 3.12 and uv from the repository root. Direct dependencies are pinned in [pyproject.toml](pyproject.toml).

```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run python -m src.validation runs/validation-reproduction
```

The tests use small fixtures. The validation command fits three models on CPU, including a recovery fit on simulated panels. It took about two minutes on the development machine with a warm compilation cache. Each invocation requires a fresh run directory. The validation command deliberately excludes all 619 reserved panels from model fitting and scoring.

The loader downloads the two ChaosNLI JSONL files from a [pinned mirror](https://huggingface.co/datasets/earino/chaosnli/tree/eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b/raw) and checks their SHA-256 digests. For offline execution, append `--data /path/to/directory` containing `chaosNLI_snli.jsonl` and `chaosNLI_mnli_m.jsonl`. See [Nie et al.](https://aclanthology.org/2020.emnlp-main.734/) for the collection protocol.

## Read a run

`record.md` links to the log and artifacts. `config.json` records package versions, seeds, input checksums, Git revision and source hashes. The following files are saved under `artifacts/`.

| Files | Contents |
|---|---|
| `split.csv` | Item IDs, corpus, premise hashes and split membership |
| `*_chains.npz`, `*_parameters.csv`, `*_sampler.csv` | Posterior and numeric sampler arrays by chain, parameter estimates and diagnostics |
| `source.npz`, `mixture.npz` | Flattened posterior concentrations and mixture weights for prediction |
| `replays.csv`, `contrasts.csv` | Aggregate scores per replay, predictor and policy, including the empirical-prior comparison |
| `intervals.csv`, `bootstrap.npy` | Summary intervals and paired differences by replay, pool and contrast. Pool zero is the original validation set. |
| `chain_stability.csv`, `recovery/` | Acquisition rankings across chains and synthetic truth compared with the recovered model |
| `panel_checks.csv`, `calibration.csv` | Replicated training panels and one-step gains at fixed depths |
| `risks.csv`, `generators.csv` | Model-implied acquisition value and sensitivity to changing the generator |

The code regenerates vote orders, tie priorities and premise multiplicities from seeds and the pinned data. The run saves aggregate results. The [experiment summary](docs/experiments/validation-v1.md) preserves the main figures in Git. Raw runs and generated tables and charts stay local. The first two commands below regenerate `differences.csv`, `policies.csv` and diagnostic plots in a directory of your choice. The last two regenerate the figures in `docs/eda/`.

```bash
uv run python -m src.eda.summarize runs/validation-reproduction docs/experiments
uv run python -m src.eda.plot_validation runs/validation-reproduction/artifacts docs/experiments
uv run python -m src.eda.plot_allocation runs/validation-reproduction/artifacts
uv run python -m src.eda.plot_robustness runs/validation-reproduction/artifacts
```

[Data loading](src/data.py), [model fitting](src/models.py), [adaptive allocation](src/allocation.py), [simulation](src/allocation_check.py), [uncertainty analysis](src/investigate.py) and [diagnostics](src/diagnostics.py) are coordinated by [the validation entry point](src/validation.py). Run modules from the project root with `python -m`. The supplementary [fixed-depth analysis](src/chaosnli_pilot.py) uses a different evaluation protocol, explained in the data audit.
