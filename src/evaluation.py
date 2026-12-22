"""Fit on training pairs and evaluate the validation or reserved test split."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import tomllib
import traceback

import numpy as np
import pandas as pd

from .units import SCORE_UNIT, mark_scores
from . import allocation, data, diagnostics, investigate, models


def manifest(directory, output, *, reserved_test=False):
    counts, source, premises, ids = data.load_data(directory)
    train, dev = data.split_premises(source, premises)
    if (train.sum(), dev.sum(), (~(train | dev)).sum()) != (1863, 631, 619):
        raise ValueError("Unexpected split sizes")
    names = np.select([train, dev], ["train", "validation"], default="reserved")
    rows = pd.DataFrame(dict(uid=ids, source=source, split=names,
                             premise_hash=[hashlib.sha256(p.encode()).hexdigest() for p in premises]))
    if rows.groupby("premise_hash").split.nunique().max() != 1 or not rows.uid.is_unique:
        raise ValueError("Split leakage or duplicate IDs")
    rows.to_csv(output / "split.csv", index=False)
    evaluation = ~(train | dev) if reserved_test else dev
    return (counts[train], source[train], counts[evaluation], source[evaluation],
            premises[evaluation])


def evaluate(directory, output, fit_run):
    training, groups, panels, source, premises = manifest(
        directory, output, reserved_test=fit_run is not None
    )
    if fit_run is None:
        fitted = output
        allocation.fit_models(training, groups, output)
        diagnostics.stability(output)
    else:
        fitted = fit_run / "artifacts"
        if (output / "split.csv").read_bytes() != (fitted / "split.csv").read_bytes():
            raise ValueError("The saved fits used a different split manifest")

    priors = {name: investigate.fitted_prior(fitted / f"{name}.npz")
              for name in ("source", "mixture")}
    priors["empirical"] = investigate.empirical_prior(training, groups)
    grid, step, q, scores = allocation.tables_from_fits(priors)
    gain = {name: scores[f"predictive_{name}"] for name in priors}
    gain["latent"] = scores["latent"]

    # The exploratory empirical comparison uses the same paired streams at five votes.
    predictors = {name: q[name] for name in ("source", "mixture")}
    policies = {key: value for key, value in scores.items() if key != "predictive_empirical"}
    allocation.run_replays(panels, source, step, predictors, policies, output)
    investigate.compare(panels, source, premises, step, q, gain, output)

    if fit_run is None:
        investigate.panel_check(training, groups, priors, output)
        investigate.calibration(panels, source, grid, step, q["mixture"], gain["mixture"], output)
        investigate.generator_check(priors, source, step, q, gain, output)
        diagnostics.recovery(groups, output / "recovery")


def configuration():
    dependencies = tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]
    versions = {dep.split("==")[0]: importlib.metadata.version(dep.split("==")[0])
                for dep in dependencies}
    files = sorted(Path("src").rglob("*.py"))
    return dict(
        score_unit=SCORE_UNIT, command=shlex.join(sys.orig_argv), cwd=str(Path.cwd()),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        environment=dict(python=sys.version, platform=platform.platform(), packages=versions,
                         **{key: os.getenv(key) for key in ("PYTENSOR_FLAGS", "MPLBACKEND",
                                                            "MPLCONFIGDIR", "VECLIB_MAXIMUM_THREADS")}),
        revision=data.REVISION, data_sha256=data.FILES, split_seed=data.SPLIT_SEED,
        sampling=models.SAMPLING, target_accept=models.ACCEPT,
        replay_seeds=[allocation.SEEDS.start, allocation.SEEDS.stop - 1],
        budgets=allocation.BUDGETS, cap=allocation.CAP,
        bootstrap_seed=29, bootstrap_replicates=1000, panel_seed=733, panel_replicates=1000,
        recovery_seed=diagnostics.RECOVERY_SEED, bootstrap_columns=investigate.CONTRASTS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test"),
                        help="evaluate 631 validation pairs or the 619 reserved test pairs")
    parser.add_argument("run", type=Path, help="New directory under runs/")
    parser.add_argument("--data", type=Path, help="Optional directory containing the original JSONL files")
    parser.add_argument("--fit-run", type=Path, metavar="VALIDATION_RUN",
                        help="Completed validation run whose saved model fits are used for test evaluation")
    args = parser.parse_args()
    if args.split == "test" and args.fit_run is None:
        parser.error("test evaluation requires --fit-run VALIDATION_RUN")
    if args.split == "validation" and args.fit_run is not None:
        parser.error("--fit-run is only used with the test split")
    fit_run = args.fit_run
    config = configuration()
    config["evaluation_split"] = "reserved" if args.split == "test" else "validation"
    if fit_run:
        inputs = ("config.json", "artifacts/split.csv", "artifacts/source.npz", "artifacts/mixture.npz")
        config["fit_run"] = str(fit_run)
        config["fit_sha256"] = {
            name: hashlib.sha256((fit_run / name).read_bytes()).hexdigest() for name in inputs
        }
        config["primary_contrast"] = "predictive_mixture minus uniform with the mixture predictor"
        config["primary_budget"] = 5
    args.run.mkdir(parents=True, exist_ok=False)
    output = args.run / "artifacts"
    output.mkdir()
    mark_scores(output)
    (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    status = "failed"
    print(f"Recording {config['evaluation_split']} evaluation in {args.run}/run.log", flush=True)
    try:
        with (args.run / "run.log").open("x", buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            handler = logging.StreamHandler(log)
            logger = logging.getLogger("pymc")
            logger.addHandler(handler)
            try:
                evaluate(args.data, output, fit_run)
                status = "completed"
            except BaseException:
                traceback.print_exc(file=log)
                raise
            finally:
                logger.removeHandler(handler)
    finally:
        files = sorted(str(p.relative_to(args.run)) for p in output.rglob("*") if p.is_file())
        record = [
            f"# ChaosNLI {config['evaluation_split']} evaluation",
            "Scores, gains and uncertainty estimates are in bits per vote.",
            f"Status **{status}** in {time.monotonic() - started:.1f} s.",
            f"Command `{config['command']}`", f"Git revision `{config['commit']}`",
            f"Data revision `{data.REVISION}`. Premise seed 42. 1,863 training, 631 validation, 619 reserved.",
            "Training seed 47, replay seeds 1000–1099, bootstrap 29, panel checks 733, recovery 841.",
            "[Environment, hashes and settings](config.json) · [Log](run.log)", "",
            *[f"- [{path}]({path})" for path in files],
        ]
        if fit_run:
            record.insert(7, "Test used the saved validation posteriors. The run configuration records their hashes.")
        (args.run / "record.md").write_text("\n\n".join(record[:7]) + "\n" + "\n".join(record[7:]) + "\n")
    print(f"Finished. Results in {output}/intervals.csv")


if __name__ == "__main__":
    main()

