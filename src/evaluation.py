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
from . import data, diagnostics, models, prediction, scoring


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
        for name in ("source", "mixture"):
            models.fit(name, training, groups, save_to=output)
    else:
        fitted = fit_run / "artifacts"
        if (output / "split.csv").read_bytes() != (fitted / "split.csv").read_bytes():
            raise ValueError("The saved fits used a different split manifest")

    priors = {name: prediction.fitted_prior(fitted / f"{name}.npz")
              for name in ("source", "mixture")}
    priors["empirical"] = prediction.empirical_prior(training, groups)
    scoring.compare(panels, source, premises, prediction.prediction_tables(priors), output)
    if fit_run is None:
        diagnostics.panel_check(training, groups, priors, output)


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
        primary_contrast=scoring.CONTRASTS[0], exploratory_contrast=scoring.CONTRASTS[1],
        revealed=prediction.REVEALED, withheld=scoring.WITHHELD,
        replay_seeds=[scoring.SEEDS.start, scoring.SEEDS.stop - 1],
        bootstrap_seed=scoring.BOOTSTRAP_SEED, bootstrap_replicates=scoring.BOOTSTRAP_REPLICATES,
        panel_seed=diagnostics.PANEL_SEED, panel_replicates=diagnostics.PANEL_REPLICATES,
        bootstrap_columns=scoring.CONTRASTS,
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
        training_config = json.loads((fit_run / "config.json").read_text())
        if (training_config.get("evaluation_split") != "validation"
                or not (fit_run / "record.md").is_file()
                or "Status **completed**" not in (fit_run / "record.md").read_text()):
            parser.error("--fit-run must point to a completed validation run")
        for key in ("revision", "data_sha256", "split_seed", "sampling", "target_accept"):
            if training_config[key] != config[key]:
                parser.error(f"Validation run has a different {key}")
        inputs = ("config.json", "artifacts/split.csv", "artifacts/source.npz", "artifacts/mixture.npz")
        config["fit_run"] = str(fit_run)
        config["fit_sha256"] = {
            name: hashlib.sha256((fit_run / name).read_bytes()).hexdigest() for name in inputs
        }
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
            "Five revealed votes per pair. Scores are in bits per withheld judgment.",
            f"Status **{status}** in {time.monotonic() - started:.1f} s.",
            f"Command `{config['command']}`", f"Git revision `{config['commit']}`",
            f"Data revision `{data.REVISION}`. Premise seed 42. 1,863 training, 631 validation, 619 reserved.",
            "Training seed 47, partition seeds 1000–1099, bootstrap 29.",
            "We compare the two-component mixture with a single Dirichlet. The empirical prior is exploratory.",
            "[Environment, hashes and settings](config.json) · [Log](run.log)", "",
            *[f"- [{path}]({path})" for path in files],
        ]
        if fit_run:
            record.insert(7, "Test used saved training posteriors. See config.json for the validation run and hashes.")
        else:
            record.insert(7, "Training panel simulations used seed 733.")
        (args.run / "record.md").write_text("\n\n".join(record[:9]) + "\n" + "\n".join(record[9:]) + "\n")
    print(f"Finished. Results in {output}/intervals.csv")


if __name__ == "__main__":
    main()

