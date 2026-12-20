"""Reproduce the validation study in a fresh run directory. No test scoring."""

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
from . import allocation, allocation_check, data, diagnostics, investigate, models


def manifest(directory, output):
    counts, source, premises, _, ids = data.load_data(directory, include_ids=True)
    train, dev = data.split_premises(source, premises)
    if (train.sum(), dev.sum(), (~(train | dev)).sum()) != (1863, 631, 619):
        raise ValueError("Unexpected split sizes")
    names = np.select([train, dev], ["train", "validation"], default="reserved")
    rows = pd.DataFrame(dict(uid=ids, source=source, split=names,
                             premise_hash=[hashlib.sha256(p.encode()).hexdigest() for p in premises]))
    if rows.groupby("premise_hash").split.nunique().max() != 1 or not rows.uid.is_unique:
        raise ValueError("Split leakage or duplicate IDs")
    rows.to_csv(output / "split.csv", index=False)
    # No held-out counts pass this boundary.
    return counts[train], source[train], counts[dev], source[dev], premises[dev]


def validate(directory, output):
    training, groups, panels, source, premises = manifest(directory, output)
    print("Fitting training models and running eight allocation policies")
    tables = allocation.make_tables(training, groups, output)
    allocation.run_replays(panels, source, *tables, output)
    diagnostics.stability(output)
    print("Checking model-implied risk and training panel discrepancies")
    with np.load(output / "mixture.npz") as fit:
        allocation_check.simulate(output, source, fit["alpha"], fit["mass"])
    priors = {name: investigate.fitted_prior(output / f"{name}.npz")
              for name in ("source", "mixture")}
    priors["empirical"] = investigate.empirical_prior(training, groups)
    grid, step = allocation.states()
    q, gain = investigate.prediction_tables(priors, grid, step)
    investigate.panel_check(training, groups, priors, output)
    investigate.calibration(panels, source, grid, step, q, gain, output)
    investigate.generator_check(priors, source, step, q, gain, output)
    print("Resampling validation premises for paired allocation differences")
    investigate.compare(panels, source, premises, step, q, gain, output, output)
    print("Testing fixed-parameter recovery on synthetic training panels")
    diagnostics.recovery(groups, output / "recovery")


def configuration():
    dependencies = tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]
    versions = {dep.split("==")[0]: importlib.metadata.version(dep.split("==")[0])
                for dep in dependencies}
    files = sorted(Path("src").glob("*.py"))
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
    parser.add_argument("run", type=Path, help="New directory under runs/")
    parser.add_argument("--data", type=Path, help="Optional directory containing the original JSONL files")
    args = parser.parse_args()
    config = configuration()
    args.run.mkdir(parents=True, exist_ok=False)
    output = args.run / "artifacts"
    output.mkdir()
    mark_scores(output)
    (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    status = "failed"
    print(f"Recording validation in {args.run}/run.log", flush=True)
    try:
        with (args.run / "run.log").open("x", buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            handler = logging.StreamHandler(log)
            logger = logging.getLogger("pymc")
            logger.addHandler(handler)
            try:
                validate(args.data, output)
                status = "completed"
            except BaseException:
                traceback.print_exc(file=log)
                raise
            finally:
                logger.removeHandler(handler)
    finally:
        files = sorted(str(p.relative_to(args.run)) for p in output.rglob("*") if p.is_file())
        record = [
            "# ChaosNLI validation", "Scores, gains and uncertainty estimates are in bits per vote.",
            f"Status **{status}** in {time.monotonic() - started:.1f} s.",
            f"Command `{config['command']}`", f"Git revision `{config['commit']}`",
            f"Data revision `{data.REVISION}`. Premise seed 42. 1,863 training, 631 validation, 619 reserved.",
            "Training seed 47, replay seeds 1000–1099, bootstrap 29, panel checks 733, recovery 841.",
            "[Environment, hashes and settings](config.json) · [Log](run.log)", "",
            *[f"- [{path}]({path})" for path in files],
        ]
        (args.run / "record.md").write_text("\n\n".join(record[:7]) + "\n" + "\n".join(record[7:]) + "\n")
    print(f"Finished. Results in {output}/intervals.csv")


if __name__ == "__main__":
    main()

