"""Information is measured in bits. Training log densities stay in natural units."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORE_UNIT = "bits"
LN2 = np.log(2.0)

# Explicit schemas prevent converting probabilities, ranks or panel-check intervals.
SCORE_COLUMNS = {
    "replays.csv": ["loss", "snli_loss", "mnli_loss"],
    "contrasts.csv": ["loss", "snli", "mnli"],
    "intervals.csv": ["difference", "low", "high", "mcse"],
    "risks.csv": ["risk", "snli_risk", "mnli_risk"],
    "generators.csv": ["risk"],
    "calibration.csv": ["predicted", "realized"],
    "chain_stability.csv": ["gain_mae", "mean_gain"],
    "recovery.csv": ["gain_mae", "mean_gain"],
}


def mark_scores(folder: Path):
    """Mark a newly created artifact directory, including standalone script runs."""
    (folder / "score_unit.txt").write_text(SCORE_UNIT + "\n")


def score_scale(folder: Path):
    """Unmarked, pre-conversion ChaosNLI artifacts used natural logarithms."""
    if folder.name == "recovery":
        folder = folder.parent
    marker = folder / "score_unit.txt"
    config = folder.parent / "config.json"
    unit = marker.read_text().strip() if marker.exists() else None
    if folder.name == "artifacts" and config.exists():
        declared = json.loads(config.read_text()).get("score_unit")
        if declared and unit and declared != unit:
            raise ValueError(f"Conflicting score units in {folder}")
        unit = declared or unit
    if unit == SCORE_UNIT:
        return 1.0
    if unit in (None, "nats"):
        return 1.0 / LN2
    raise ValueError(f"Unknown score unit {unit!r} in {folder}")


def read_scores(path: Path):
    """Load a score table in bits without rewriting the original run."""
    columns = SCORE_COLUMNS[path.name]
    frame = pd.read_csv(path)
    frame[columns] = frame[columns] * score_scale(path.parent)
    return frame

