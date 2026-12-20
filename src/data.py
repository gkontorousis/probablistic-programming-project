"""Load the pinned ChaosNLI panels and group exact premises for splitting."""

import hashlib
import json
import re
from collections import Counter
from urllib.request import urlopen

import numpy as np

SPLIT_SEED = 42
REVISION = "eb7cc18dbfa0f161d93a2b22c7856ca0faafcf2b"
URL = f"https://huggingface.co/datasets/earino/chaosnli/resolve/{REVISION}/raw/"
FILES = {
    "chaosNLI_snli.jsonl": "99f9015ddda7d85f66a087452bc30d53974314fe27e7d589e2f41ad44bd509c1",
    "chaosNLI_mnli_m.jsonl": "8eb49b589488e7b1a9ec95fb8a864bd50f0509b4f808eed0aed3f8167617664d",
}


def load_data(directory=None, *, include_ids=False):
    rows = []
    for name, checksum in FILES.items():
        if directory is None:
            with urlopen(URL + name, timeout=60) as response:
                data = response.read()
        else:
            data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        rows.extend(json.loads(line) for line in data.splitlines())

    for row in rows:
        assert row["label_count"] == [row["label_counter"].get(k, 0) for k in "enc"]
        assert sum(row["label_count"]) == 100
        assert max(Counter(row["old_labels"]).values()) == 3
    assert len({row["uid"] for row in rows}) == len(rows)
    examples = [row["example"] for row in rows]
    premises = np.array([ex["premise"] for ex in examples])
    source = np.array([int(ex["source"].startswith("mnli")) for ex in examples])
    counts = np.array([row["label_count"] for row in rows])
    overlaps = []
    for ex in examples:
        premise, hypothesis = [
            set(re.findall(r"\w+", ex[key].lower())) for key in ("premise", "hypothesis")
        ]
        assert premise and hypothesis
        overlaps.append(len(premise & hypothesis) / len(premise | hypothesis))
    print("Pairs by source", np.bincount(source), "unique premises", len(set(premises)))
    print("Repeated premises", sum(n > 1 for n in Counter(premises).values()))
    arrays = counts, source, premises, np.array(overlaps)
    if include_ids:
        return (*arrays, np.array([row["uid"] for row in rows]))
    return arrays


def split_premises(source, premises):
    rng = np.random.default_rng(SPLIT_SEED)
    split = np.full(len(premises), -1)
    for dataset in (0, 1):
        unique = rng.permutation(np.unique(premises[source == dataset]))
        parts = np.split(unique, [int(len(unique) * .6), int(len(unique) * .8)])
        for index, part in enumerate(parts):
            split[(source == dataset) & np.isin(premises, part)] = index
    assert (split >= 0).all()
    print("Training, validation, reserved", np.bincount(split))
    return split == 0, split == 1
