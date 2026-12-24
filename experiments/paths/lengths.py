"""Optional extraction of template-level visible-length sums for three stages."""

import argparse
import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.alignment.data import encode
from experiments.evidence import run

from . import data as d
from . import stage_transfer as tr
from . import stages
from .statistics import numbers

FILE = "format_lengths.csv"
HEADER = ("group", "format", "template", "draws", "sft", "dpo", "rl")
PIN = "3f48e1dda69a34681034b32621580e80c2fcf843"
META = "format_inputs.json"


def metadata(out):
    return {
        "plan": PIN,
        "protocol_sha256": d.digest(d.ROOT / "cohort.md"),
        "files": {f: d.digest(out / f) for f in (FILE, tr.LENGTHS, stages.META)},
    }


def extract(root):
    for group in stages.GROUPS:
        for part, values, _ in stages.raw(root / run.NAME, group):
            for i in range(24):
                count = values.shape[1] * 2
                view = values[i].reshape(-1, 3, 2)
                yield (
                    group,
                    part,
                    i,
                    count,
                    *(sum(len(t) for t in view[:, j].flat) for j in range(3)),
                )


def export(root, folder):
    blob = encode(HEADER, extract(root))
    with (folder / FILE).open("xb") as f:
        f.write(blob)
    with (folder / META).open("x") as f:
        f.write(json.dumps(metadata(folder), sort_keys=True, indent=2) + "\n")


def rows(out):
    import gzip

    if metadata(out) != json.loads((out / META).read_text()):
        raise ValueError("Character inputs changed")
    with gzip.open(out / tr.LENGTHS, "rt", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != list(tr.LEN):
            raise ValueError("Wrong character fields")
        x = np.array([int(v[-1]) for v in rows]).reshape(2, 48, 3)
    data = {
        (group, "repeat"): values.sum(0) / (48 * 24)
        for group, values in zip(stages.GROUPS, x, strict=True)
    }
    with (out / FILE).open() as stream:
        items = csv.reader(stream)
        if next(items) != list(HEADER):
            raise ValueError("Wrong character fields")
        for group in stages.GROUPS:
            for part in stages.PARTS:
                total = np.zeros(3, dtype=np.int64)
                size = 72 if part == "work" else 1152
                for i in range(24):
                    row = next(items)
                    if row[:4] != [group, part, str(i), str(size)]:
                        raise ValueError("Changed template order")
                    total += np.asarray(row[4:], dtype=np.int64)
                data[group, part] = total / (24 * size)
        if next(items, None) is not None:
            raise ValueError("Extra templates")
    for dst, src in permutations(stages.GROUPS):
        train = data[src, "repeat"]
        for name in ("repeat", *stages.PARTS):
            actual = data[dst, name]
            if len(set(train)) < 3 or len(set(actual)) < 3:
                raise ValueError("Equal means")
            assigned = train.argsort()[actual.argsort().argsort()]
            yield (
                dst,
                name,
                *numbers(actual),
                "|".join(map(str, assigned)),
                int((assigned == np.arange(3)).sum()),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
