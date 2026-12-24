"""Layout of held-out four-label scores. Only numerical predictions leave the archive."""

import csv
import gzip
import json
from dataclasses import dataclass

import numpy as np

from experiments.evidence.routing import design as early
from experiments.evidence.routing.aggregate import compressed

from . import data as d

FILE = "predictions.csv.gz"
META = "prediction_inputs.json"
PIN = "aba3431b5847ec7c99d6703a0ca69112d480e2f8"
HEAD = (
    "model",
    "panel",
    "group",
    "case",
    "task",
    "wording",
    "name",
    "draw",
    "s0",
    "s1",
    "s2",
    "s3",
)
CLASSES = ("mean", "sum", "label80", "norm80")
RECENT = d.VERSIONS[2:]
OLDER = {"wu4": "q4", "wu8": "q8", "smol": "sm", "vl9": "q9", "tu": "tu", "ol": "ol"}


@dataclass(frozen=True)
class Test:
    model: str
    panel: str
    group: str
    names: tuple[str, ...]

    @property
    def lead(self):
        return self.model, self.panel, self.group

    @property
    def shape(self):
        return (
            48 if self.panel == "repeat" else 96,
            3,
            2,
            len(self.names),
            2 if self.group == "opus" else 4,
            4,
        )


OWN = tuple(Test(ref, "repeat", size, d.OPEN) for size in d.SIZES for ref in ("same", "other"))
FOREIGN = tuple(
    Test(
        "foreign", "repeat", g, tuple(name.split("_", 1)[1] for name in early.CANDIDATES[OLDER[g]])
    )
    for g in OLDER
)
TRANSFER = tuple(Test("foreign", p, "opus", RECENT) for p in ("matched", "alternate"))
RELEASE = tuple(Test("release", p, "opus", RECENT) for p in ("matched", "initial", "alternate"))
TESTS = (*OWN, *FOREIGN, *TRANSFER, *RELEASE)


def metadata(folder):
    return {
        "prediction_plan": PIN,
        "protocol_sha256": d.digest(d.ROOT / "prediction.md"),
        "archives": d.digest(folder / "inputs.json"),
        "predictions": d.digest(folder / FILE),
        "design": d.digest(early.ROOT / "design.py"),
        "recipe_labels": list(CLASSES),
        "version_labels": list(RECENT),
        "scale": 100_000_000,
        "rows": sum(int(np.prod(t.shape[:-1])) for t in TESTS),
    }


def rows(predictions):
    for t in TESTS:
        vals = predictions[t]
        if vals.shape != t.shape or not np.isfinite(vals).all():
            raise ValueError("Incomplete scores")
        for i, a, w, j, b in np.ndindex(*t.shape[:-1]):
            yield (
                *t.lead,
                i,
                d.TASKS[a],
                w,
                t.names[j],
                b,
                *np.rint(vals[i, a, w, j, b] * 10**8).astype(np.int64),
            )


def write(predictions, folder):
    if (folder / FILE).exists() or (folder / META).exists():
        raise ValueError("Existing predictions")
    compressed(folder / FILE, HEAD, rows(predictions))
    (folder / META).write_text(json.dumps(metadata(folder), indent=2, sort_keys=True) + "\n")


def read(folder=d.OUT):
    if metadata(folder) != json.loads((folder / META).read_text()):
        raise ValueError("Changed prediction inputs")
    data = {}
    with gzip.open(folder / FILE, "rt", newline="") as f:
        rec = csv.reader(f)
        if tuple(next(rec)) != HEAD:
            raise ValueError("Wrong classifier columns")
        for t in TESTS:
            vals = np.empty(t.shape, dtype=np.int64)
            for i, a, w, j, b in np.ndindex(*t.shape[:-1]):
                row = next(rec)
                if tuple(row[:8]) != (*t.lead, str(i), d.TASKS[a], str(w), t.names[j], str(b)):
                    raise ValueError("Misaligned prediction")
                vals[i, a, w, j, b] = row[8:]
            data[t] = vals
        if next(rec, None) is not None:
            raise ValueError("Unexpected predictions")
    return data
