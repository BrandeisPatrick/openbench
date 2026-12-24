"""Public, within-prompt similarities. No outputs, prompts or request identifiers."""

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PLAN = "0a6e633a718b5bde4b580cf2ea66da4a865dd96d"
PLAN_HASH = "e1d22aa3f642e74c201b30d3d32c353b5adb1ea3fe4143d12328bdbc6b821d81"
SCALE = 10**12
SEED = 24122026
TOPICS = 4
BOOT = 20_000
SIZES = ("q2", "q4", "q9")
OPEN = ("base", "mean", "sum", "label80", "label160", "norm80", "norm160")
RECIPES = {"merge": (0, 1, 2), "unit": (0, 3, 4), "adaptive": (0, 5, 6)}
STAGES = ("sft", "dpo", "rlvr")
VERSIONS = ("45", "46", "47", "48", "5", "55")
VIEWS = ("original", "masked")
TASKS = ("solve", "code", "rewrite")
PARENTS = (
    "replication/results/provenance.json",
    "replication/models.py",
    "evidence/routing/results/provenance.json",
    "evidence/routing/features.py",
    "shift/results/opus_inputs.json",
    "confirm/results/inputs.json",
    "alignment/extract.py",
    "identify/results/counts.csv.gz",
    "identify/results/inputs.json",
)


@dataclass(frozen=True)
class Panel:
    name: str
    group: str
    n: int
    models: tuple[str, ...]
    draws: int

    @property
    def width(self):
        return len(self.models) * self.draws

    @property
    def file(self):
        return f"{self.name}_{self.group}.csv.gz"


QWEN = tuple(
    Panel(p, s, n, OPEN, 4)
    for s in SIZES
    for p, n in (("initial", 96), ("flipped", 96), ("repeat", 48))
)
PRIOR = tuple(Panel("repeat", s, 48, STAGES, 4) for s in ("tu", "ol"))
OPUS = (
    Panel("initial", "opus", 96, VERSIONS, 2),
    Panel("matched", "opus", 96, VERSIONS[2:], 2),
    Panel("alternate", "opus", 96, VERSIONS[2:], 2),
)
PANELS = (*QWEN, *PRIOR, *OPUS)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


@cache
def header(size):
    pairs = [f"{i}_{j}" for i, j in zip(*np.triu_indices(size, 1), strict=True)]
    return ("case", "task", "wording", *("k" + p for p in pairs), *("delta" + p for p in pairs))


def manifest(folder):
    if digest(ROOT / "protocol.md") != PLAN_HASH:
        raise ValueError("Plan changed")
    return {
        "plan": PLAN,
        "protocol_sha256": PLAN_HASH,
        "scale": SCALE,
        "parents": {k: digest(ROOT.parent / k) for k in PARENTS},
        "inputs": {p.file: digest(folder / p.file) for p in PANELS},
        "layout": {
            p.file: {"models": list(p.models), "cases": p.n, "draws": p.draws} for p in PANELS
        },
    }


def verify(folder=OUT):
    if manifest(folder) != json.loads((folder / "inputs.json").read_text()):
        raise ValueError("Numerical inputs or source definitions changed")


def read(panel, folder=OUT):
    """Return (case, task, wording, view, sample, sample), in model-major order."""
    n = panel.width
    index = np.triu_indices(n, 1)
    pairs = len(index[0])
    keys = header(n)
    data = np.empty((panel.n, 3, 2, 2, pairs), dtype=np.int64)
    with gzip.open(folder / panel.file, "rt", encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(keys):
            raise ValueError("Wrong matrix columns")
        for (i, t, w), row in zip(np.ndindex(panel.n, 3, 2), rows, strict=True):
            if len(row) != len(keys) or row[:3] != [str(i), TASKS[t], str(w)]:
                raise ValueError("Wrong prompt or order")
            data[i, t, w] = np.asarray(row[3:], dtype=np.int64).reshape(2, -1)
    data[:, :, :, 1] += data[:, :, :, 0]
    if data.min() < 0 or data.max() > SCALE:
        raise ValueError("Similarity outside [0,1]")
    values = data / SCALE
    x = np.broadcast_to(np.eye(n), (*values.shape[:-1], n, n)).copy()
    a, b = index
    x[..., a, b] = values
    x[..., b, a] = values
    return x
