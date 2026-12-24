"""Schema and integrity checks for the numerical release. No response text."""

import csv
import gzip
import hashlib
import io
import json
from itertools import product
from pathlib import Path

import numpy as np

from experiments.shift import design as d

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
TYPES = ("distill", "weight", "merge")
EDGES = tuple(a + "_" + b for a, b in zip(d.VERSIONS[:-1], d.VERSIONS[1:], strict=True))
SIZES = ("q2", "q4", "q9")
ROLES = ("base", "label80", "norm80", "mean", "sum")
OPEN = tuple(s + "_" + r for s, r in product(SIZES, ROLES))
MODELS = (*OPEN, *d.VERSIONS)
PAIRS = ((0, 1), (1, 2), (3, 4))
FIELDS = (
    *SIZES,
    *d.TASKS,
    "prefix",
    "literal",
    "shape",
    "first64",
    "same",
    "first",
    "last",
    "masked",
    "energy_open",
    "energy_opus",
    *(f"partner{i}" for i in range(6)),
)
CHECKS = (
    *(a + "_" + b for a, b in product(("between", "split"), TYPES)),
    *("unchanged_" + name for name in EDGES),
    *("disabled_" + name for name in TYPES),
)
TARGETS = (*TYPES, "unchanged")
HOLD_KEYS = ("case", "size", "target", "reference")
HOLD_FIELDS = ("score", "target_energy", "reference_energy", "masked")
RECORDS = ("scores.csv.gz", "checks.csv", "headings.csv", "heldout.csv.gz")
PARENTS = (
    "shift/results/open_inputs.json",
    "shift/results/opus_inputs.json",
    "replication/situations.tsv",
    "shift/design.py",
    "shift/measure.py",
    "evidence/routing/features.py",
)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def groups():
    """16 strata indexed by topic and the two instruction placements, six cases each."""
    cells = {}
    for i, (f, g, *_) in enumerate(d.layout()):
        cells.setdefault((i // 24, f, g), []).append(i)
    groups = [cells[key] for key in sorted(cells)]
    if len(groups) != 16 or any(len(cell) != 6 for cell in groups):
        raise ValueError("Unbalanced topic or position")
    return np.array(groups)


def encode(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def read(out, name, header, keys):
    raw = (out / name).read_bytes()
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if next(rows) != list(header):
        raise ValueError("Unexpected header for " + name)
    records = []
    for key, line in zip(keys, rows, strict=True):
        if len(line) != len(header) or tuple(line[: len(key)]) != tuple(map(str, key)):
            raise ValueError("Unexpected row in " + name)
        records.append(line[len(key) :])
    result = np.array(records, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite score")
    return result


def load(out=OUT):
    manifest = json.loads((out / "inputs.json").read_text())
    if manifest["inputs"] != {k: digest(out / k) for k in RECORDS}:
        raise ValueError("Changed numerical input")
    if manifest["parents"] != {k: digest(ROOT.parent / k) for k in PARENTS}:
        raise ValueError("Changed source input or definition")
    scores = read(
        out, RECORDS[0], ("case", "contrast", "edge", *FIELDS), product(range(96), TYPES, EDGES)
    ).reshape(96, 3, 5, len(FIELDS))
    checks = read(out, RECORDS[1], ("case", *CHECKS), ((i,) for i in range(96)))
    counts = read(out, RECORDS[2], ("case", *MODELS), ((i,) for i in range(96)))
    if (
        (counts < 0).any()
        or (counts[:, :15] > 8).any()
        or (counts[:, 15:] > 4).any()
        or (counts % 1).any()
    ):
        raise ValueError("Invalid heading count")
    cols = {k: scores[..., i] for i, k in enumerate(FIELDS)}
    baseline = scores[..., :3].mean(-1)
    if (scores[..., 14:16] < 0).any():
        raise ValueError("Negative squared norm")
    partners = scores[..., 16:]
    diagonal = np.empty_like(baseline)
    for block in groups():
        diagonal[block] = partners[block, :, :, np.arange(6)]
    for check in [
        scores[..., 3:6].sum(-1),
        scores[..., 6:9].mean(-1),
        scores[..., 11:13].mean(-1),
        diagonal,
    ]:
        if not np.allclose(check, baseline, atol=3e-11, rtol=0):
            raise ValueError("Direction decompositions disagree")
    if np.any(np.abs(baseline) > np.sqrt(cols["energy_open"] * cols["energy_opus"]) + 1e-9):
        raise ValueError("Invalid inner product")
    return cols, partners, checks, counts.astype(int)


def heldout(out, checks):
    """One change at one size compared with each change at the remaining two."""
    table = read(
        out, RECORDS[3], (*HOLD_KEYS, *HOLD_FIELDS), product(range(96), SIZES, TARGETS, TYPES)
    ).reshape(96, 3, 4, 3, 4)
    raw, target, ref, _ = np.moveaxis(table, -1, 0)
    if (target < 0).any() or (ref < 0).any():
        raise ValueError("Negative squared norm")
    if np.any(np.abs(raw) > np.sqrt(target * ref) + 1e-9):
        raise ValueError("Invalid held-out product")
    if np.any(target != target[..., :1]) or np.any(ref != ref[:, :, :1]):
        raise ValueError("Inconsistent held-out norm")
    diagonal = raw.diagonal(axis1=2, axis2=3).mean(1)
    if not np.allclose(diagonal, checks[:, :3], atol=3e-11, rtol=0):
        raise ValueError("Different across-size scores")
    return table
