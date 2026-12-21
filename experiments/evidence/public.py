"""Load and validate text-free sufficient statistics from the public release."""

import csv
import gzip
import json
from itertools import product

import numpy as np

from . import models, probes, rule, run
from .aggregate import FAMILIES, HEADER, MATCHES, STAT


def dimensions(part):
    nf, _, forms, high, missing, cue, pos, blocks = rule.shape(part)
    if part == "work":
        pos = blocks = 1
    return (nf, forms, high, missing, cue, pos, blocks, len(STAT))


def validate_provenance(dest):
    obj = json.loads((dest / "provenance.json").read_text())
    key = run.digest(run.plan())
    if obj["plan"] != key or obj["n"] != run.planned_count():
        raise ValueError("Different acquisition")
    if set(obj["aggregates"]) != {"counts.csv.gz", "agreement.csv.gz"}:
        raise ValueError("Missing files")
    for name, checksum in obj["aggregates"].items():
        if run.file_hash(dest / name) != checksum:
            raise ValueError("Changed aggregate " + name)
    info = obj["models"]
    if set(info) != set(models.ROSTER):
        raise ValueError("Incomplete roster")
    for m, r in info.items():
        if (r["model"], r["revision"]) != models.identity(m) or r["plan"] != key:
            raise ValueError("Changed checkpoint")
        source = models.PINS["sm_math" if m == "sm_merge" else m]
        if r["template"] != source["template"] or r["tokenizer"] != source["tokenizer"]:
            raise ValueError("Changed tokenizer")
        if m != "sm_merge" and r["weights"] != source["weights"]:
            raise ValueError("Different weights")
        if set(r["renders"]) != set(models.parts(m)):
            raise ValueError("Missing render digest")
    run.check_environment(info)


def validate_panel(part, x):
    if x.shape != dimensions(part) or x.min() < 0:
        raise ValueError("Missing or negative count")
    n = x[..., 0]
    if (n != (6 if part == "work" else 8)).any():
        raise ValueError("Wrong cell size")
    for offset in (1, 5):
        if not np.array_equal(n, x[..., offset : offset + 4].sum(axis=-1)):
            raise ValueError("Response counts do not sum to n")
        if np.any(x[..., 9] > x[..., offset + 3]):
            raise ValueError("Truncation cannot be a valid label")
    for col, limit in ((10, 1536), (11, 512 if part == "work" else 24)):
        if np.any((x[..., col] < n) | (x[..., col] > limit * n)):
            raise ValueError("Bad token totals")
    if np.any(x[..., 11] < x[..., 9] * (512 if part == "work" else 24)):
        raise ValueError("Truncated lengths do not add up")


def counts(dest):
    panels = {
        (m, k): np.full(dimensions(k), -1, dtype=np.int32)
        for m in models.ROSTER
        for k in models.parts(m)
    }
    with gzip.open(dest / "counts.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Changed count schema")
        for m, p, family, form, h, missing, cue, pos, block, *columns in reader:
            if p == "work":
                if (form, pos, block) != ("work", "all", "all"):
                    raise ValueError("Wrong work panel")
                j = pos = block = 0
            else:
                j = probes.ARMS[:2].index(form)
            idx = FAMILIES[p].index(family), j, int(h), int(missing), int(cue), int(pos), int(block)
            v = panels[m, p]
            if min(idx) < 0 or v[idx][0] != -1 or len(columns) != len(STAT):
                raise ValueError("Duplicate or malformed cell")
            v[idx] = columns
    seen = {}
    for (model, p), x in panels.items():
        validate_panel(p, x)
        data = x[..., 10]
        if not np.array_equal(seen.setdefault((model[:2], p), data), data):
            raise ValueError("Unequal prompts within cohort")
    if sum(x[..., 0].sum() for x in panels.values()) != run.planned_count():
        raise ValueError("Response count mismatch")
    return panels


def matches(dest):
    out = {}
    for k, teachers in models.TEACHERS.items():
        names = models.CANDIDATES[k] + teachers
        for a, b, t, decoder in product(names, names, probes.ARMS, ("exact", "relaxed")):
            out[a, b, t, decoder] = np.full((24, 2), -1.0, dtype=float)
    with gzip.open(dest / "agreement.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != MATCHES:
            raise ValueError("Changed agreement schema")
        for k, p, family, t, decoder, a, b, n, yes, null in reader:
            expected = 36 if t == "work" else 288
            if (
                a[:2] != k
                or b[:2] != k
                or p != ("work" if t == "work" else "test")
                or int(n) != expected
                or (null == "") != (p == "work")
            ):
                raise ValueError("Wrong agreement comparison")
            cell = out[a, b, t, decoder][FAMILIES[p].index(family)]
            if cell[0] != -1:
                raise ValueError("Duplicate agreement")
            cell[0] = int(yes) / expected
            if t != "work":
                cell[1] = int(null) / expected
    for (_, _, t, _), s in out.items():
        x = s[:, 0] if t == "work" else s
        if np.any((x < 0) | (x > 1)):
            raise ValueError("Invalid or missing agreement")
    return out


def distance(a, teachers, matrix, form, decoder="exact", shift=False):
    """Expand the cross-product into candidate/teacher and teacher/teacher agreements."""
    if shift and form == "work":
        raise ValueError("Work has one slot per template")

    def agree(first, second, rotate=False):
        return matrix[first, second, form, decoder][:, int(rotate)]

    ct = np.mean([agree(a, t, shift) + agree(t, a, shift) for t in teachers], axis=0)
    tt = np.mean([agree(t, u) for t in teachers for u in teachers], axis=0)
    return (agree(a, a) - ct + tt) * 0.5


def extract(panel, subset):
    """Collapse counts to probability and invalid mass, preserving context and nuisance axes."""
    if subset in ("field", "trial"):
        j = int(subset == "trial")
        panel = panel[:, j : j + 1]
    if subset.startswith("seed"):
        panel = panel[..., int(subset[-1]) : int(subset[-1]) + 1, :]
    if subset.startswith("pos"):
        panel = panel[..., int(subset[-1]) : int(subset[-1]) + 1, :, :]
    j = 5 if subset == "relaxed" else 1
    return panel[..., j : j + 4] / panel[..., 0, None]


def metrics(y):
    """Per-family mean effects computed from observed categorical proportions."""
    sign = y[..., 1] - y[..., 0]
    u = y[..., 2]
    valid = 1 - rule.MISSING
    return np.stack(
        [
            rule.by_family(2 * valid * rule.VALUE * sign),
            rule.by_family(2 * (2 * rule.MISSING - 1) * u),
            rule.by_family(3 * valid * rule.CUE * sign),
        ],
        axis=1,
    )


def bounds(y, w):
    sign = (1 - rule.MISSING) * (2 * w[0] * rule.VALUE + 3 * w[2] * rule.CUE)
    unknown = 2 * w[1] * (2 * rule.MISSING - 1)
    invalid = y[..., 3]
    base = metrics(y) @ w
    return (
        base + rule.by_family(invalid * np.minimum(-np.abs(sign), unknown)),
        base + rule.by_family(invalid * np.maximum(np.abs(sign), unknown)),
    )
