"""Supplementary inputs for matched training time and service controls."""

import argparse
import csv
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np

from experiments.evidence.routing.aggregate import compressed
from experiments.identify import design as spec
from experiments.identify import records
from experiments.weighting import data as source

from . import data as d

TEXT = "cross_size.csv.gz"
GRADES = "sample_order.csv.gz"
PROMPTS = "settings.csv.gz"
META = "followup.json"
TARGETS = (
    "s_route",
    "s_mdnorm",
    "ctl_observe_s43",
    "ctl_dnorm_s43",
    "ctl_observe_s44",
    "ctl_dnorm_s44",
    "ctl_observe_s42",
    "ctl_fix21q_s42",
    "ctl_fixcal_s42",
)
ANCHORS = ("s_route160", "s_mdnorm160")
ROLES = (*TARGETS, *ANCHORS)
CODES = ("u42", "d42", "u43", "d43", "u44", "d44", "rerun", "constant", "frozen")
LAYOUT = (("initial", 96), ("flipped", 96), ("repeat", 48))
CROSS = (
    "panel",
    "case",
    "task",
    "wording",
    "view",
    "target_size",
    "reference_size",
    "unit_unit",
    "unit_adaptive",
    "adaptive_unit",
    "adaptive_adaptive",
)
SETS = ("release", "case", *d.header(8)[3:])
BITS = ("suite", "cap", "item", *(spec.model(q, k) for q, k in product(spec.SIZES, ROLES)))


def metadata(out):
    return {
        "plans": {k: d.digest(d.ROOT / k) for k in ("branches.md", "stress.md")},
        "inputs": {k: d.digest(out / k) for k in (TEXT, PROMPTS, GRADES, "inputs.json")},
        "position_source": source.URL,
        "source_sha256": source.SOURCE_HASH,
        "credit": "Xin Li et al. (2026), Beyond Teacher Assignment, CC BY 4.0. "
        "https://creativecommons.org/licenses/by/4.0/. We reordered and joined "
        "selected per-question correctness strings. No input text or identifiers.",
    }


def export_grades(repo):
    source.read_source(repo)
    for suite, (n, _) in spec.SUITES.items():
        for cap in spec.CAPS:
            folder = repo / "reproduce/data/scores" / suite / f"cap{cap}"
            cols = []
            for name in BITS[3:]:
                data = map(json.loads, (folder / (name + ".jsonl")).read_text().splitlines())
                col = sorted((r["id"], r["input_sha256"], r["correct"]) for r in data)
                cols.append([x[-1] for x in col])
            for i in range(n):
                yield (suite, cap, i, *(v[i] for v in cols))


def export_text(runs):
    from experiments.alignment.extract import masked
    from experiments.evidence.routing import features as f
    from experiments.replication import aggregate

    from .extract import qwen

    blocks = [list(qwen(runs, size)) for size in d.SIZES]
    for pos, (panel, n) in enumerate(LAYOUT):
        for i, t, w in np.ndindex(n, 3, 2):
            for mode, conv in zip(d.VIEWS, (f.features, masked), strict=True):

                def means(text, fun=conv):
                    vals = list(map(fun, text))
                    return [aggregate.combine(v) for v in zip(*vals, strict=True)]

                features = [[means(x) for x in b[pos][i, t, w, 3:7]] for b in blocks]
                for a, b in ((a, b) for a, b in np.ndindex(3, 3) if a != b):
                    cross = [
                        np.mean(aggregate.kernel(features[a][m], features[b][k]))
                        for m, k in product((0, 2), (1, 3))
                    ]
                    yield (
                        panel,
                        i,
                        d.TASKS[t],
                        w,
                        mode,
                        d.SIZES[a],
                        d.SIZES[b],
                        *aggregate.fmt(cross),
                    )
            f.features.cache_clear()


def settings(runs):
    from experiments.confirm import design as c

    from .extract import matched, matrix

    cells = matched(runs)
    for j, key in enumerate(c.VERSIONS):
        for i in range(96):
            variants = []
            for w, after in product(range(2), repeat=2):
                variants.extend(cells[after ^ c.layout()[i][w], i, 1, w, j])
            yield [key, i, *matrix(variants)]


def export(repo, runs, out):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / k).exists() for k in (TEXT, GRADES, PROMPTS, META)):
        raise ValueError("Existing supplementary files")
    d.verify(out)
    compressed(out / GRADES, BITS, export_grades(repo))
    compressed(out / TEXT, CROSS, export_text(runs))
    compressed(out / PROMPTS, SETS, settings(runs))
    (out / META).write_text(json.dumps(metadata(out), indent=2, sort_keys=True) + "\n")


def checked(out=d.OUT):
    if metadata(out) != json.loads((out / META).read_text()):
        raise ValueError("Changed auxiliary data")


def bits(out=d.OUT):
    names, counts = records.read_grades(spec.RESULTS / records.RAW)
    idx = [names.index(s) for s in BITS[3:]]
    with gzip.open(out / GRADES, "rt", newline="") as f:
        it = csv.reader(f)
        if next(it) != list(BITS):
            raise ValueError("Different grade order")
        for suite, (n, m) in spec.SUITES.items():
            x = np.empty((2, n, 3, len(ROLES), m), dtype=np.float64)
            for j, cap in enumerate(spec.CAPS):
                for i in range(n):
                    row = next(it)
                    if row[:3] != [suite, str(cap), str(i)] or len(row) != len(BITS):
                        raise ValueError("Unexpected evaluation item")
                    a = np.array([list(c) for c in row[3:]], dtype=np.int8)
                    if a.shape != (len(idx), m) or a.min() < 0 or a.max() > 1:
                        raise ValueError("Bad grade string")
                    if not np.array_equal(a.sum(1), counts[suite][i, j, 0][idx]):
                        raise ValueError("Grades disagree with earlier public counts")
                    x[j, i] = a.reshape(3, len(ROLES), m)
            yield suite, x
        if next(it, None) is not None:
            raise ValueError("Trailing grades")


def cross(out=d.OUT):
    with gzip.open(out / TEXT, "rt", newline="") as f:
        it = csv.reader(f)
        if next(it) != list(CROSS):
            raise ValueError("Unexpected cross-size header")
        for panel, n in LAYOUT:
            x = np.zeros((n, 3, 2, 2, 3, 3, 2, 2))
            for i, t, w, v, a, b in np.ndindex(n, 3, 2, 2, 3, 3):
                if a == b:
                    continue
                row = next(it)
                if row[:7] != [
                    panel,
                    str(i),
                    d.TASKS[t],
                    str(w),
                    d.VIEWS[v],
                    d.SIZES[a],
                    d.SIZES[b],
                ]:
                    raise ValueError("Cross-size pairing mismatch")
                x[i, t, w, v, a, b] = np.array(row[7:], dtype=float).reshape(2, 2)
            if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                raise ValueError("Invalid similarity")
            yield panel, x
        if next(it, None) is not None:
            raise ValueError("Unexpected text row")


def same_version(out=d.OUT):
    a, b = np.triu_indices(8, 1)
    with gzip.open(out / PROMPTS, "rt", newline="") as f:
        it = csv.reader(f)
        if next(it) != list(SETS):
            raise ValueError("Settings header mismatch")
        for name in d.VERSIONS[2:]:
            z = np.broadcast_to(np.eye(8), (96, 2, 8, 8)).copy()
            for i in range(96):
                row = next(it)
                if row[:2] != [name, str(i)]:
                    raise ValueError("Settings order changed")
                y = np.asarray(row[2:], dtype=np.int64).reshape(2, -1)
                y[1] += y[0]
                z[i, :, a, b] = z[i, :, b, a] = (y / d.SCALE).T
            if z.min() < 0 or z.max() > 1:
                raise ValueError("Invalid settings similarity")
            yield name, z
        if next(it, None) is not None:
            raise ValueError("Trailing settings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["dn_source", "runs", "out"]:
        p.add_argument(key, type=Path)
    opts = p.parse_args()
    export(opts.dn_source, opts.runs, opts.out)
