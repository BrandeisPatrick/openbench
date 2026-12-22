"""Post hoc negative control preserving task, wording and topic across situations."""

import argparse
import csv
import gzip
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import rule, run
from . import aggregate as ag
from . import analyze, design, features
from . import routing_stats as stats
from . import run as acquisition

FILE = "shifted.csv.gz"
META = "swap_inputs.json"
RESULT = "swaps.csv"
HEADER = ["model", "case", "offset", *(a + "_" + v for a in design.DOMAINS for v in features.VIEWS)]


def combine(vectors, weights):
    out = defaultdict(float)
    for vector, alpha in zip(vectors, weights, strict=True):
        for key, value in vector.items():
            out[key] += value * alpha
    return dict(out)


def means(text):
    if text.shape != (48, 3, 2, 4):
        raise ValueError("Unexpected opening schedule")
    vectors = np.empty((48, 3, 2, 3), dtype=object)
    for i, t, u in np.ndindex(48, 3, 2):
        four = [features.features(s) for s in text[i, t, u]]
        for j in range(3):
            vectors[i, t, u, j] = combine([row[j] for row in four], [0.25] * 4)
    return vectors


def specialists(pool):
    if len(pool) != 3:
        raise ValueError("Need three specialists")
    result = np.empty((48, 3, 2, 3), dtype=object)
    for index in np.ndindex(result.shape):
        result[index] = combine([values[index] for values in pool], ag.CONTRAST[index[1]])
    return result


def destination(i, offset):
    if not 0 <= i < 48 or not 0 <= offset < 12:
        raise ValueError("Out of range")
    return 12 * (i // 12) + (i + offset) % 12


def shifted(candidate, reference):
    """Compute inner products of the draw means, pairing corresponding instructions."""
    result = np.zeros((48, 12, 3, 3))
    for i, k in np.ndindex(48, 12):
        j = destination(i, k)
        for t, u, v in np.ndindex(3, 2, 3):
            result[i, k, t, v] += features.dot(candidate[i, t, u, v], reference[j, t, u, v]) / 2
    return result


def inputs(root):
    return {s: run.file_hash(root / s) for s in (FILE, "provenance.json")}


def export(raw, root):
    analyze.verify(root)
    listing = json.loads((root / "provenance.json").read_text())["models"]

    def opening(name):
        if acquisition.check(raw, name) != listing[name]:
            raise ValueError("Raw openings changed")
        return means(ag.raw(raw, name)[0]["test"])

    def rows():
        for group in design.GROUPS:
            reference = specialists([opening(m) for m in design.SOURCES[group]])
            for m in design.CANDIDATES[group]:
                values = shifted(opening(m), reference)
                for i, k in np.ndindex(48, 12):
                    yield [m, i, k, *map(ag.fmt, values[i, k].ravel())]
            features.features.cache_clear()

    ag.compressed(root / FILE, HEADER, rows())
    run.write_json(root / META, inputs(root))


def load(root):
    kernels, _, _ = analyze.unpack(root)
    if inputs(root) != json.loads((root / META).read_text()):
        raise ValueError("Unverified swap data")
    scores = {name: np.full((48, 12, 3, 3), np.nan) for name in ag.WITH_TEACHERS}
    with gzip.open(root / FILE, "rt", newline="") as stream:
        r = csv.reader(stream)
        if next(r) != HEADER:
            raise ValueError("Bad shifted columns")
        for m, idx, offset, *values in r:
            i, k = int(idx), int(offset)
            destination(i, k)
            slot = scores[m][i, k]
            if len(values) != 9 or not np.isnan(slot).all():
                raise ValueError("Duplicate shift")
            slot[:] = np.array(values, dtype=float).reshape(3, 3)
            if not np.all(abs(slot) <= 1):
                raise ValueError("Invalid signed similarity")
    for m, x in scores.items():
        matched = stats.contrasts(kernels["A", m])[:, 0]
        if not np.isfinite(x).all() or not np.allclose(x[:, 0], matched, rtol=0, atol=3e-12):
            raise ValueError("Missing shifts or unmatched original")
    return scores


def pairs(x):
    if x.shape != (48,):
        raise ValueError("Need 12 situations per topic")
    return x.reshape(4, 2, 6).mean(1).ravel()


def describe(delta):
    if delta.shape != (48, 12, 3, 3) or not np.isfinite(delta).all():
        raise ValueError("Incomplete contrast")
    aligned = delta[:, 0]
    moved = delta[:, 6]
    diff = aligned - moved
    results = {}
    for key, vals in [("matched", aligned), ("swapped", moved), ("added", diff)]:
        blocks = pairs(vals.mean((1, 2)))
        lo, _, hi = rule.paired(blocks)
        results.update({key: blocks.mean(), key + "_low": lo, key + "_high": hi})
    offsets = delta[:, 1:].mean(axis=(0, 2, 3))
    for j, offset in enumerate(offsets, 1):
        results[f"offset_{j}"] = offset
    results.update(
        smallest=offsets.min(),
        largest=offsets.max(),
        other_mean=offsets.mean(),
        added_all=results["matched"] - offsets.mean(),
    )
    for axis, names in ((2, design.DOMAINS), (1, features.VIEWS)):
        results.update(zip(names, diff.mean((0, axis)), strict=True))
    return results


def results(scores):
    return [
        stats.to_points(dict(left=a, right=b, role=r, **describe(scores[a] - scores[b])))
        for a, b, r in stats.SPECS["A"]
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--export", action="store_true")
    p.add_argument("--root", type=Path, default=ag.OUT)
    p.add_argument("--raw", type=Path, default=run.RUNS / design.NAME)
    opts = p.parse_args()
    if opts.export:
        export(opts.raw, opts.root)
        return
    records = results(load(opts.root))
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / RESULT
        ag.plain(file, list(records[0]), [r.values() for r in records])
        target = opts.root / RESULT
        if opts.write:
            target.write_bytes(file.read_bytes())
        elif file.read_bytes() != target.read_bytes():
            raise ValueError("Changed swap result")
    print("Verified", len(records), "same-task openings comparisons with swapped situations.")


if __name__ == "__main__":
    main()
