"""Matched two-fold diagnostics. Predictions for each fitted source group are retained."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.evidence.routing.aggregate import compressed
from experiments.shift import design as initial

from . import data as d
from . import predictors as p

FILE = "crossfit.csv.gz"
META = "crossfit_inputs.json"
PROTOCOL = "cf4c4a7a6996524be775b5452a1a8e756349472e"
SETTINGS = ("assigned", "remaining", "opposite")
DESIGNS = {
    "release": (("opus",), p.RECENT),
    "recipe": (d.SIZES, (*p.CLASSES, "base")),
    "size": (p.CLASSES, d.SIZES),
}
HEADER = (
    "target",
    "setting",
    "group",
    "fold",
    "case",
    "task",
    "wording",
    "label",
    "draw",
    "fit",
    "s0",
    "s1",
    "s2",
    "s3",
)


def folds():
    result = np.full(96, -1)
    for t in range(4):
        for a, b in np.ndindex(2, 2):
            idx = [
                i
                for i, line in enumerate(initial.layout())
                if i // 24 == t and line[:2] == (a, 2 + b)
            ]
            if len(idx) != 6:
                raise ValueError("Position allocation")
            result[idx] = [0] * 3 + [1] * 3
    if (result < 0).any():
        raise ValueError("Unassigned fold")
    return result


def layout():
    for target, (groups, labels) in DESIGNS.items():
        k = 3 if target == "size" else 4
        for setting in SETTINGS if target == "recipe" else SETTINGS[:1]:
            for group in groups:
                yield (target, setting, group), (96, 3, 2, len(labels), 2, len(groups), k)


def run(root):
    from . import extract, fit

    ids = [d.OPEN.index(name) for name in (*p.CLASSES, "base")]
    qwen = {}
    for s in d.SIZES:
        a, b, _ = extract.qwen(root, s)
        qwen["assigned", s] = a[:, :, :, ids, :2]
        qwen["remaining", s] = a[:, :, :, ids, 2:]
        qwen["opposite", s] = b[:, :, :, ids, :2]
    opus = extract.initial(root)[:, :, :, 2:]
    by_size = {
        r: np.stack([qwen["assigned", s][:, :, :, j] for s in d.SIZES], axis=-2)
        for j, r in enumerate(p.CLASSES)
    }
    out = {key: np.full(shape, np.nan) for key, shape in layout()}
    for part, t, w in np.ndindex(2, 3, 2):
        a, b = (folds() != part, t, w), (folds() == part, t, w)
        scores = fit.predict([fit.fit(opus[a])], opus[b])
        out["release", "assigned", "opus"][b] = scores
        rules = [fit.fit(qwen["assigned", s][a][:, :4]) for s in d.SIZES]
        for key, values in qwen.items():
            out["recipe", *key][b] = fit.predict(rules, values[b])
        sizes = [fit.fit(y[a]) for y in by_size.values()]
        for role, x in by_size.items():
            out["size", "assigned", role][b] = fit.predict(sizes, x[b])
    return out


def keys(key, shape):
    groups, labels = DESIGNS[key[0]]
    which = folds()
    for i, t, w, label, r, j in np.ndindex(*shape[:-1]):
        yield i, t, w, label, r, j, (*key, which[i], i, d.TASKS[t], w, labels[label], r, groups[j])


def rows(results):
    for key, shape in layout():
        x = results[key]
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Partial cross-fitted scores")
        vals = np.rint(10**8 * x).astype(np.int64)
        for i, t, w, label, r, j, head in keys(key, shape):
            yield (*head, *vals[i, t, w, label, r, j], *([""] if shape[-1] == 3 else []))


def metadata(out):
    return {
        "protocol": PROTOCOL,
        "protocol_sha256": d.digest(d.ROOT / "crossfit.md"),
        "archives": d.digest(out / "inputs.json"),
        "predictions": d.digest(out / FILE),
        "fold": folds().tolist(),
        "scale": 100_000_000,
        "rows": sum(int(np.prod(shape[:-1])) for _, shape in layout()),
    }


def read(out=d.OUT):
    if metadata(out) != json.loads((out / META).read_text()):
        raise ValueError("Different cross-fit scores")
    with gzip.open(out / FILE, "rt", newline="") as f:
        rec = csv.reader(f)
        if tuple(next(rec)) != HEADER:
            raise ValueError("Wrong cross-fit columns")
        for key, shape in layout():
            z = np.empty(shape, dtype=np.int64)
            for i, t, w, label, r, j, head in keys(key, shape):
                row = next(rec)
                if (
                    len(row) != len(HEADER)
                    or tuple(row[:10]) != tuple(map(str, head))
                    or (shape[-1] == 3 and row[-1])
                ):
                    raise ValueError("Changed cross-fit order")
                z[i, t, w, label, r, j] = row[10 : 10 + shape[-1]]
            yield key, z
        if next(rec, None) is not None:
            raise ValueError("Extra score rows")


def export(root, out):
    d.verify(out)
    if (out / FILE).exists() or (out / META).exists():
        raise ValueError("Existing scores")
    compressed(out / FILE, HEADER, rows(run(root)))
    (out / META).write_text(json.dumps(metadata(out), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.folder)
