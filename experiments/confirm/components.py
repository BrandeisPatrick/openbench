"""Reconstruct the frozen 128-character statistics from public kernel products.

This audit is supplemental. Only --export reads private text. No model calls.
"""

import argparse
import csv
import json
from itertools import pairwise, product

import numpy as np

from experiments.evidence.routing import features
from experiments.replication.aggregate import fmt
from experiments.shift import baseline, calibrate, measure, release

from . import design as d
from . import observations, run

CODE = "code_kernels.csv"
TASKS = "task_products.csv"
PARTS = "components.json"
COLS = (
    "case",
    "spec",
    "after",
    "within47",
    "within48",
    "within5",
    "within55",
    "cross47_48",
    "cross48_5",
    "cross5_55",
)
MATRIX = ("case", "edge", *(f"delta{i}{j}" for i, j in product(range(3), repeat=2)))


def mean_similarity(x, y):
    return sum(baseline.k(a, b) for a in x for b in y) / 4


def products(data, i):
    def replies(v, t, s, flip=0):
        return [features.rendered(data[d.key((v, i, t, s, b, flip))]["text"]) for b in (0, 1)]

    code = []
    for s, pos in product(range(2), repeat=2):
        pairs = [replies(v, 1, s, pos ^ d.layout()[i][s]) for v in d.VERSIONS]
        same = [baseline.k(*z) for z in pairs]
        cross = [mean_similarity(x, y) for x, y in pairwise(pairs)]
        code.append([i, s, pos, *fmt([*same, *cross])])
    tasks = []
    for step, (a, b) in enumerate(pairwise(d.VERSIONS)):
        gram = []
        for t, u in product(range(3), repeat=2):
            x, y = replies(a, t, 0), replies(b, t, 0)
            z, w = replies(a, u, 1), replies(b, u, 1)
            gram.append(
                mean_similarity(x, z)
                + mean_similarity(y, w)
                - mean_similarity(x, w)
                - mean_similarity(y, z)
            )
        tasks.append([i, step, *fmt(gram)])
    features.features.cache_clear()
    return code, tasks


def provenance(out):
    return {name: release.F(out / name) for name in (CODE, TASKS, "inputs.json")} | {
        "components": release.F(d.ROOT / "components.py"),
        "baseline": release.F(d.ROOT.parent / "shift/baseline.py"),
    }


def export(out=d.OUT):
    observations.read(out)
    receipts = json.loads((out / "inputs.json").read_text())["acquisition"]
    coding = []
    tasks = []
    for p, receipt in enumerate(receipts):
        data, meta = run.load(p)
        if meta != receipt:
            raise ValueError("Wrong batch for kernel products")
        for i in d.cases(p):
            c, t = products(data, i)
            coding.extend(c)
            tasks.extend(t)
        del data
    calibrate.save_csv(out / CODE, COLS, sorted(coding), True)
    calibrate.save_csv(out / TASKS, MATRIX, sorted(tasks), True)
    calibrate.save_json(out / PARTS, provenance(out), True)


def values(filename, fields, shape, bounds):
    with filename.open(newline="") as f:
        rows = csv.reader(f)
        if next(rows) != list(fields):
            raise ValueError("Wrong product columns")
        for idx in np.ndindex(*shape):
            record = next(rows, [])
            if len(record) != len(fields) or record[: len(idx)] != list(map(str, idx)):
                raise ValueError("Missing product")
            x = np.array(record[len(idx) :], float)
            if (
                not np.all(np.isfinite(x))
                or np.min(x) < bounds[0] - 1e-9
                or np.max(x) > bounds[1] + 1e-9
            ):
                raise ValueError("Invalid product")
            yield (*idx, x)
        if next(rows, None) is not None:
            raise ValueError("Extra product")


def centered(gram):
    m = np.asarray(gram).reshape(3, 3)
    return 50 * (np.trace(m) / 3 - m.mean())


def check(out=d.OUT, write=False):
    _, vectors, _ = observations.read(out)
    calibrate.save_json(out / PARTS, provenance(out), False)
    for i, edge, gram in values(out / TASKS, MATRIX, (96, 3), (-2, 2)):
        if abs(centered(gram) - vectors[i, 128][edge]) > 1e-8:
            raise ValueError("Task change differs")
    terms = np.zeros((96, 2))
    for i, s, pos, k in values(out / CODE, COLS, (96, 2, 2), (0, 1)):
        within, cross = k[:4], k[4:]
        gap = 50 * (within[1:] + within[:-1] - 2 * cross)
        off = 3 + 3 * (2 * s + pos)
        if not np.allclose(gap, vectors[i, 128][off : off + 3], atol=1e-8, rtol=0):
            raise ValueError("Coding distance differs")
        if d.layout()[i][s] == pos:
            terms[i, 0] += 25 * (within[0] - within[2])
            terms[i, 1] += 50 * (cross[1] - cross[0])
    estimates = measure.bootstrap(np.column_stack([terms, terms.sum(axis=1)]), measure.weights(96))
    rows = [[name, *fmt(x)] for name, x in zip(("within", "cross", "D"), estimates, strict=True)]
    calibrate.save_csv(out / "decomposition.csv", ("measure", "mean", "low", "high"), rows, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", action="store_true", help="Import products from the complete private panel"
    )
    args = p.parse_args()
    if args.export:
        export()
    check(write=args.export)
    print("Verified 288 task changes and 1,152 coding distances from kernel products.")
