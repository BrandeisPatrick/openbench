"""Sensitivity to whitespace at the window boundary. Keep the frozen results unchanged."""

import argparse
import csv
import json
from itertools import pairwise

import numpy as np

from experiments.evidence.routing import features
from experiments.replication.aggregate import fmt
from experiments.shift import baseline, calibrate, measure, release, windows

from . import analysis, observations, run
from . import design as d

ITEMS = "boundary_items.csv"
TABLE = "boundary_intervals.csv"
COUNTS = ("changed_core", "changed_core_code", "changed_extra")
HEADER = ("case", *COUNTS, *observations.SCORES)
FIELDS = ("scope", "measure", "k", "frozen", "mean", "low", "high")


def differs(text):
    original = features.rendered(text)
    again = features.rendered(original)
    if original.rstrip() != again:
        raise ValueError("Difference beyond trailing whitespace")
    return int(original != again)


def row(i, data):
    """Use the first panel's exact 128-character transformation on private replies."""
    core = np.empty((4, 3, 2, 2), dtype=object)
    code = np.empty((4, 2, 2, 2), dtype=object)
    counts = [0, 0, 0]
    for v, t, s, b in np.ndindex(core.shape):
        for flip in range(2 if t == 1 else 1):
            key = d.key((d.VERSIONS[v], i, t, s, b, flip))
            x = data[key]["text"]
            delta = differs(x)
            if flip == 0:
                core[v, t, s, b] = x
                counts[0] += delta
                counts[1] += delta * (t == 1)
            else:
                counts[2] += delta
            if t == 1:
                code[v, s, d.layout()[i][s] ^ flip, b] = x
    exact = windows.measure(core, 128)
    scores = list(exact[:3])
    for s, pos in np.ndindex(2, 2):
        scores.extend(baseline.mmd(a, b) for a, b in pairwise(code[:, s, pos]))
    features.features.cache_clear()
    mat = np.array(scores[3:]).reshape(2, 2, 3)
    match = (mat[0, d.layout()[i][0]] + mat[1, d.layout()[i][1]]) / 2
    if not np.allclose(match, exact[4:], rtol=0, atol=1e-9):
        raise ValueError("Original distance mismatch")
    return [i, *counts, *fmt(scores)]


def provenance(out):
    return {
        "items": release.F(out / ITEMS),
        "panel": release.F(out / "inputs.json"),
        "code": release.F(d.ROOT / "boundary.py"),
        "original": release.F(d.ROOT.parent / "shift/windows.py"),
    }


def export(out):
    observations.read(out)
    receipts = json.loads((out / "inputs.json").read_text())["acquisition"]
    items = []
    for p, receipt in enumerate(receipts):
        data, meta = run.load(p)
        if meta != receipt:
            raise ValueError("Changed private data")
        items.extend(row(i, data) for i in d.cases(p))
        del data
    calibrate.save_csv(out / ITEMS, HEADER, sorted(items), True)
    calibrate.save_json(
        out / "boundary_inputs.json",
        provenance(out),
        True,
    )


def check(out=d.OUT, write=False):
    data, frozen, _ = observations.read(out)
    calibrate.save_json(
        out / "boundary_inputs.json",
        provenance(out),
        False,
    )
    alternate = frozen.copy()
    total = np.zeros(3, dtype=int)
    with (out / ITEMS).open(newline="") as fp:
        reader = csv.reader(fp)
        if next(reader) != list(HEADER):
            raise ValueError("Wrong boundary headers")
        for i in range(96):
            rec = next(reader)
            n, m, z = map(int, rec[1:4])
            if not (
                len(rec) == len(HEADER)
                and rec[0] == str(i)
                and 0 <= n - m <= 32
                and 0 <= m <= 16
                and 0 <= z <= 16
            ):
                raise ValueError("Incorrect row counts")
            x = np.array(rec[4:], float)
            if not np.isfinite(x).all() or np.any(abs(x) > 101):
                raise ValueError("Incorrect distance")
            if n + z == 0 and not np.array_equal(x, frozen[i, 128]):
                raise ValueError("Distance changed on identical text")
            alternate[i, 128] = x
            total += n, m, z
        if next(reader, None) is not None:
            raise ValueError("Unexpected row")
    before, after = (analysis.assemble(data, x)[0] for x in (frozen, alternate))
    results = []
    weights = measure.weights(96)
    for scope in (*analysis.POSITION, "order_difference"):
        for metric in ("D", "E") if scope == "assigned" else ("D",):
            k = 4 if scope == "assigned" else 1
            x = after[scope][metric]
            triple = measure.bootstrap(x[:, None], weights, k)[0]
            results.append([scope, metric, k, *fmt([before[scope][metric].mean(), *triple])])
    calibrate.save_csv(out / TABLE, FIELDS, results, write)
    return dict(zip(COUNTS, total.tolist(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Use private replies offline")
    args = parser.parse_args()
    if args.export:
        export(d.OUT)
    print(json.dumps(check(write=args.export), sort_keys=True))
