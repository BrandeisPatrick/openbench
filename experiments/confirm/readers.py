"""Exploratory replay of two additional code readers, using existing calls only.

The public analysis has no Markdown dependency. The optional private export parses
text, never imports or executes generated code, and makes no network requests.
"""

import argparse
import csv
import json
from collections import Counter
from functools import cache
from itertools import combinations, product

import numpy as np

from experiments.delivery import assess, parse, steps
from experiments.delivery import design as old
from experiments.delivery import run as transfer
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure, release

from . import design as d
from . import run

OBS = "reader_flags.csv"
META = "reader_inputs.json"
PANELS = {"first": 96, "matched": 96, "transfer": 48}
RULES = ("function", "strict", "commonmark", "last_pair", "def128", "cap")
EDGES = ("47_48", "48_5", "5_55")
HEADER = ("panel", "model", "case", "spec", "draw", "limit", "request", *RULES)
M = 200_000
K = 36


def last_pair(text):
    """Default LiveCodeBench generation selection, independent of the fence language."""
    lines = text.split("\n")
    markers = [i for i, s in enumerate(lines) if "\x60" * 3 in s]
    if len(markers) < 2:
        return ""
    start, end = markers[-2:]
    return "\n".join(lines[start + 1 : end])


@cache
def common_parser():
    import markdown_it

    if markdown_it.__version__ != "4.4.0":
        raise ValueError("Use markdown-it-py 4.4.0 for the private export")
    return markdown_it.MarkdownIt("commonmark")


def commonmark(text):
    for token in common_parser().parse(text):
        if token.type == "fence":
            tag = token.info.split(maxsplit=1)
            if (not tag or tag[0].lower() in parse.PYTHON) and parse.parseable(token.content):
                return True
    return False


def flags(text, stop):
    bits = dict(zip(parse.MEASURES, parse.flags(text, stop), strict=True))
    return [
        bits["function"],
        bits["closed_function"],
        int(commonmark(text)),
        int(parse.parseable(last_pair(text))),
        bits["def128"],
        bits["cap"],
    ]


def private_rows():
    for which, panel in ((assess.A, "first"), (assess.B, "transfer")):
        data, metadata = assess.primary_data() if panel == "first" else transfer.load()
        expected = json.loads((old.OUT / assess.filenames(which)[1]).read_text())["raw"]
        if metadata != expected:
            raise ValueError("Unmatched earlier data")
        for key, name in assess.observations(which):
            if key[0] in d.VERSIONS:
                r = data[name]
                yield [panel, *key, *flags(r["text"], r["stop"])]
        del data
    expected = json.loads((d.OUT / "inputs.json").read_text())["acquisition"]
    for p in range(4):
        data, metadata = run.load(p)
        if metadata != expected[p]:
            raise ValueError("Unmatched replication data")
        for k in d.cells(p):
            v, i, t, s, b, flip = k
            if t == 1 and not flip:
                r = data[d.key(k)]
                yield ["matched", v, i, s, b, 512, "standard", *flags(r["text"], r["stop"])]
        del data


def provenance(out):
    return {
        "records": release.F(out / OBS),
        "code": {
            name: release.F(d.ROOT / name)
            for name in (
                "readers.py",
                "readers.md",
                "../delivery/parse.py",
                "../delivery/steps.py",
                "../shift/measure.py",
            )
        },
        "data": {
            name: release.F(d.ROOT / name)
            for name in (
                "results/inputs.json",
                "results/replies.csv",
                "../delivery/results/discovery_items.csv",
                "../delivery/results/heldout_items.csv",
            )
        },
        "markdown_it": "4.4.0",
        "selector": "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
    }


def export(out=d.OUT):
    records = sorted(private_rows())
    if len(records) != 4608:
        raise ValueError("Wrong number of coding replies")
    calibrate.save_csv(out / OBS, HEADER, records, True)
    calibrate.save_json(out / META, provenance(out), True)


def earlier_flags():
    fields = ("function", "closed_function", "def128", "cap")
    for label, filename in (
        ("first", old.OUT / "discovery_items.csv"),
        ("transfer", old.OUT / "heldout_items.csv"),
        ("matched", d.OUT / "replies.csv"),
    ):
        with filename.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["model"] not in d.VERSIONS:
                    continue
                if label == "matched" and (row["task"] != "1" or row["flip"] != "0"):
                    continue
                key = (
                    label,
                    row["model"],
                    int(row["case"]),
                    int(row["spec"]),
                    int(row["draw"]),
                    int(row.get("limit", 512)),
                    row.get("request", "standard"),
                )
                yield key, tuple(int(row[k]) for k in fields)


def read(out):
    calibrate.save_json(out / META, provenance(out), False)
    data = {}
    ref = dict(earlier_flags())
    if len(ref) != 4608:
        raise ValueError("Missing original flags")
    with (out / OBS).open(newline="") as fp:
        rows = csv.reader(fp)
        if next(rows) != list(HEADER):
            raise ValueError("Unexpected reader header")
        for row in rows:
            panel, v, i, s, b, n, request, *values = row
            key = panel, v, int(i), int(s), int(b), int(n), request
            y = tuple(map(int, values))
            if (
                key not in ref
                or key in data
                or len(y) != 6
                or not set(y) <= {0, 1}
                or (y[0], y[1], y[4], y[5]) != ref[key]
            ):
                raise ValueError("Response mismatch")
            data[key] = y
    if data.keys() != ref.keys():
        raise ValueError("Missing reply")
    return data


def array(data, panel, cap, arm):
    draws = 1 if panel == "transfer" else 2
    # Problem, model, instruction, measure, draw.
    keys = product(range(PANELS[panel]), d.VERSIONS, (0, 1), range(draws))
    return (
        np.array([data[panel, v, i, s, b, cap, arm] for i, v, s, b in keys], float)
        .reshape(PANELS[panel], 4, 2, draws, 6)
        .swapaxes(-1, -2)
    )


def loss_and_distance(x):
    delta = np.diff(x.mean(axis=(2, 4)), axis=1) * 100
    delta[:, :, :4] *= -1
    if x.shape[-1] == 1:
        return delta, None
    return delta, steps.binary_distance(x[:, :3], x[:, 1:]).mean(axis=2)


def adjusted(values, draws=M, chunk=256):
    """Bounded memory, keep the bootstrap unit at the whole problem."""
    if values.shape != (96, K // 2):
        raise ValueError("Expected 18 pairwise contrasts for one panel")
    stream = np.random.default_rng(22122026)
    samples = np.empty((draws, values.shape[1]))
    for start in range(0, draws, chunk):
        n = min(draws - start, chunk)
        idx = stream.integers(24, size=(n, 4, 24)) + np.arange(4)[None, :, None] * 24
        idx += np.arange(n)[:, None, None] * 96
        w = np.bincount(idx.ravel(), minlength=n * 96).reshape(n, 96)
        samples[start : start + n] = w @ values / 96
    return np.quantile(samples, [0.025 / K, 1 - 0.025 / K], axis=0).T


def report(data):
    counts = []
    intervals = []
    tests = []
    for panel, n in PANELS.items():
        weights = measure.weights(n)
        for cap, arm in old.CONDITIONS if panel == "transfer" else [(512, "standard")]:
            x = array(data, panel, cap, arm)
            for i, v in enumerate(d.VERSIONS):
                z = x[:, i]
                den = n * 2 * z.shape[-1]
                counts.append([panel, cap, arm, v, den, *z.sum(axis=(0, 1, 3)).astype(int)])
            loss, dist = loss_and_distance(x)
            labels = {}
            for j, key in enumerate(RULES):
                for s, name in enumerate(EDGES):
                    labels[key, "loss" if j < 4 else "increase", name] = loss[:, s, j]
                    if j in (1, 2, 3):
                        labels[key, "minus_function", name] = loss[:, s, j] - loss[:, s, 0]
                    if dist is not None:
                        labels[key, "distance", name] = dist[:, s, j]
            est = measure.bootstrap(np.column_stack(list(labels.values())), weights)
            for key, value in zip(labels, est, strict=True):
                intervals.append([panel, cap, arm, *key, *fmt(value)])
            if dist is None:
                continue
            differences = {
                (key, EDGES[i], EDGES[j]): dist[:, i, m] - dist[:, j, m]
                for m, key in enumerate(RULES)
                for i, j in combinations(range(3), 2)
            }
            arr = np.column_stack(list(differences.values()))
            pointwise = measure.bootstrap(arr, weights)
            wide = adjusted(arr)
            for key, q, bounds in zip(differences, pointwise, wide, strict=True):
                tests.append([panel, *key, *fmt(q), *fmt(bounds), K, M])
    return counts, intervals, tests


def check(out=d.OUT, write=False):
    counts, intervals, tests = report(read(out))
    if len(tests) != K or Counter(x[0] for x in tests) != {"first": 18, "matched": 18}:
        raise ValueError("Changed interval family")
    calibrate.save_csv(
        out / "reader_counts.csv",
        ("panel", "limit", "request", "model", "n", *RULES),
        counts,
        write,
    )
    calibrate.save_csv(
        out / "reader_steps.csv",
        ("panel", "limit", "request", "rule", "stat", "step", "mean", "low", "high"),
        intervals,
        write,
    )
    calibrate.save_csv(
        out / "reader_order.csv",
        (
            "panel",
            "rule",
            "left",
            "right",
            "mean",
            "low",
            "high",
            "adjusted_low",
            "adjusted_high",
            "k",
            "draws",
        ),
        tests,
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Use existing private replies locally")
    args = p.parse_args()
    if args.export:
        export()
    check(write=args.export)
    print("Verified four readers on 4,608 existing replies and all 36 order comparisons.")
