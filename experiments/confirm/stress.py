"""Additional replies for the block-choice contrast. No inference or code execution."""

import argparse
import csv
import json
from itertools import product

import numpy as np

from experiments.delivery import assess, parse
from experiments.delivery import design as old
from experiments.delivery import run as transfer
from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure, release
from experiments.shift import design as original

from . import design as d
from . import run, selection

FILE = "stress_flags.csv"
INPUTS = "stress_inputs.json"
MODELS = ("48", "5")
CONTROLS = tuple(original.selected("48d"))
ARMS = {
    (512, "standard"): "standard",
    (512, "first"): "first",
    (1536, "standard"): "long",
    (1536, "first"): "long_first",
}
LABELS = ("first_gap", "last_gap", "H")
HEADER = ("condition", "model", "case", "spec", "draw", "eligible", "first", "last", "strict")


def record(key, raw):
    text = raw["text"]
    n, first, last, _, _ = selection.eligible(text)
    strict = parse.flags(text, raw["stop"])[1]
    return [*key, n, first, last, strict]


def private():
    expected = json.loads((d.OUT / "inputs.json").read_text())["acquisition"]
    for p in range(4):
        data, info = run.load(p)
        if info != expected[p]:
            raise ValueError("Unexpected stage")
        for k in d.cells(p):
            v, i, t, s, b, flip = k
            if v in MODELS and t == 1 and flip:
                yield record(("opposite", v, i, s, b), data[d.key(k)])
        del data
    data, _ = assess.primary_data()
    for v, i, s, b in product(MODELS, CONTROLS, range(2), range(2)):
        yield record(("disabled", v, i, s, b), data[original.key(v + "d", i, 1, s, b)])
    del data
    data, info = transfer.load()
    if info != json.loads((old.OUT / assess.filenames(assess.B)[1]).read_text())["raw"]:
        raise ValueError("Unexpected transfer panel")
    for cell in old.cells():
        v, i, s, n, p = cell
        name = ARMS[n, p]
        if v in MODELS and name != "standard":
            yield record((name, v, i, s, 0), data[old.key(cell)])


def source(out):
    return {name: release.F(out / name) for name in (FILE, selection.META, "inputs.json")} | {
        name: release.F(d.ROOT / name)
        for name in (
            "stress.py",
            "stress.md",
            "selection.py",
            "../delivery/parse.py",
            "../shift/design.py",
            "../delivery/results/discovery_items.csv",
            "../delivery/results/heldout_items.csv",
            "results/replies.csv",
        )
    }


def export(out=d.OUT):
    rows = sorted(private())
    if len(rows) != 1536:
        raise ValueError("Expected 1536 previously unscored first/last replies")
    calibrate.save_csv(out / FILE, HEADER, rows, True)
    calibrate.save_json(out / INPUTS, source(out), True)


def expected_strict():
    result = {}
    with (d.OUT / "replies.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            if r["model"] in MODELS and r["task"] == "1" and r["flip"] == "1":
                result["opposite", r["model"], int(r["case"]), int(r["spec"]), int(r["draw"])] = (
                    int(r["closed_function"])
                )
    for panel in (assess.A, assess.B):
        cells = assess.load(panel, old.OUT)
        for (v, i, s, b, n, arm), r in cells.items():
            if panel == assess.A and v in ("48d", "5d"):
                result["disabled", v[:-1], i, s, b] = r["closed_function"]
            elif panel == assess.B and v in MODELS and ARMS[n, arm] != "standard":
                result[ARMS[n, arm], v, i, s, b] = r["closed_function"]
    return result


def read(out):
    calibrate.save_json(out / INPUTS, source(out), False)
    expected = expected_strict()
    if len(expected) != 1536:
        raise ValueError("Incorrect allocation")
    data = {}
    with (out / FILE).open(newline="") as fp:
        rows = csv.reader(fp)
        if next(rows) != list(HEADER):
            raise ValueError("Wrong header")
        for condition, v, i, s, b, n, a, z, t in rows:
            key = condition, v, int(i), int(s), int(b)
            count, x, y, strict = map(int, (n, a, z, t))
            if (
                key not in expected
                or key in data
                or strict != expected[key]
                or not 0 <= min(x, y) <= max(x, y) <= strict <= min(1, count)
                or (count == 1 and (x != y or x != strict))
            ):
                raise ValueError("Block or metadata mismatch")
            data[key] = (x, y, count)
    if data.keys() != expected.keys():
        raise ValueError("Incomplete data")
    previous = selection.read(out)
    for (panel, v, i, s, b), r in previous.items():
        if v not in MODELS or (panel == "first" and i not in CONTROLS):
            continue
        name = {"matched": "assigned", "first": "adaptive", "transfer": "standard"}[panel]
        data[name, v, i, s, b] = r[4:7]
    return data


def vectors(data, arm):
    if arm in ("assigned", "opposite"):
        ids, draws = range(96), 2
    elif arm in ("adaptive", "disabled"):
        ids, draws = CONTROLS, 2
    else:
        ids, draws = range(48), 1
    keys = product(MODELS, ids, range(2), range(draws))
    x = np.array([data[arm, *k] for k in keys]).reshape(2, len(ids), 2 * draws, 3)
    rates = x[:, :, :, :2].mean(axis=2) * 100
    gap = rates[0] - rates[1]
    return np.column_stack((gap, gap[:, 0] - gap[:, 1])), x


def report(data):
    series = {}
    counts = []
    for arm in ("assigned", "opposite", "adaptive", "disabled", *ARMS.values()):
        series[arm], flags = vectors(data, arm)
        for v, x in zip(MODELS, flags, strict=True):
            a, b, n = x.reshape(-1, 3).T
            counts.append(
                [arm, v, len(a), a.sum(), b.sum(), (n > 1).sum(), (a > b).sum(), (b > a).sum()]
            )
    for left, right in (
        ("opposite", "assigned"),
        ("disabled", "adaptive"),
        ("first", "standard"),
        ("long", "standard"),
        ("long_first", "standard"),
        ("long_first", "long"),
    ):
        series[left + "_minus_" + right] = series[left] - series[right]
    series["code_first_change_long_minus_short"] = (
        series["long_first_minus_long"] - series["first_minus_standard"]
    )
    weights = {n: measure.weights(n) for n in (24, 48, 96)}
    rows = []
    for key, x in series.items():
        k = 3 if key == "opposite" else 1
        intervals = measure.bootstrap(x, weights[len(x)], k)
        for name, t in zip(LABELS, intervals, strict=True):
            rows.append([key, name, len(x), *fmt(t), k])
    return counts, rows


def decisions(rows):
    intervals = {
        key: (float(lo), float(hi)) for arm, key, _, _, lo, hi, _ in rows if arm == "opposite"
    }
    a, b, h = (intervals[k] for k in LABELS)
    return {
        "first_positive": a[0] > 0,
        "last_negative": b[1] < 0,
        "H_positive": h[0] > 0,
        "all_three": a[0] > 0 and b[1] < 0 and h[0] > 0,
    }


def check(out=d.OUT, write=False):
    counts, rows = report(read(out))
    calibrate.save_csv(
        out / "stress_counts.csv",
        ("condition", "model", "n", "first", "last", "multiple", "first_only", "last_only"),
        counts,
        write,
    )
    calibrate.save_csv(
        out / "stress_intervals.csv",
        ("condition", "measure", "n", "mean", "low", "high", "k"),
        rows,
        write,
    )
    result = decisions(rows)
    calibrate.save_json(out / "stress_decision.json", result, write)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", action="store_true", help="Analyze existing private responses offline"
    )
    args = p.parse_args()
    if args.export:
        export()
    print(json.dumps(check(write=args.export), sort_keys=True))
