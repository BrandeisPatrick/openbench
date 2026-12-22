"""Static delivery checks on existing code replies and an optional fresh paired experiment."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.replication import aggregate as ag
from experiments.replication import design as bank
from experiments.shift import batch, calibrate, measure, release
from experiments.shift import design as main

from . import design as d
from . import parse

A = "discovery"
B = "heldout"
M = parse.MEASURES
OTHER = ("input", "output", "chars")
FIELDS = (*M, *OTHER)
HEADER = ("model", "case", "spec", "draw", "limit", "request", *FIELDS)
REPORT = (
    "panel",
    "model",
    "limit",
    "request",
    "spec",
    "measure",
    "n",
    "total",
    "mean",
    "low",
    "high",
)
TEST = (
    "panel",
    "measure",
    "contrast",
    "spec",
    "mean",
    "low",
    "high",
    "k",
    "omit1",
    "omit2",
    "omit3",
    "omit4",
)
GAPS = ("initial", "first_reduction", "limit_reduction")
F = bank.core.file_hash


def filenames(panel):
    return tuple(
        panel + "_" + p
        for p in ("items.csv", "inputs.json", "levels.csv", "gaps.csv", "status.json")
    )


def observations(panel):
    if panel == B:
        for v, i, s, n, p in d.cells():
            yield (v, i, s, 0, n, p), d.key((v, i, s, n, p))
    elif panel == A:
        for v in main.MODELS:
            for row in main.indices(v):
                _, i, t, s, b = row
                if t == 1:
                    yield (v, i, s, b, main.CAP, "standard"), main.key(*row)
    else:
        raise ValueError("Unknown protocol")


def evidence(panel):
    paths = ["protocol.md", "design.py", "assess.py", "parse.py"]
    if panel == A:
        paths.extend(["../shift/results/opus_inputs.json", "../shift/results/opus_features.csv.gz"])
    else:
        paths.extend(
            ["../evidence/routing/design.py", "../evidence/routing/scenarios.tsv", "run.py"]
        )
    return {k: F(d.ROOT / k) for k in paths}


def primary_data():
    reference = json.loads((main.OUT / release.NAMES[2]).read_text())["acquisition"]
    values = {}
    for p in batch.PHASES:
        if F(batch.path(main.RAW, p, "answers")) != reference[p]["sha256"]:
            raise ValueError("Wrong source")
        values.update(batch.read(main.RAW, p))
    return values, {p: q["sha256"] for p, q in reference.items()}


def export(panel, out=d.OUT):
    if panel == A:
        values, raw = primary_data()
    else:
        from . import run

        values, raw = run.load()
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for ix, key in observations(panel):
        row = values[key]
        if row["state"] != "succeeded" or row["model"] != main.IDS[ix[0].removesuffix("d")]:
            raise ValueError("Absent or mismatched model")
        flags = parse.flags(row["text"], row["stop"])
        rows.append([*ix, *flags, row["input"], row["output"], len(row["text"].strip())])
    files = filenames(panel)
    calibrate.save_csv(out / files[0], HEADER, rows, True)
    meta = {"files": evidence(panel), "raw": raw, "n": len(rows), "items": F(out / files[0])}
    calibrate.save_json(out / files[1], meta, True)


def load(panel, out):
    files = filenames(panel)
    meta = json.loads((out / files[1]).read_text())
    if meta["files"] != evidence(panel) or meta["items"] != F(out / files[0]):
        raise ValueError("Inputs changed")
    if panel == A:
        manifest = json.loads((main.OUT / release.NAMES[2]).read_text())["acquisition"]
        if meta["raw"] != {p: q["sha256"] for p, q in manifest.items()}:
            raise ValueError("Unlinked study")
        primary = release.load_markers(main.OUT / release.NAMES[0], manifest)
    else:
        if meta["raw"]["plan"] != d.plan() or len(bytes.fromhex(meta["raw"]["sha256"])) != 32:
            raise ValueError("Mismatched intervention plan")
    values = {}
    with (out / files[0]).open(newline="") as f:
        r = csv.reader(f)
        if next(r) != list(HEADER):
            raise ValueError("Bad header")
        for cell, _ in observations(panel):
            row = next(r, [])
            if row[:6] != list(map(str, cell)) or len(row) != len(HEADER):
                raise ValueError("Incomplete or reordered indicator rows")
            q = dict(zip(FIELDS, map(int, row[6:]), strict=True))
            if any(q[k] not in (0, 1) for k in M) or any(q[k] < 0 for k in OTHER):
                raise ValueError("Invalid indicator or token count")
            if not (
                q["closed_function"] <= min(q["function"], q["fence_pair"])
                and q["def128"] <= q["def256"] <= q["def512"] <= q["contains_def"]
                and q["terminated"] + q["cap"] + q["refused"] == 1
            ):
                raise ValueError("Inconsistent indicators")
            v, i, s, b, n, _ = cell
            if panel == A:
                earlier = primary[v, i, 1, s, b]
                if (
                    q["input"] != earlier["input"]
                    or q["output"] != earlier["output"]
                    or q["cap"] != (earlier["stop"] == "max_tokens")
                    or q["refused"] != (earlier["stop"] == "refusal")
                ):
                    raise ValueError("Changed original record")
            if q["input"] == 0 or q["output"] > n:
                raise ValueError("Invalid usage record")
            values[cell] = q
        if next(r, None) is not None or len(values) != meta["n"]:
            raise ValueError("Extra row")
    return values


def analysis(panel, values):
    raw = defaultdict(list)
    totals = Counter()
    spend = 0
    for (v, i, s, _draw, n, p), q in values.items():
        spend += main.half_micros(v, q["input"], q["output"])
        for spec in ("both", str(s + 1)):
            raw[v, n, p, spec, i].append([q[k] for k in FIELDS])
        totals[v, n, p] += 1
    groups = defaultdict(list)
    for (v, n, p, spec, _), rows in sorted(raw.items()):
        groups[v, n, p, spec].append(np.mean(rows, axis=0))
    w = {k: measure.weights(k) for k in {len(rows) for rows in groups.values()}}
    means = {}
    rates = []
    for (v, n, p, spec), a in groups.items():
        arr = np.array(a)
        arr[:, : len(M)] *= 100
        means[v, n, p, spec] = arr
        estimates = measure.bootstrap(arr, w[len(a)])
        count = totals[v, n, p] // (1 if spec == "both" else 2)
        for j, k in enumerate(FIELDS):
            total = round(estimates[j, 0] * count / (100 if k in M else 1))
            rates.append([panel, v, n, p, spec, k, count, total, *ag.fmt(estimates[j])])
    primary = {}
    tests = []
    for spec in ("both", "1", "2"):
        baseline = means["48", 512, "standard", spec] - means["5", 512, "standard", spec]
        comparisons = {"initial": baseline}
        if panel == B:
            for name, (n, p) in zip(("first", "limit", "both"), d.CONDITIONS[1:], strict=True):
                q = means["48", n, p, spec] - means["5", n, p, spec]
                comparisons[name + "_gap"] = q
                comparisons[name + "_reduction"] = baseline - q
                comparisons[name + "_gain_5"] = (
                    means["5", n, p, spec] - means["5", 512, "standard", spec]
                )
        for label, z in comparisons.items():
            raw_ci = measure.bootstrap(z, w[len(z)])
            simultaneous = measure.bootstrap(z, w[len(z)], 3)
            omit = measure.omitted(z)
            for j, k in enumerate(FIELDS):
                adjust = panel == B and k == "function" and label in GAPS and spec == "both"
                estimate = simultaneous[j] if adjust else raw_ci[j]
                if k == "function" and spec == "both":
                    primary[label] = list(map(float, estimate))
                tests.append(
                    [
                        panel,
                        k,
                        label,
                        spec,
                        *ag.fmt(estimate),
                        3 if adjust else 1,
                        *ag.fmt(omit[:, j]),
                    ]
                )
    result = {"n": len(values), "subset_cost_usd": spend / 2e6, "function": primary}
    if panel == B:
        result["repeated"] = primary["initial"][1] > 0
        for name in ("first", "limit"):
            result[name + "_recovery"] = bool(
                result["repeated"]
                and primary[name + "_reduction"][1] > 0
                and primary[name + "_gain_5"][0] > 0
            )
    return rates, tests, result


def check(panel, out=d.OUT, write=False):
    values = load(panel, out)
    rates, tests, result = analysis(panel, values)
    names = filenames(panel)
    calibrate.save_csv(out / names[2], REPORT, rates, write)
    calibrate.save_csv(out / names[3], TEST, tests, write)
    calibrate.save_json(out / names[4], result, write)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=(A, B), default=A)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    if args.export:
        export(args.panel, args.out)
    print(json.dumps(check(args.panel, args.out, args.export), indent=2))
