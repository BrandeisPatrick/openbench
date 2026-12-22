"""Exploratory comparisons across transitions using only the published numerical files."""

import argparse
import csv
from itertools import pairwise

import numpy as np

from experiments.replication import aggregate as ag
from experiments.shift import calibrate, release
from experiments.shift import design as d
from experiments.shift import measure as m

from . import assess, parse

ROWS = "transition_checks.csv"
HEADER = ("panel", "quantity", "comparison", "n", "estimate", "low", "high")
EDGES = tuple(pairwise(d.VERSIONS))
TARGET = "48_5"


def matrix(data, n, models, key, selected):
    z = np.full((n, 2, 2, len(models)), np.nan)
    pos = {v: i for i, v in enumerate(selected)}
    for (v, i, s, b, _cap, _request), q in data.items():
        if v in models and i in pos:
            z[pos[i], s, b, models.index(v)] = q[key]
    if not np.isfinite(z).all():
        raise ValueError("Incomplete set")
    return z.mean(axis=(1, 2)) * 100


def operations(values, key):
    left = values["47_48"]
    target = values[TARGET]
    right = values["5_55"]
    return {
        **values,
        "earlier_minus_target": left - target,
        "target_minus_later": target - right,
        "target_minus_flanks": target - (left + right) / 2,
        **(
            {
                "47_48_minus_46_47": left - values["46_47"],
                "47_48_minus_45_46": left - values["45_46"],
            }
            if key == "j"
            else {}
        ),
    }


def derive(data, main):
    """Orient code loss as earlier minus later. J and MMD are symmetric."""
    inputs = {}
    for metric in (*parse.MEASURES, "favorable"):
        mat = matrix(
            data, 96, d.VERSIONS, metric if metric != "favorable" else "function", range(96)
        )
        if metric == "favorable":
            mat += matrix(data, 96, d.VERSIONS, "refused", range(96))
        values = {f"{a}_{b}": mat[:, idx] - mat[:, idx + 1] for idx, (a, b) in enumerate(EDGES)}
        for label, scores in operations(values, metric).items():
            inputs["all96", metric, label] = scores
    for name in ("j", "mmd", "mmd_code", "part_code"):
        values = {f"{a}_{b}": np.array([r[f"{name}_{a}_{b}"] for r in main]) for a, b in EDGES}
        for label, scores in operations(values, name).items():
            inputs["all96", name, label] = scores
    for name in ("function", "closed_function", "cap", "def128"):
        mat = matrix(data, 24, ("48", "5", "48d", "5d"), name, d.selected("48d"))
        a, b, c, e = mat.T
        for label, gap in (
            ("adaptive", a - b),
            ("disabled", c - e),
            ("disabled_minus_adaptive", c - e - a + b),
        ):
            inputs["matched24", name, label] = gap
    return inputs


def rows():
    data = assess.load(assess.A, assess.d.OUT)
    main = release.load_items(d.OUT / release.NAMES[1])[release.MAIN]
    inputs = derive(data, main)
    for n in (96, 24):
        keys = [k for k, x in inputs.items() if len(x) == n]
        array = np.column_stack([inputs[k] for k in keys])
        for key, est in zip(keys, m.bootstrap(array, m.weights(n)), strict=True):
            yield [*key, n, *ag.fmt(est)]


def check(write=False):
    calibrate.save_csv(assess.d.OUT / ROWS, HEADER, rows(), write)
    with (assess.d.OUT / ROWS).open(newline="") as f:
        results = {
            (r["quantity"], r["comparison"]): float(r["estimate"]) for r in csv.DictReader(f)
        }
    comparison = assess.check(assess.A)["function"]["initial"]
    if abs(results["function", TARGET] - comparison[0]) > 1e-10:
        raise ValueError("Mismatched discovery result")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    check(p.parse_args().write)
    print("Verified matched comparisons across all five transitions.")
