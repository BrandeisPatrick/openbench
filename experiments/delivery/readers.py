"""Post hoc paired contrasts between two extraction rules and across release steps."""

import argparse
from itertools import pairwise

import numpy as np

from experiments.replication import aggregate as ag
from experiments.shift import calibrate, measure

from . import assess
from . import design as d
from .heldout import by_item

HEADER = (
    "panel",
    "cap",
    "request",
    "measure",
    "n",
    "estimate",
    "low",
    "high",
    "omit1",
    "omit2",
    "omit3",
    "omit4",
)
FILE = "reader_comparisons.csv"
EVENTS = "reader_exclusions.csv"
COUNT_FIELDS = (
    "panel",
    "model",
    "cap",
    "request",
    "n",
    "primary",
    "strict",
    "excluded",
    "excluded_capped",
    "excluded_unclosed",
    "both",
)


def estimands(values, condition):
    out = {}
    for a, b in pairwise(d.VERSIONS):
        pair = f"{a}_{b}"
        plain = 100 * by_item(values, "function", a, b, condition)
        strict = 100 * by_item(values, "closed_function", a, b, condition)
        out["primary_" + pair] = plain
        out["strict_" + pair] = strict
        # Changes induced solely by reading the same responses in different ways.
        out["penalty_" + pair] = strict - plain
    for metric in ("primary", "strict", "penalty"):
        q = [out[metric + "_" + k] for k in ("47_48", "48_5", "5_55")]
        out[metric + "_excess"] = q[1] - (q[0] + q[2]) / 2
    return out


def rows():
    for panel, n in [(assess.A, 96), (assess.B, 48)]:
        values = assess.load(panel, d.OUT)
        w = measure.weights(n)
        start = estimands(values, d.CONDITIONS[0])
        for cap, arm in d.CONDITIONS[:1] if panel == assess.A else d.CONDITIONS:
            q = estimands(values, (cap, arm))
            if (cap, arm) != d.CONDITIONS[0]:
                for k in ("primary_48_5", "strict_48_5", "penalty_48_5"):
                    q[k + "_reduction"] = start[k] - q[k]
            table = np.column_stack(list(q.values()))
            deleted = measure.omitted(table)
            for j, (k, estimate) in enumerate(zip(q, measure.bootstrap(table, w), strict=True)):
                yield [panel, cap, arm, k, n, *ag.fmt(estimate), *ag.fmt(deleted[:, j])]


def exclusions():
    for panel in (assess.A, assess.B):
        values = assess.load(panel, d.OUT)
        for cap, arm in d.CONDITIONS[:1] if panel == assess.A else d.CONDITIONS:
            for model in d.VERSIONS:
                replies = [
                    r
                    for (m, _i, _s, _b, n, p), r in values.items()
                    if (m, n, p) == (model, cap, arm)
                ]
                extra = [r for r in replies if r["function"] and not r["closed_function"]]
                yield [
                    panel,
                    model,
                    cap,
                    arm,
                    len(replies),
                    sum(r["function"] for r in replies),
                    sum(r["closed_function"] for r in replies),
                    len(extra),
                    sum(r["cap"] for r in extra),
                    sum(1 - r["fence_pair"] for r in extra),
                    sum(r["cap"] and not r["fence_pair"] for r in extra),
                ]


def check(write=False):
    calibrate.save_csv(d.OUT / FILE, HEADER, rows(), write)
    calibrate.save_csv(d.OUT / EVENTS, COUNT_FIELDS, exclusions(), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    check(parser.parse_args().write)
    print("Verified same-response reader differences.")
