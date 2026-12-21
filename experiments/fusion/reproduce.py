"""Check the paper's effects from public item counts without access to generated text."""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

from . import profiles
from .measure import DRAWS, paired_interval

ROOT = Path(__file__).resolve().parent / "results/4b"
MODELS = ("parent", "Mix", "MOPD", "Merge")
FORMS = ("plain", "footer", "compact", "direct")
SCORES = ("primary", "closed", "exact_result")


def load(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check(value, expected):
    if not math.isclose(float(value), float(expected), abs_tol=1.1e-4):
        raise ValueError(f"{value} differs from {expected}")


def main():
    output = profiles.serialize(list(profiles.comparisons(profiles.load_scores())))
    if output != (profiles.DATA / "contrasts.csv").read_text():
        raise ValueError("Published contrast mismatch")
    items = load("item_counts.csv")
    ids = sorted({r["id"] for r in items})
    lookup = {(r["model"], r["form"], r["id"]): r for r in items}
    if (
        len(items) != len(lookup)
        or len(ids) != 24
        or set(lookup) != set(product(MODELS, FORMS, ids))
    ):
        raise ValueError("Expected one row for every model, form and item")
    for r in items:
        if (
            int(r["n"]) != DRAWS
            or any(not 0 <= int(r[k]) <= DRAWS for k in SCORES)
            or sum(int(r[k]) for k in ["primary", "wrong", "capped", "unparsed"]) != DRAWS
        ):
            raise ValueError("Inconsistent score counts")

    def value(model, form, i, metric="primary"):
        return int(lookup[model, form, i][metric]) / DRAWS

    def costs(model, i, metric="primary"):
        return value(model, "plain", i, metric) - value(model, "footer", i, metric)

    def check_interval(values, row):
        for k, v in zip(("mean_pp", "lo_pp", "hi_pp"), paired_interval(values), strict=True):
            check(row[k], v)

    for r in load("outcomes.csv"):
        m, f = r["model"], r["form"]
        for key in [*SCORES, "capped", "wrong", "unparsed", "n"]:
            check(sum(int(lookup[m, f, i][key]) for i in ids), r[key])
    for r in load("scoring_sensitivity.csv"):
        key, a, b = r["metric"], r["left"], r["right"]
        vals = [costs(a, i, key) - costs(b, i, key) for i in ids]
        check_interval(vals, r)
        if key == "primary":
            print(f"{a} minus {b}: {paired_interval(vals)} pp")
            splits = Counter(1 if v > 1e-10 else -1 if v < -1e-10 else 0 for v in vals)
            print(f"  positive {splits[1]}, tied {splits[0]}, negative {splits[-1]}")
    for r in load("followup.csv"):
        m = r["model"]
        vals = []
        for i in ids:
            p, f, k, d = (value(m, form, i) for form in FORMS)
            vals.append(
                {
                    "no_report_work_cost": p - d,
                    "direct_report_cost": d - k,
                    "interaction": (p - f) - (d - k),
                }[r["contrast"]]
            )
        check_interval(vals, r)
    for r in load("costs_pp.csv"):
        check(100 * fmean(costs(r["model"], i) for i in ids), r["cost"])
    wr = load("wording_counts.csv")
    d = {(r["model"], r["variant"], r["id"]): r for r in wr}
    if len(wr) != 192 or len(d) != len(wr):
        raise ValueError("Missing wording conditions")
    for r in load("wording_effects.csv"):
        m, key = r["model"], r["metric"]
        a = [int(d[m, "direct", i][key]) for i in ids]
        b = [int(d[m, "explicit", i][key]) for i in ids]
        check(sum(a), r["direct"])
        check(sum(b), r["explicit"])
        if key == "correct":
            for item, ct in zip(ids, a, strict=True):
                check(value(m, "direct", item) * DRAWS, ct)
        check_interval([(y - x) / DRAWS for x, y in zip(a, b, strict=True)], r)
    gaps = load("wording_gaps.csv")
    if len(gaps) != 27:
        raise ValueError("Incomplete wording contrasts")
    for r in gaps:
        scores = []
        for i in ids:
            a, b, key = r["left"], r["right"], r["metric"]
            plain = (int(d[a, "direct", i][key]) - int(d[b, "direct", i][key])) / DRAWS
            revised = (int(d[a, "explicit", i][key]) - int(d[b, "explicit", i][key])) / DRAWS
            scores.append(
                {"direct": plain, "explicit": revised, "change": revised - plain}[r["variant"]]
            )
        check_interval(scores, r)
    print(
        "Verified the published profile contrasts, 2,880 outcomes in aggregate, "
        "paired costs and follow-up intervals."
    )


if __name__ == "__main__":
    main()
