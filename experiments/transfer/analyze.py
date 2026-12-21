"""Recompute the decision and all contrasts from public, paired problem counts."""

import argparse
import csv
import json
import math
import statistics
import tempfile
from pathlib import Path

from .decision import CONTROLS, PRIMARY, SECONDARY, decide, differences, interval
from .items import ANCHOR_FORMS, DRAWS, FORMS, digest, questions
from .run import plan
from .score import DATA, LIMITS, save_csv
from .weights import MODELS, PINS, identity

DOMAINS = {q["id"]: q["domain"] for q in questions()}
IDS = sorted(k for k, v in DOMAINS.items() if v != "pilot")
PILOT = sorted(set(DOMAINS) - set(IDS))
FRESH = ("fresh", IDS, FORMS, MODELS)
REPEAT = ("pilot", PILOT, ANCHOR_FORMS, tuple(m for m in MODELS if m.startswith("q4_")))
PAIRS = PRIMARY + CONTROLS + SECONDARY
# Direct comparisons added after seeing the 9B control. They cannot enter decide().
PARENT_COMPARISONS = tuple((m + "_parent", m + "_mopd") for m in ("q4", "q8", "q9"))


def validate_cell(r):
    n = r["n"]
    ok = r["correct"]
    if (
        n != DRAWS
        or not n <= r["tokens"] <= n * r["limit"]
        or any(not 0 <= v <= n for k, v in r.items() if k not in ("tokens", "limit"))
        or ok + r["wrong"] + r["unparsed"] + r["timeout"] != n
        or not 0 <= r["first3"] <= DRAWS // 2
        or not 0 <= ok - r["first3"] <= DRAWS // 2
        or not r["joint"] <= r["strict"] <= ok
        or r["joint"] > r["compliant"]
        or r["compliant"] > n - r["timeout"]
        or r["closed"] > n - r["timeout"]
    ):
        raise ValueError(f"Inconsistent cell {r}")


def load(root):
    data = {}
    with (root / "counts.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            m, i, fm = row.pop("model"), row.pop("id"), row.pop("form")
            if row.pop("domain") != DOMAINS[i]:
                raise ValueError("Wrong domain")
            r = {k: int(v) for k, v in row.items()}
            validate_cell(r)
            key = m, i, fm, r["limit"]
            if key in data:
                raise ValueError("Duplicate count")
            data[key] = r
    expected = {
        (m, i, fm, h)
        for _, ids, forms, models in (FRESH, REPEAT)
        for m in models
        for i in ids
        for fm in forms
        for h in LIMITS
    }
    if set(data) != expected:
        raise ValueError("Mismatched public counts")
    for m, i, fm, h in expected:
        if h == 2048:
            continue
        small = data[m, i, fm, h]
        big = data[m, i, fm, 2048]
        if big["timeout"] > small["timeout"] or any(
            big[k] < v for k, v in small.items() if k != "timeout"
        ):
            raise ValueError("Deadlines mismatch")
    prov = json.loads((root / "provenance.json").read_text())
    if prov["plan"] != digest(plan()) or set(prov["models"]) != set(MODELS):
        raise ValueError("Unknown model or run")
    for name, info in prov["models"].items():
        if (info["model"], info["revision"]) != identity(name):
            raise ValueError("Unpinned model")
        if name != "sm_merge" and info["weights"] != PINS[name]["weights"]:
            raise ValueError("Unpinned weights")
    return data


def rounded(values):
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()}


def level(data, series, ids, forms, model, h):
    def total(selected, k):
        return sum(data[model, i, f, h][k] for i in ids for f in selected)

    denom = DRAWS * len(ids) * len(forms) // 2
    vals = differences(data, ids, model, None, h, forms=forms)
    cost, low, high = interval(vals, denom // len(ids))
    out = dict(
        series=series, model=model, limit=h, n_per_condition=denom, cost=cost, low=low, high=high
    )
    for k, selected in [("plain", forms[::2]), ("report", forms[1::2])]:
        for metric in ("correct", "compliant", "joint", "wrong", "unparsed", "timeout", "tokens"):
            out[k + "_" + metric] = total(selected, metric)
    return out


def contrast(data, series, ids, forms, left, right, limit):
    def diff(key):
        return differences(data, ids, left, right, limit, key, forms)

    per_item = DRAWS * len(forms) // 2
    n = len(ids) * per_item
    vals = diff("correct")
    est, lo, hi = interval(vals, per_item)

    def unresolved(m, selected):
        return sum(
            data[m, i, f, limit][k] for k in ("timeout", "unparsed") for i in ids for f in selected
        )

    low = 100 * (sum(vals) - unresolved(left, forms[1::2]) - unresolved(right, forms[::2])) / n
    high = 100 * (sum(vals) + unresolved(left, forms[::2]) + unresolved(right, forms[1::2])) / n
    out = dict(
        series=series,
        posthoc=(left, right) in PARENT_COMPARISONS,
        left=left,
        right=right,
        limit=limit,
        mean=est,
        low=lo,
        high=hi,
        positive=sum(v > 0 for v in vals),
        ties=vals.count(0),
        negative=sum(v < 0 for v in vals),
        lower_bound=low,
        upper_bound=high,
    )
    for key in ("strict", "closed"):
        out[key] = 100 * sum(diff(key)) / n
    for key in ("timeout", "unparsed", "wrong"):
        out[key + "_contribution"] = -100 * sum(diff(key)) / n
    if abs(sum(x for k, x in out.items() if k.endswith("_contribution")) - est) > 1e-9:
        raise ValueError("Accounting mismatch")
    topics = sorted({DOMAINS[i] for i in ids})
    if len(topics) > 1:
        leave = []
        for topic in topics:
            kept = [v for i, v in zip(ids, vals, strict=True) if DOMAINS[i] != topic]
            leave.append(100 * sum(kept) / (len(kept) * per_item))
        out.update(min_leave_topic=min(leave), max_leave_topic=max(leave))
    else:
        out.update(min_leave_topic="", max_leave_topic="")
    return out


def planning(data):
    """Post hoc precision scenarios for one paired mean, outside the frozen decision rule."""
    rows = []
    for left, right in PRIMARY:
        deltas = differences(data, IDS, left, right, 1024)
        sd = statistics.stdev([100 * v / (2 * DRAWS) for v in deltas])
        rows.append(
            dict(
                left=left,
                right=right,
                problems=len(IDS),
                sd_pp=sd,
                approx_mde_pp=2.8 * sd / math.sqrt(len(IDS)),
                approx_n_2pp=math.ceil((2.8 * sd / 2) ** 2),
                approx_n_5pp=math.ceil((2.8 * sd / 5) ** 2),
            )
        )
    return rows


def derive(data):
    checks, advance = decide(data, IDS)
    levels = []
    comparisons = []
    for series, ids, forms, models in (FRESH, REPEAT):
        for h in LIMITS:
            levels.extend(level(data, series, ids, forms, m, h) for m in models)
            pairs = PAIRS + PARENT_COMPARISONS if series == "fresh" else PAIRS
            comparisons.extend(
                contrast(data, series, ids, forms, a, b, h)
                for a, b in pairs
                if a in models and b in models
            )
    output = {
        "levels.csv": levels,
        "contrasts.csv": comparisons,
        "screen.csv": checks,
        "planning.csv": planning(data),
    }
    return {k: [rounded(v) for v in values] for k, values in output.items()}, advance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--write", action="store_true", help="Refresh derived tables")
    args = parser.parse_args()
    data = load(args.root)
    tables, advance = derive(data)
    with tempfile.TemporaryDirectory() as folder:
        for name, rows in tables.items():
            temp = Path(folder) / name
            save_csv(temp, rows)
            output = args.root / name
            if args.write:
                output.write_bytes(temp.read_bytes())
            elif temp.read_bytes() != output.read_bytes():
                raise ValueError(f"Stale table {name}")
    print("Verified", len(data) // 2 * DRAWS, "responses in aggregate. Two nested scoring limits.")
    for r in tables["screen.csv"]:
        print(
            f"{r['left']} vs {r['right']}  {r['mean']:+.2f} [{r['low']:+.2f},"
            f" {r['high']:+.2f}] pp  meets rule: {r['meets_rule']}"
        )
    print("Advance to further calibration:", advance)


if __name__ == "__main__":
    main()
