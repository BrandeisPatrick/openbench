"""Exact descriptive contrasts from published score tables. No model calls."""

import argparse
import csv
import io
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parent / "published"
DOMAINS = {"math": ("aime25", "aime26"), "instruction": ("ifeval", "ifbench")}
STUDIES = {"4B": "Wu", "8B": "Wu", "30B-A3B": "Ma"}
RESOLUTION = {"Wu": Decimal("0.1"), "Ma": Decimal("0.01")}


def load_scores(path=DATA / "scores.csv"):
    scores = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            model, name, source = row["model"], row["recipe"], row["reference"]
            if source != STUDIES[model] or name in scores[model]:
                raise ValueError(f"Duplicate or invalid source for {model} {name}")
            vals = {k: Decimal(row[k]) for benchmarks in DOMAINS.values() for k in benchmarks}
            if not all(0 <= x <= 100 and x.same_quantum(RESOLUTION[source]) for x in vals.values()):
                raise ValueError(f"Bad percentage or precision for {model} {name}")
            scores[model][name] = vals
    if set(scores) != set(STUDIES):
        raise ValueError("Incomplete studies")
    for size, group in scores.items():
        extra = {"Cascade", "OffPolicy"} if size == "30B-A3B" else {"TIES", "SCE", "DARE-TA"}
        if group.keys() != {"MOPD", "Mix", "TA", "Average"} | extra:
            raise ValueError(f"Incomplete or unknown recipes for {size}")
    return scores


def contrast(left, right, resolution):
    """All convex weightings within each domain, the same weights for both recipes."""
    diff = {key: left[key] - right[key] for key in left}
    math, instruction = ([diff[k] for k in keys] for keys in DOMAINS.values())
    means = [sum(domain) / len(domain) for domain in (math, instruction)]
    lo, hi = min(instruction) - max(math), max(instruction) - min(math)
    # Four source percentages enter each corner, each rounded by at most half a unit.
    allowance = 2 * resolution
    return {
        **diff,
        "math": means[0],
        "instruction": means[1],
        "gap": means[1] - means[0],
        "min_gap": lo,
        "max_gap": hi,
        "rounded_min": lo - allowance,
        "rounded_max": hi + allowance,
    }


def comparisons(scores):
    for model, ref in STUDIES.items():
        group = scores[model]
        for base in ("Mix", "TA"):
            for method in sorted(group):
                if method == base or (base == "TA" and method != "MOPD"):
                    continue
                yield {
                    "reference": ref,
                    "model": model,
                    "left": method,
                    "right": base,
                    **contrast(group[method], group[base], RESOLUTION[ref]),
                }


def joint_bounds(accuracy, compliance):
    """Tight joint-success bounds for two percentages on a common set of trials."""
    if not 0 <= min(accuracy, compliance) <= max(accuracy, compliance) <= 100:
        raise ValueError("Expected percentages")
    return max(0, accuracy + compliance - 100), min(accuracy, compliance)


def example(path=DATA / "mathif.csv"):
    with path.open(newline="") as f:
        (row,) = csv.DictReader(f)
    a, b, h = map(
        Decimal, (row["plain_correct"], row["constrained_correct"], row["hard_compliance"])
    )
    low, high = joint_bounds(b, h)
    return [dict(model=row["model"], cost=a - b, lower=low, upper=high)]


def serialize(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if stored results differ")
    args = parser.parse_args()
    rows = list(comparisons(load_scores()))
    for file, table in (("contrasts.csv", rows), ("joint_bounds.csv", example())):
        path = DATA / file
        result = serialize(table)
        if args.check:
            if path.read_text() != result:
                raise SystemExit(f"Rebuild {path} with profiles.py")
        else:
            path.write_text(result)
    print(serialize([r for r in rows if r["left"] == "MOPD"]), end="")
    print(serialize(example()), end="")


if __name__ == "__main__":
    main()
