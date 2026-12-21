"""Reproduce aggregate pilot statistics and diagnostics from a complete private run."""

import argparse
import csv
import io
import json
import math
import statistics as stats
from pathlib import Path

from . import pilot
from .measure import DRAWS, FORMS, grade, summarize

ROOT = Path(__file__).resolve().parents[2]


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def sensitivity(deltas):
    """All deltas are item-level fractions. Outputs except counts are percentage points."""
    n = len(deltas)
    mean = stats.fmean(deltas)
    deletions = [(sum(deltas) - x) / (n - 1) for x in deltas]
    sd = stats.stdev(deltas) * 100
    factor = stats.NormalDist().inv_cdf(0.975) + stats.NormalDist().inv_cdf(0.8)
    return dict(
        items=n,
        positive=sum(x > 1e-12 for x in deltas),
        negative=sum(x < -1e-12 for x in deltas),
        mean_pp=100 * mean,
        min_loo_pp=100 * min(deletions),
        max_loo_pp=100 * max(deletions),
        sd_pp=sd,
        approx_mde_150_pp=sd * factor / math.sqrt(150),
        approx_items_for_5pp=math.ceil((sd * factor / 5) ** 2),
    )


def collect(folder, size):
    if json.loads((folder / "manifest.json").read_text()) != pilot.manifest(size):
        raise ValueError("Wrong manifest")
    raw = {}
    tables = {}
    versions = set()
    for name in pilot.MODELS[size]:
        path = folder / (name + ".jsonl")
        tables[name] = pilot.verify(size, name, path)
        raw[name] = [json.loads(s) for s in path.read_text().splitlines()]
        versions.update(
            tuple(r[k] for k in ("vllm", "transformers", "torch", "cuda", "gpu")) for r in raw[name]
        )
    if len(versions) != 1:
        raise ValueError("Unexpected runtime changes")
    if tables != json.loads((folder / "item_scores.json").read_text()):
        raise ValueError("Item score mismatch")
    summary = summarize(tables)
    if summary != json.loads((folder / "summary.json").read_text()):
        raise ValueError("Summary mismatch")
    return raw, tables, summary, versions.pop()


def rounded(row):
    return {key: round(v, 5) if isinstance(v, float) else v for key, v in row.items()}


def ambiguity_bounds(groups, left, right):
    """Reassign unresolved outcomes arbitrarily, holding all other outcomes fixed."""
    cells = {(g["model"], g["form"]): g for g in groups}
    positive = [cells[left, "plain"], cells[right, "footer"]]
    negative = [cells[left, "footer"], cells[right, "plain"]]
    if len({r["n"] for r in positive + negative}) != 1:
        raise ValueError("Unbalanced groups")
    n = positive[0]["n"]
    point = sum(r["correct"] for r in positive) - sum(r["correct"] for r in negative)
    return rounded(
        dict(
            left=left,
            right=right,
            observed_pp=100 * point / n,
            lowest_pp=100 * (point - sum(r["unresolved"] for r in negative)) / n,
            highest_pp=100 * (point + sum(r["unresolved"] for r in positive)) / n,
        )
    )


def describe(raw, tables, summary):
    gold = {q["id"]: q["answer"] for q in pilot.QUESTIONS}
    groups = []
    by_item = []
    costs = []
    for name, rows in raw.items():
        for form in FORMS:
            samples = [grade(r, gold[r["id"]]) for r in rows if r["form"] == form]
            result = {"model": name, "form": form, "n": len(samples)}
            for k in ("correct", "grammar", "joint", "capped", "parsed", "tokens", "result_line"):
                result[k] = sum(r[k] for r in samples)
            result["unresolved"] = sum(r["capped"] or not r["parsed"] for r in samples)
            result["median_tokens"] = stats.median(r["tokens"] for r in samples)
            result["extra_lines"] = sum(
                sum(bool(line.strip()) for line in r["text"].splitlines())
                > (1 if form == "plain" else 3)
                for r in rows
                if r["form"] == form
            )
            for k in ("pass3", "agreement", "wrong_agreement"):
                agg = summary["means"][name][form + "_" + k]
                result[k] = agg["mean"]
                result[k + "_items"] = agg["items"]
            if result["n"] != len(gold) * DRAWS:
                raise ValueError("Bad group size")
            groups.append(rounded(result))
        for i, row in sorted(tables[name].items()):
            by_item.append(dict(model=name, id=i, **rounded(row)))
        costs.append(
            rounded(
                dict(
                    model=name,
                    **{
                        k: 100 * summary["means"][name][k]["mean"]
                        for k in ("cost", "work_limit", "seed_split_cost")
                    },
                )
            )
        )
    rows = []
    for pair, metrics in summary["paired_pp"].items():
        left, right = pair.split(" minus ")
        for metric, (point, low, high) in metrics.items():
            deltas = [tables[left][i][metric] - tables[right][i][metric] for i in sorted(gold)]
            s = sensitivity(deltas)
            if abs(s["mean_pp"] - point) > 0.0001:
                raise ValueError("Inconsistent paired mean")
            rows.append(
                rounded(dict(left=left, right=right, metric=metric, low_pp=low, high_pp=high, **s))
            )
    return {
        "form_counts.csv": groups,
        "unresolved_bounds.csv": [
            ambiguity_bounds(groups, a, b)
            for a, b in [("MOPD", "Mix"), ("Merge", "Mix"), ("MOPD", "Merge")]
        ],
        "costs_pp.csv": costs,
        "comparisons.csv": rows,
        "item_means.csv": by_item,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=list(pilot.MODELS), default="4b")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    folder = args.out / ("fusion-" + args.size)
    raw, tables, summary, environment = collect(folder, args.size)
    files = describe(raw, tables, summary)
    print("Environment", environment)
    for name, rows in files.items():
        if name == "item_means.csv":
            continue
        if name == "comparisons.csv":
            rows = [r for r in rows if r["metric"] == "cost"]
        print(csv_text(rows), end="")
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        for name, rows in files.items():
            (args.export / name).write_text(csv_text(rows))
        version = dict(
            zip(("vllm", "transformers", "torch", "cuda", "gpu"), environment, strict=True)
        )
        (args.export / "environment.json").write_text(json.dumps(version, indent=2) + "\n")


if __name__ == "__main__":
    main()
