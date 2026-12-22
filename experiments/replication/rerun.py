"""Compare two acquisitions of the identical Qwen3.5-9B parent on identical prompts."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.evidence.routing import aggregate as old
from experiments.evidence.routing import features
from experiments.evidence.routing import run as earlier

from . import aggregate as ag
from . import analysis, run, transfer
from . import design as d

BEFORE = "q9_parent"
AFTER = "q9_base"
ORDERED = "b036ca046e700ed1af9b00941c2881933eff3ec4ffdb65619e5324a563407900"
TASKS = ("rewrite", "all_tasks", "transfer")
ITEMS = "rerun_items.csv"
META = "rerun_inputs.json"
HEADER = ("case", "form", *(k + "_" + t for k in ("before", "after") for t in TASKS))


def provenance(root):
    first = json.loads((old.OUT / "provenance.json").read_text())["models"]
    last = json.loads((root / ag.META).read_text())["members"]
    a, b = first[BEFORE], last[AFTER]
    if a["identity"] != b["model"] or any(
        a[k] != b[k] for k in ("weights", "template", "tokenizer")
    ):
        raise ValueError("Checkpoint mismatch")
    if a["renders"]["test"] != ORDERED or b["renders"]["repeat"] != d.INPUT_IDS["repeat"]:
        raise ValueError("Unrecognized input rendering")
    if d.original.prompts("test") != d.prompts("repeat"):
        raise ValueError("Prompt mismatch")
    old_seeds = {d.original.seed(BEFORE, "test", i) for i in range(1152)}
    if old_seeds.intersection(d.seed(AFTER, "repeat", i) for i in range(1152)):
        raise ValueError("Overlapping samples")
    return {
        "earlier": {m: first[m]["sha256"] for m in (BEFORE, *transfer.SOURCE_MODELS)},
        "later": {m: last[m]["sha256"] for m in (AFTER, *("q9_" + v for v in d.TEACHERS))},
        "plan": d.core.file_hash(d.ROOT / "rerun.md"),
        "items": d.core.file_hash(root / ITEMS),
        "code": d.core.file_hash(Path(__file__)),
        "model": b["model"],
        "responses_per_run": 1152,
    }


def export(root, source, target):
    priors = (BEFORE, *transfer.SOURCE_MODELS)
    later = (AFTER, *("q9_" + v for v in d.TEACHERS))
    a = {m: earlier.check(source, m)["sha256"] for m in priors}
    b = {m: run.check(target, m)["sha256"] for m in later}
    first = {m: old.raw(source, m)[0]["test"] for m in priors}
    last = {m: ag.raw_records(target, m)[0]["repeat"] for m in later}
    values = []
    for i, w in np.ndindex(48, 2):
        scores = []
        refs = [ag.means(first[m][i, 2, w])[0] for m in transfer.SOURCE_MODELS]
        for answers in (first[BEFORE], last[AFTER]):
            assigned = []
            for j in range(3):
                u = ag.means(answers[i, j, w])[0]
                matched = [ag.means(last[m][i, j, w])[0] for m in later[1:]]
                z = np.array([np.mean(ag.kernel(u, v)) for v in matched])
                assigned.append(ag.relative(z, j))
            rewrite = ag.means(answers[i, 2, w])[0]
            x = [transfer.projection(rewrite, refs[h], refs[h + 1]) for h in (0, 2, 4)]
            scores.extend((assigned[2], np.mean(assigned), np.average(x, weights=[1, 1, 2])))
        values.append([i, w, *ag.fmt(np.array(scores))])
        features.features.cache_clear()
    old.plain(root / ITEMS, HEADER, values)
    meta = provenance(root)
    if meta["earlier"] != a or meta["later"] != b:
        raise ValueError("Changed input files")
    d.core.write_json(root / META, meta)


def load(root):
    if json.loads((root / META).read_text()) != provenance(root):
        raise ValueError("Mismatched inputs")
    table = np.full((48, 2, 2, 3), np.nan)
    with (root / ITEMS).open(newline="") as f:
        data = csv.reader(f)
        if next(data) != list(HEADER):
            raise ValueError("Unexpected header")
        for i, w, *v in data:
            if not 0 <= int(i) < 48 or w not in ("0", "1"):
                raise ValueError("Unknown item")
            block = table[int(i), int(w)]
            if not np.isnan(block).all():
                raise ValueError("Duplicate item")
            block[:] = np.array(v, float).reshape(2, 3)
    if not np.all(np.abs(table) <= 1):
        raise ValueError("Missing or invalid score")
    current = analysis.load(root)[0]["repeat", AFTER]
    measures = analysis.stats_by_task(current, "q9")
    extra = np.average(transfer.load(root)[AFTER], axis=2, weights=[1, 1, 2])
    for j, col in enumerate((measures[:, :, 0], measures[:, :, 2], 100 * extra)):
        if not np.allclose(100 * table[:, :, 1, j], col, atol=3e-10, rtol=0):
            raise ValueError("Inconsistent reference score")
    return 100 * table


def compute(scores):
    if scores.shape != (48, 2, 2, 3) or not np.isfinite(scores).all():
        raise ValueError("Wrong rerun dimensions")
    rows = []
    for j, task in enumerate(TASKS):
        a, b = scores[:, :, 0, j], scores[:, :, 1, j]
        first, last = (b - a).mean(axis=0)
        lo, hi, *_ = analysis.bounds(analysis.weights(48) @ (b - a).mean(axis=1))
        rows.append(
            analysis.numeric(
                dict(
                    score=task,
                    earlier=a.mean(),
                    later=b.mean(),
                    change=(b - a).mean(),
                    low=lo,
                    high=hi,
                    first=first,
                    last=last,
                    warning=lo > 0 or hi < 0,
                )
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ag.OUT)
    p.add_argument("--export", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--source", type=Path, default=d.core.RUNS / d.original.NAME)
    p.add_argument("--target", type=Path, default=run.RAW)
    args = p.parse_args()
    if args.export:
        if not args.write:
            p.error("Use --write when regenerating inputs")
        export(args.root, args.source, args.target)
    rows = compute(load(args.root))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode()
    target = args.root / "rerun.csv"
    if args.write:
        target.write_bytes(data)
    elif target.read_bytes() != data:
        raise ValueError("Rerun table changed")
    print(
        "Verified the unchanged parent on 1,152 paired requests.",
        sum(r["warning"] for r in rows),
        "warnings.",
    )


if __name__ == "__main__":
    main()
