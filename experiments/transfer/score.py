"""Validate and aggregate private generations. Output contains no generated text."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.fusion.audit import closing_lines
from experiments.fusion.measure import grade

from .items import ROOT, digest, questions
from .run import NAME, plan, verify, write_json
from .weights import MODELS, file_hash

LIMITS = (1024, 2048)
DATA = ROOT / "results"
GOLD = {q["id"]: q["answer"] for q in questions()}


def one(row, limit):
    """Score one trajectory under a deadline. No partial answer can earn credit."""
    stopped = row["finish"] == "stop" and row["completion_tokens"] <= limit
    base = dict(
        row,
        form="plain" if row["form"].startswith("plain") else "footer",
        finish="stop" if stopped else "length",
    )
    mark = grade(base, GOLD[row["id"]])
    correct = mark["correct"]
    closed = grade(closing_lines(base), GOLD[row["id"]])
    return dict(
        n=1,
        correct=int(correct),
        first3=int(correct and row["draw"] < 3),
        compliant=int(mark["grammar"]),
        joint=int(mark["joint"]),
        timeout=int(not stopped),
        unparsed=int(stopped and not mark["parsed"]),
        wrong=int(stopped and mark["parsed"] and not correct),
        strict=int(correct and mark["result_line"]),
        closed=int(closed["correct"]),
        tokens=min(row["completion_tokens"], limit),
    )


def aggregate(folder):
    if json.loads((folder / "manifest.json").read_text()) != plan():
        raise ValueError("Wrong plan")
    counts = defaultdict(Counter)
    provenance = {"plan": digest(plan()), "models": {}}
    renderings = {}
    for name in MODELS:
        info = json.loads((folder / (name + "-info.json")).read_text())
        for row in verify(folder, name):
            key = (name[:2], row["seed"])
            rendering = row["rendered"], row["prompt_tokens"]
            if renderings.setdefault(key, rendering) != rendering:
                raise ValueError("Prompt differs within a checkpoint family")
            for limit in LIMITS:
                counts[name, row["domain"], row["id"], row["form"], limit].update(one(row, limit))
        provenance["models"][name] = dict(info, output_sha256=file_hash(folder / (name + ".jsonl")))
    rows = [
        dict(model=m, domain=d, id=i, form=f, limit=h, **c)
        for (m, d, i, f, h), c in sorted(counts.items())
    ]
    return rows, provenance


def save_csv(path, rows):
    if not rows:
        raise ValueError("Refusing empty export")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT.parents[1] / "runs" / NAME)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    rows, provenance = aggregate(args.folder)
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out / "counts.csv", rows)
    write_json(args.out / "provenance.json", provenance)
    print("Scored", sum(r["n"] for r in rows if r["limit"] == 2048), "responses at both limits.")


if __name__ == "__main__":
    main()
