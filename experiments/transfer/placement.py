"""Audit answer location separately from the published screening rule."""

import argparse
import csv
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from . import analyze, order, run, score
from .decision import PRIMARY, interval
from .items import DRAWS, FORMS, ROOT, digest
from .weights import MODELS, file_hash, identity

LABEL = re.compile(r"RESULT ([+-]?[0-9]+)")
MEASURES = (
    "correct",
    "strict",
    "anywhere",
    "single",
    "label_only",
    "displaced",
    "conflict",
    "conflict_final",
    "tag_next",
    "compliant",
    "joint",
    "timeout",
    "unparsed",
    "wrong",
    "tokens",
    "missing",
)
PAIRED = (
    "strict",
    "anywhere",
    "location_gap",
    "correct",
    "compliant",
    "joint",
    "timeout",
    "displaced",
)


def labels(text):
    """Resolve the integer without seeing the expected answer."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    matches = [
        (i, int(m[1]))
        for i, line in enumerate(lines)
        if (m := LABEL.fullmatch(line)) and len(m[1]) <= 50
    ]
    distinct = {n for _, n in matches}
    unique = next(iter(distinct)) if len(distinct) == 1 else None
    tag_next = any(i + 1 < len(lines) and lines[i + 1].startswith("REPORT ") for i, _ in matches)
    return unique, len(matches), len(distinct) > 1, tag_next


def metrics(r, limit):
    mark = score.one(r, limit)
    value, count, conflict, tag_next = (
        labels(r["text"]) if not mark["timeout"] else (None, 0, False, False)
    )
    correct = int(value == score.GOLD[r["id"]])
    mark.update(
        anywhere=correct,
        single=int(correct and count == 1),
        label_only=int(correct and not mark["correct"]),
        displaced=int(correct and not mark["strict"]),
        conflict=int(conflict),
        conflict_final=int(conflict and mark["strict"]),
        tag_next=int(tag_next),
        missing=int(not count and not mark["timeout"]),
    )
    return {k: mark[k] for k in MEASURES}


def extract(base, extra, root):
    rows = []
    info = {"order_plan": digest(order.manifest()), "models": {}}
    if json.loads((base / "manifest.json").read_text()) != run.plan():
        raise ValueError("Wrong main plan")
    if json.loads((extra / "order-manifest.json").read_text()) != order.manifest():
        raise ValueError("Wrong order plan")
    for source, models in (("transfer", MODELS), ("order", order.MODELS)):
        seen = {}
        for model in models:
            counts = defaultdict(Counter)
            if source == "order":
                records = order.verify(extra, model)
                src = json.loads((extra / f"order-{model}-info.json").read_text())
                original = json.loads((base / (model + "-info.json")).read_text())
                if src != original:
                    raise ValueError(f"Changed runtime or checkpoint for {model}")
                info["models"][model] = dict(
                    src, output_sha256=file_hash(extra / f"order-{model}.jsonl")
                )
            else:
                records = run.verify(base, model)
            for r in records:
                key = (model[:2], r["seed"])
                render = (r["rendered"], r["prompt_tokens"])
                if seen.setdefault(key, render) != render:
                    raise ValueError("Inconsistent rendering")
                form = r["version"] if source == "order" else r["form"]
                for limit in score.LIMITS:
                    counts[r["id"], form, limit].update(metrics(r, limit))
            for (i, f, h), c in sorted(counts.items()):
                rows.append(dict(source=source, model=model, id=i, form=f, limit=h, **c))
    root.mkdir(exist_ok=True, parents=True)
    score.save_csv(root / "locations.csv", rows)
    run.write_json(root / "order_provenance.json", info)


def read(root):
    main = analyze.load(root)
    info = json.loads((root / "order_provenance.json").read_text())
    if info["order_plan"] != digest(order.manifest()) or set(info["models"]) != set(order.MODELS):
        raise ValueError("Different order protocol or model set")
    for m, spec in info["models"].items():
        if identity(m) != (spec["model"], spec["revision"]):
            raise ValueError("Checkpoint mismatch")
    data = {}
    with (root / "locations.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            source, m, i, fm, h = r["source"], r["model"], r["id"], r["form"], int(r["limit"])
            key = (m, i, fm, h)
            if key in data:
                raise ValueError("Duplicate cell")
            values = {k: int(r[k]) for k in MEASURES}
            if (
                any(not 0 <= v <= DRAWS for k, v in values.items() if k != "tokens")
                or not DRAWS <= values["tokens"] <= DRAWS * h
                or values["correct"] + values["timeout"] + values["unparsed"] + values["wrong"]
                != DRAWS
                or values["strict"] + values["displaced"] - values["conflict_final"]
                != values["anywhere"]
                or values["conflict_final"] > values["conflict"]
                or values["single"] > values["anywhere"]
                or values["label_only"]
                > min(values["displaced"], values["unparsed"] + values["wrong"])
                or values["anywhere"] - values["label_only"] > values["correct"]
                or values["anywhere"] + values["timeout"] + values["missing"] + values["conflict"]
                > DRAWS
                or values["joint"] > min(values["compliant"], values["strict"])
                or values["strict"] > values["correct"]
            ):
                raise ValueError(f"Inconsistent location counts at {key}")
            if source == "transfer":
                if any(main[key][k] != v for k, v in values.items() if k in main[key]):
                    raise ValueError("Transfer scores differ")
            elif source != "order" or fm not in order.VERSIONS:
                raise ValueError("Unknown response set")
            data[key] = values
    added = {
        (m, i, f, h)
        for m in order.MODELS
        for i in analyze.IDS
        for f in order.VERSIONS
        for h in score.LIMITS
    }
    if set(data) != added | set(main):
        raise ValueError("Unexpected location sample")
    return data


def summarize(data):
    effect_rows = []
    totals = []
    differences = []
    for limit in score.LIMITS:
        for model in MODELS:
            for form in FORMS + (order.VERSIONS if model in order.MODELS else ()):
                s = {k: sum(data[model, i, form, limit][k] for i in analyze.IDS) for k in MEASURES}
                totals.append(
                    dict(model=model, form=form, limit=limit, n=len(analyze.IDS) * DRAWS, **s)
                )
        for model in order.MODELS:

            def change(i, k, m=model, h=limit):
                old, new = [data[m, i, v, h] for v in order.VERSIONS]
                if k == "location_gap":
                    return (new["strict"] - old["strict"]) - (new["anywhere"] - old["anywhere"])
                return new[k] - old[k]

            for k in PAIRED:
                a, b, c = interval([change(i, k) for i in analyze.IDS], DRAWS)
                effect_rows.append(dict(model=model, metric=k, limit=limit, mean=a, low=b, high=c))
        for left, right in PRIMARY:
            for desc, fs in [("A", FORMS[:2]), ("B", FORMS[2:]), ("pooled", FORMS)]:
                for metric in ("correct", "strict", "anywhere", "single"):
                    vals = [
                        sum(
                            s * (data[left, i, f, limit][metric] - data[right, i, f, limit][metric])
                            for f, s in zip(fs, (1, -1, 1, -1)[: len(fs)], strict=True)
                        )
                        for i in analyze.IDS
                    ]
                    a, b, c = interval(vals, DRAWS * len(fs) // 2)
                    differences.append(
                        dict(
                            left=left,
                            right=right,
                            wording=desc,
                            limit=limit,
                            metric=metric,
                            mean=a,
                            low=b,
                            high=c,
                        )
                    )
    tables = {
        "location_totals.csv": totals,
        "order_effects.csv": effect_rows,
        "parser_contrasts.csv": differences,
    }
    return {name: [analyze.rounded(r) for r in rows] for name, rows in tables.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=score.DATA)
    p.add_argument("--runs", type=Path, default=ROOT.parents[1] / "runs")
    p.add_argument("--extract", action="store_true", help="Read the two private runs")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.extract:
        extract(args.runs / run.NAME, args.runs / order.NAME, args.root)
    tables = summarize(read(args.root))
    with tempfile.TemporaryDirectory() as folder:
        for name, rows in tables.items():
            dest = args.root / name
            tmp = Path(folder) / name
            score.save_csv(tmp, rows)
            if args.write:
                dest.write_bytes(tmp.read_bytes())
            elif tmp.read_bytes() != dest.read_bytes():
                raise ValueError(f"Stale table {name}")
    for model in order.MODELS:
        print(
            model,
            {
                r["metric"]: r["mean"]
                for r in tables["order_effects.csv"]
                if r["model"] == model
                and r["limit"] == 1024
                and r["metric"] in ("strict", "anywhere", "location_gap")
            },
        )


if __name__ == "__main__":
    main()
