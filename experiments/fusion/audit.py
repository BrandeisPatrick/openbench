"""Join primary and follow-up runs. Recheck how caps and cosmetic closing lines affect scores."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from . import analyze, direct, pilot
from .measure import DRAWS, FORMS, grade, paired_interval

MODELS = pilot.MODELS["4b"]
GOLD = {q["id"]: q["answer"] for q in pilot.QUESTIONS}
ORDER = (*FORMS, "direct")
CLOSERS = {"---", "***", "~~~", "$$", r"\]", "~~~text", "```"}


def closing_lines(row):
    """Remove trailing Markdown separators and closing fences. Do not search for a gold answer."""
    lines = row["text"].rstrip().splitlines()
    while lines and (not lines[-1].strip() or lines[-1].strip() in CLOSERS):
        lines.pop()
    return dict(row, text="\n".join(lines))


def variants(row):
    if row["form"] == "direct":
        row = dict(row, form="plain")
    base = grade(row, GOLD[row["id"]])
    forgiving = grade(closing_lines(row), GOLD[row["id"]])
    return dict(
        primary=int(base["correct"]),
        closed=int(forgiving["correct"]),
        exact_result=int(base["correct"] and base["result_line"]),
        capped=int(base["capped"]),
        unparsed=int(not base["capped"] and not base["parsed"]),
        wrong=int(not base["capped"] and base["parsed"] and not base["correct"]),
    )


def verify_direct(folder, env):
    tables, summary, version = direct.load_direct(folder)
    if version != env:
        raise ValueError("New runtime for extension")
    for name, obj in (("item_scores", tables), ("summary", summary)):
        if json.loads((folder / (name + ".json")).read_text()) != obj:
            raise ValueError("Direct score mismatch")
    return tables


def join(raw, primary, extra):
    checks = []
    items = []
    conditional = []
    token_total = 0
    request_keys = Counter()
    for name in MODELS:
        for form in ORDER:
            records = [r for r in raw[name] if r["form"] == form]
            assert len(records) == len(GOLD) * DRAWS
            counts = Counter()
            samples = {i: [] for i in GOLD}
            lengths = []
            for r in records:
                request_keys[name, r["seed"]] += 1
                row = variants(r)
                counts.update(row)
                samples[r["id"]].append(row)
                lengths.append(r["completion_tokens"])
            if counts["primary"] + counts["wrong"] + counts["capped"] + counts["unparsed"] != len(
                records
            ):
                raise ValueError("Scoring categories do not partition outcomes")
            token_total += sum(lengths)
            checks.append(
                dict(
                    model=name,
                    form=form,
                    n=len(records),
                    **counts,
                    total_tokens=sum(lengths),
                    median_tokens=median(lengths),
                )
            )
            for i, rep in samples.items():
                row = {k: sum(r[k] for r in rep) for k in counts}
                assert len(rep) == DRAWS
                if form == "direct":
                    target = extra[name][i]["correct"]
                else:
                    target = primary[name][i][form + "_correct"]
                assert abs(row["primary"] / DRAWS - target) < 1e-9
                items.append(dict(model=name, form=form, id=i, n=len(rep), **row))
        conditional.append(
            analyze.rounded(
                dict(
                    model=name,
                    **{
                        k: fmean(row[k] for row in extra[name].values())
                        for k in next(iter(extra[name].values()))
                    },
                )
            )
        )
    if set(request_keys.values()) != {1}:
        raise ValueError("Repeated seed within a checkpoint")
    return checks, items, conditional, token_total


def recalculate(items):
    cells = {(row["model"], row["id"], row["form"]): row for row in items}
    out = []
    for metric in ("primary", "closed", "exact_result"):
        for a, b in [("MOPD", "Mix"), ("MOPD", "Merge"), ("Merge", "Mix")]:
            vals = []
            for i in sorted(GOLD):
                total = (
                    cells[a, i, "plain"][metric]
                    - cells[a, i, "footer"][metric]
                    - cells[b, i, "plain"][metric]
                    + cells[b, i, "footer"][metric]
                )
                vals.append(total / DRAWS)
            est, lo, hi = paired_interval(vals)
            out.append(dict(metric=metric, left=a, right=b, mean_pp=est, lo_pp=lo, hi_pp=hi))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=analyze.ROOT / "runs")
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    raw, tables, summary, env = analyze.collect(args.out / "fusion-4b", "4b")
    files = analyze.describe(raw, tables, summary)
    supplement = args.out / direct.RUN_NAME
    extra = verify_direct(supplement, env)
    for name in MODELS:
        with (supplement / (name + ".jsonl")).open() as f:
            raw[name].extend(json.loads(line) for line in f)
    cells, items, one_line, total = join(raw, tables, extra)
    effects = direct.direct_comparison(tables, extra)
    sensitivity = recalculate(items)
    direct_diffs = [
        dict(model=name, contrast=k, mean_pp=v[0], lo_pp=v[1], hi_pp=v[2])
        for name, contrasts in effects.items()
        for k, v in contrasts.items()
    ]
    files.update(
        {
            "outcomes.csv": cells,
            "direct.csv": one_line,
            "item_counts.csv": items,
            "followup.csv": direct_diffs,
            "scoring_sensitivity.csv": sensitivity,
        }
    )
    print("Requests", sum(r["n"] for r in cells), "completion tokens", total)
    print(analyze.csv_text(sensitivity))
    print(analyze.csv_text(direct_diffs))
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        for name, rows in files.items():
            (args.export / name).write_text(analyze.csv_text(rows))
        version = dict(zip(("vllm", "transformers", "torch", "cuda", "gpu"), env, strict=True))
        (args.export / "environment.json").write_text(json.dumps(version, indent=2) + "\n")


if __name__ == "__main__":
    main()
