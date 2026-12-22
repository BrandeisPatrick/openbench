"""Supplementary transfer on the shared rewrite prompts. No specialist samples enter the score."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.evidence.routing import aggregate as old
from experiments.evidence.routing import features
from experiments.evidence.routing import run as old_run

from . import aggregate as ag
from . import analysis as stats
from . import design as d
from . import run
from .design import core

SOURCES = ("q4", "q8", "sm")
SOURCE_MODELS = tuple(f"{s}_{r}" for s in SOURCES for r in ("mopd", "merge"))
STUDENTS = ("label80", "norm80")
ROLES = (*STUDENTS, *d.BASELINES)
TARGETS = tuple(f"{s}_{r}" for s in d.SIZES for r in ROLES)
COMPARISONS = (
    *((a, b) for a in STUDENTS for b in d.BASELINES),
    ("mean", "base"),
    ("sum", "base"),
    ("sum", "mean"),
)
DATA = "transfer_scores.csv"
INFO = "transfer_inputs.json"
OUTPUT = "transfer.csv"
HEADER = ("model", "case", "form", *SOURCES)
TOP = d.ROOT / "transfer.md"


def lineage(root):
    """Trace each source and target score back to the two original numerical releases."""
    source = json.loads((old.OUT / "provenance.json").read_text())
    target = json.loads((root / ag.META).read_text())
    if (
        source["plan"] != core.digest(d.original.plan())
        or target["plan"] != core.digest(d.plan())
        or d.prompts("repeat") != d.original.prompts("test")
    ):
        raise ValueError("Different prompts or schedule")
    return {
        "source": {m: source["models"][m]["sha256"] for m in SOURCE_MODELS},
        "target": {m: target["members"][m]["sha256"] for m in TARGETS},
        "plan": core.file_hash(TOP),
        "analysis": core.file_hash(Path(__file__)),
        "shared_prompts": 96,
        "openings_reused": 8064,
    }


def projection(candidate, student, merge):
    """One prompt. Each vector is an average of four independent draws."""
    a = ag.kernel(candidate, student)
    b = ag.kernel(candidate, merge)
    return sum(x - y for x, y in zip(a, b, strict=True)) / 3


def export(root, source, target):
    inputs = {}
    for m in SOURCE_MODELS:
        inputs[m] = old_run.check(source, m)["sha256"]
    for m in TARGETS:
        inputs[m] = run.check(target, m)["sha256"]
    meta = lineage(root)
    if inputs != meta["source"] | meta["target"]:
        raise ValueError("Mismatched source or target openings")
    earlier = {m: old.raw(source, m)[0]["test"][:, 2] for m in SOURCE_MODELS}
    current = {m: ag.raw_records(target, m)[0]["repeat"][:, 2] for m in TARGETS}
    scores = np.empty((len(TARGETS), 48, 2, len(SOURCES)))
    for i, w in np.ndindex(48, 2):
        refs = {m: ag.means(x[i, w])[0] for m, x in earlier.items()}
        for j, m in enumerate(TARGETS):
            query = ag.means(current[m][i, w])[0]
            scores[j, i, w] = [
                projection(query, refs[s + "_mopd"], refs[s + "_merge"]) for s in SOURCES
            ]
        features.features.cache_clear()
    data = (
        [m, i, w, *ag.fmt(scores[j, i, w])]
        for j, m in enumerate(TARGETS)
        for i, w in np.ndindex(48, 2)
    )
    old.plain(root / DATA, HEADER, data)
    core.write_json(root / INFO, dict(**meta, scores=core.file_hash(root / DATA)))


def load(root):
    if json.loads((root / INFO).read_text()) != dict(
        **lineage(root), scores=core.file_hash(root / DATA)
    ):
        raise ValueError("Transfer metadata differ")
    data = {m: np.full((48, 2, 3), np.nan) for m in TARGETS}
    with (root / DATA).open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != list(HEADER):
            raise ValueError("Unexpected header")
        for m, i, w, *values in reader:
            if m not in data or not 0 <= int(i) < 48 or w not in ("0", "1") or len(values) != 3:
                raise ValueError("Unexpected transfer item")
            x = data[m][int(i), int(w)]
            if not np.isnan(x).all():
                raise ValueError("Duplicate transfer item")
            x[:] = np.array(values, float)
            if not np.all(np.abs(x) <= 1):
                raise ValueError("Invalid kernel difference")
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Missing transfer item")
    return data


def summarize(x):
    """Axes are target size, situation, wording, then source group."""
    if x.shape != (3, 48, 2, 3) or not np.isfinite(x).all():
        raise ValueError("Transfer grid does not match the design")
    by_source = 100 * x.mean((0, 1, 2))
    scores = 100 * (x[..., 0] + x[..., 1] + 2 * x[..., 2]) / 4
    by_size = scores.mean((1, 2))
    by_word = scores.mean((0, 1))
    items = scores.mean((0, 2))
    draws = np.sort(stats.weights(48) @ items)
    lo, hi, adjusted_lo, adjusted_hi = draws[[499, 19499, 82, 19916]]
    flag = min(adjusted_lo, *by_size, *by_word) > stats.EPS
    return stats.numeric(
        dict(
            gap=items.mean(),
            low=lo,
            high=hi,
            adjusted_low=adjusted_lo,
            adjusted_high=adjusted_hi,
            q2=by_size[0],
            q4=by_size[1],
            q9=by_size[2],
            first=by_word[0],
            last=by_word[1],
            qwen3=by_source[:2].mean(),
            smol=by_source[2],
            flag=flag,
        )
    )


def compute(data):
    result = []
    for a, b in COMPARISONS:
        x = np.stack([data[g + "_" + a] - data[g + "_" + b] for g in d.SIZES])
        result.append(dict(left=a, right=b, **summarize(x)))
    return result


def verify(root, write=False):
    rows = compute(load(root))
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = text.getvalue().encode()
    if write:
        (root / OUTPUT).write_bytes(content)
    elif (root / OUTPUT).read_bytes() != content:
        raise ValueError("Transfer table differs")
    flags = [sum(x["flag"] for x in block) for block in (rows[:6], rows[6:])]
    print(
        "Verified 96 prompts, 8,064 reused openings. "
        f"Flagged {flags[0]}/6 student and {flags[1]}/3 control comparisons."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", action="store_true", help="Read local generations to build the input table"
    )
    p.add_argument(
        "--write", action="store_true", help="Write rather than compare the numerical results"
    )
    p.add_argument("--root", type=Path, default=ag.OUT)
    p.add_argument("--source", type=Path, default=core.RUNS / d.original.NAME)
    p.add_argument("--target", type=Path, default=run.RAW)
    args = p.parse_args()
    if args.export:
        export(args.root, args.source, args.target)
    verify(args.root, args.write)


if __name__ == "__main__":
    main()
