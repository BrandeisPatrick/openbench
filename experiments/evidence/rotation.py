"""Exploratory decomposition of paired distances across the three answer rotations."""

import argparse
import csv
import gzip
import json
import tempfile
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from . import aggregate, analyze, public, rule, run
from .sensitivity import FAMILIES, PAIRS, PARSERS, PATTERNS, kernel, read_pairs, validate

FILE = "rotations.csv.gz"
HEADER = ("left", "right", "family", "parser", "left0", "right0", "left1", "right1", "n")
HIST = {"".join(map(str, p)): p for p in product(range(4), repeat=4) if sum(p) == 3}
N = 192  # Per template, after averaging over the three rotations


def histograms(choices):
    if choices.shape != rule.shape("test") or not np.isin(choices, range(4)).all():
        raise ValueError("Incomplete short panel")
    totals = np.eye(4, dtype=int)[choices].sum(axis=-3)
    labels = totals.reshape(24, N, 2, 4) @ [1000, 100, 10, 1]
    return np.char.zfill(labels.astype(str), 4)


def export(folder, dest):
    public.validate_provenance(dest)
    expected = json.loads((dest / "provenance.json").read_text())["models"]
    names = sorted({m for pair in PAIRS for m in pair})
    values = {}
    for m in names:
        if run.check(folder, m) != expected[m]:
            raise ValueError("Unexpected response archive")
        x = aggregate.read_model(folder, m)["test"]
        for i, parser in enumerate(PARSERS):
            values[m, parser] = histograms(x[..., i])
    with aggregate.csv_out(dest / FILE, HEADER) as writer:
        for a, b in PAIRS:
            for parser in PARSERS:
                left, right = values[a, parser], values[b, parser]
                for i, fam in enumerate(FAMILIES):
                    rows = zip(
                        left[i, :, 0], right[i, :, 0], left[i, :, 1], right[i, :, 1], strict=True
                    )
                    for pattern, n in sorted(Counter(rows).items()):
                        writer.writerow([a, b, fam, parser, *pattern, n])


@cache
def recodings(label):
    """All invalids in one group can be assigned to a single vertex for an extremum."""
    base = np.array(HIST[label], dtype=np.int64)
    if base[3] == 0:
        return base[None, :]
    k = base[3]
    base[3] = 0
    return base + k * np.eye(4, dtype=np.int64)


@cache
def possibilities(a, b):
    return (recodings(a)[:, None, :] - recodings(b)[None, :, :]).reshape(-1, 4)


@cache
def scaled(a, b, c, d):
    """Signed cross-products of four count vectors. Divide by 2 * 3**2 after pooling."""
    v = possibilities(a, b) @ possibilities(c, d).T
    # The final vertex always retains invalid answers as invalid.
    return int(v[-1, -1]), int(v.min()), int(v.max())


def read_histograms(dest, counts):
    marginals = {(a, b, p): np.zeros((24, 4, 4), dtype=np.int64) for a, b in PAIRS for p in PARSERS}
    sums = {k: np.zeros((24, 3), dtype=np.int64) for k in marginals}
    seen = set()
    with gzip.open(dest / FILE, "rt", newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        if tuple(next(rows)) != HEADER:
            raise ValueError("Unexpected rotation schema")
        for a, b, family, parser, u, v, x, y, count in rows:
            row = (a, b, family, parser, u, v, x, y)
            if row in seen or not 0 < int(count) <= N:
                raise ValueError("Duplicate or invalid rotation count")
            seen.add(row)
            k, i = (a, b, parser), FAMILIES.index(family)
            marginals[k][i] += int(count) * np.array([HIST[z] for z in (u, v, x, y)])
            sums[k][i] += int(count) * np.array(scaled(u, v, x, y))
    for (a, b, parser), cells in marginals.items():
        j = 1 if parser == "exact" else 5
        for col, m in enumerate((a, b, a, b)):
            expected = counts[m, "test"][..., col // 2, j : j + 4].reshape(24, -1, 4).sum(axis=1)
            if not np.array_equal(cells[:, col], expected):
                raise ValueError("Marginals disagree")
    return {k: v / (18 * N) for k, v in sums.items()}


def derive(dest):
    public.validate_provenance(dest)
    counts = public.counts(dest)
    paired = read_pairs(dest)
    validate(counts, public.matches(dest), paired)
    rotated = read_histograms(dest, counts)
    rows = []
    score = np.array([kernel(*p) for p in PATTERNS])
    for a, b in PAIRS:
        distance = paired[a, b, "exact"] @ score / (3 * N)
        main, worst, best = rotated[a, b, "exact"].T
        order = analyze.effect(distance - main)
        relaxed = analyze.effect(rotated[a, b, "relaxed"][:, 0])
        rows.append(
            analyze.report(
                dict(
                    left=a,
                    right=b,
                    original=distance.mean(),
                    **analyze.effect(main),
                    order=order["mean"],
                    order_low=order["low"],
                    order_high=order["high"],
                    relaxed=relaxed["mean"],
                    relaxed_low=relaxed["low"],
                    relaxed_high=relaxed["high"],
                    invalid_min=worst.mean(),
                    invalid_max=best.mean(),
                    invalid_min_low=rule.paired(worst)[0],
                )
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=aggregate.DEST)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", action="store_true", help="Read the original private archive")
    action.add_argument("--write", action="store_true", help="Write exploratory estimates")
    args = parser.parse_args()
    if args.export:
        export(run.RUNS / run.NAME, args.root)
        print("Exported", FILE)
        return
    rows = derive(args.root)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with (folder / "rotation.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        run.write_json(
            folder / "rotation_inputs.json",
            {k: run.file_hash(args.root / k) for k in (FILE, "pairs.csv.gz", "provenance.json")},
        )
        for file in folder.iterdir():
            target = args.root / file.name
            if args.write:
                target.write_bytes(file.read_bytes())
            elif file.read_bytes() != target.read_bytes():
                raise ValueError("Stale " + file.name)
    print("Verified", len(rows), "answer-order decompositions.")


if __name__ == "__main__":
    main()
