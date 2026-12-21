"""Answer-level detection and exact descriptive geometry. No changes to primary decisions."""

import argparse
import csv
import gzip
import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

from . import aggregate, analyze, geometry, public, rule, run

PAIRS = (*rule.RIVALS, *rule.SHAMS)
PARSERS = ("exact", "relaxed")
PATTERNS = tuple(product(range(4), repeat=4))
HEADER = ("left", "right", "family", "parser", "left0", "right0", "left1", "right1", "n")
FAMILIES = aggregate.FAMILIES["test"]
N = geometry.PER_BLOCK
RAW = "pairs.csv.gz"


def kernel(a, b, c, d):
    """Half the dot product of the two differences of one-hot vectors."""
    return ((a == c) - (a == d) - (b == c) + (b == d)) / 2


def limits(pattern):
    possibilities = (range(4) if label == 3 else [label] for label in pattern)
    values = [kernel(*p) for p in product(*possibilities)]
    return kernel(*pattern), min(values), max(values)


def paired_counts(a, b):
    """Count ordered four-choice outcomes across matched prompts within a template."""
    if (
        a.shape != (24, N, 2)
        or b.shape != a.shape
        or max(a.max(), b.max()) > 3
        or min(a.min(), b.min()) < 0
    ):
        raise ValueError("Invalid paired data")
    codes = np.ravel_multi_index((a[..., 0], b[..., 0], a[..., 1], b[..., 1]), (4,) * 4)
    return np.stack([np.bincount(s, minlength=256) for s in codes])


def export(folder, dest):
    public.validate_provenance(dest)
    expected = json.loads((dest / "provenance.json").read_text())["models"]
    names = sorted({m for pair in PAIRS for m in pair})
    responses = {}
    for name in names:
        if run.check(folder, name) != expected[name]:
            raise ValueError("Unexpected response archive")
        x = aggregate.read_model(folder, name)["test"]
        responses[name] = x[..., :2].reshape(24, N, 2, 2)
    with aggregate.csv_out(dest / RAW, HEADER) as out:
        for a, b in PAIRS:
            for decoder, parser in enumerate(PARSERS):
                cells = paired_counts(responses[a][..., decoder], responses[b][..., decoder])
                for i, counts in enumerate(cells):
                    for j in np.flatnonzero(counts):
                        out.writerow((a, b, FAMILIES[i], parser, *PATTERNS[j], counts[j]))


def read_pairs(dest):
    cells = {(a, b, p): np.zeros((24, 256), dtype=np.int64) for a, b in PAIRS for p in PARSERS}
    with gzip.open(dest / RAW, "rt", newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows)) != HEADER:
            raise ValueError("Unexpected pair schema")
        for a, b, fam, parser, u, v, x, y, count in rows:
            t = cells[a, b, parser]
            i = FAMILIES.index(fam)
            j = np.ravel_multi_index(tuple(map(int, [u, v, x, y])), (4,) * 4)
            if not 0 < int(count) <= N or t[i, j]:
                raise ValueError("Invalid count or duplicate pattern")
            t[i, j] = int(count)
    if any((v.sum(axis=1) != N).any() for v in cells.values()):
        raise ValueError("Incomplete pattern table")
    return cells


def validate(counts, matches, cells):
    values = np.array(PATTERNS)
    for (a, b, decoder), panel in cells.items():
        j = 1 if decoder == "exact" else 5
        for col, m in enumerate([a, b, a, b]):
            expected = counts[m, "test"][..., col // 2, j : j + 4].reshape(24, -1, 4).sum(axis=1)
            if not np.array_equal(panel @ np.eye(4, dtype=int)[values[:, col]], expected):
                raise ValueError("Choice marginals disagree")
        if a[:2] in rule.STAGES:
            continue
        for i, left in enumerate([a, b]):
            for k, right in enumerate([a, b]):
                pooled = sum(
                    matches[left, right, form, decoder][:, 0] for form in ("field", "trial")
                )
                observed = panel @ (values[:, i] == values[:, k + 2])
                if not np.allclose(observed, N * pooled / 2, atol=1e-9, rtol=0):
                    raise ValueError("Agreement counts disagree")


def distances(cells):
    lookup = np.array([limits(p) for p in PATTERNS])
    rows = []
    for a, b in PAIRS:
        main, worst, best = (cells[a, b, "exact"] @ lookup / N).T
        relaxed = cells[a, b, "relaxed"] @ lookup[:, 0] / N
        role = "sham" if (a, b) in rule.SHAMS else "target" if (a, b) in rule.TARGETS else "rival"
        rows.append(
            analyze.report(
                dict(
                    left=a,
                    right=b,
                    role=role,
                    **analyze.effect(main),
                    relaxed=relaxed.mean(),
                    relaxed_low=rule.paired(relaxed)[0],
                    relaxed_high=rule.paired(relaxed)[2],
                    invalid_min=worst.mean(),
                    invalid_max=best.mean(),
                    invalid_min_low=rule.paired(worst)[0],
                )
            )
        )
    return rows


def derive(dest):
    public.validate_provenance(dest)
    counts = public.counts(dest)
    cells = read_pairs(dest)
    validate(counts, public.matches(dest), cells)
    return distances(cells), {
        "plan": run.digest(run.plan()),
        "pairs_sha256": run.file_hash(dest / RAW),
        "features": rule.SIGNALS,
        "overlap": geometry.overlap(counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=aggregate.DEST)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", action="store_true", help="Read the original private archive")
    action.add_argument("--write", action="store_true", help="Write supplementary analysis")
    args = parser.parse_args()
    if args.export:
        export(run.RUNS / run.NAME, args.root)
        print("Exported", RAW)
        return
    rows, geo = derive(args.root)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with (folder / "distances.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        run.write_json(folder / "geometry.json", geo)
        for file in folder.iterdir():
            target = args.root / file.name
            if args.write:
                target.write_bytes(file.read_bytes())
            elif file.read_bytes() != target.read_bytes():
                raise ValueError("Stale " + file.name)
    print("Verified", len(rows), "symmetric distances and both overlap checks.")
    for key, tests in geo["overlap"].items():
        omitted = [v for k, v in tests.items() if k.startswith("omit_")]
        print(
            key,
            "overlap",
            bool(tests["all"]),
            "blocks",
            bool(tests["seed0"]),
            bool(tests["seed1"]),
            "omissions",
            sum(map(bool, omitted)),
            "/",
            len(omitted),
        )


if __name__ == "__main__":
    main()
