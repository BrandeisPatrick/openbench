"""Post hoc checks of covariance between published grades at matching draw positions."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from . import data as d
from . import projection as p
from .sensitivity import differences

POSITION = "position_differences.csv.gz"
INFO = "position_inputs.json"
HEADER = (*d.HEADER[:4], "sample", *d.DIFFS)


def export(source, root):
    # Verify authors, question hashes, model revisions and the paired counts first.
    d.read_source(source)
    raw = {}
    for c in d.CAPS:
        for s in d.SUITES:
            for size in d.SIZES:
                for m in d.model_names(size).values():
                    file = source / "reproduce/data/scores" / s / f"cap{c}" / (m + ".jsonl")
                    samples = {
                        (r["id"], r["input_sha256"]): r["correct"]
                        for r in map(json.loads, file.read_text().splitlines())
                    }
                    raw[m, s, c] = np.array(
                        [list(samples[k]) for k in sorted(samples)], dtype=np.int16
                    )
    with (
        (root / POSITION).open("wb") as file,
        gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
    ):
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(HEADER)
        for c, s, g, i, *columns in d.derive(raw):
            for j in range(d.SUITES[s][1]):
                out.writerow(
                    [c, s, g, i, j, *(a[j] if isinstance(a, np.ndarray) else "" for a in columns)]
                )
    (root / INFO).write_text(json.dumps(metadata(root), indent=2, sort_keys=True) + "\n")


def metadata(root):
    return dict(
        differences=d.digest(root / POSITION),
        original=d.digest(root / d.INFO),
        source=d.URL,
        license="CC BY 4.0, DN-MOPD authors (2026), paired changes by position",
    )


def load(root):
    collapsed = d.load(root)
    if metadata(root) != json.loads((root / INFO).read_text()):
        raise ValueError("Mismatched position analysis")
    out = {
        (c, s): np.full((3, len(d.DIFFS), n, k), np.nan)
        for c in d.CAPS
        for s, (n, k) in d.SUITES.items()
    }
    with gzip.open(root / POSITION, "rt", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != list(HEADER):
            raise ValueError("Unexpected column names")
        for c, s, g, i, j, *vals in reader:
            n, k = d.SUITES[s]
            h = d.SIZES.index(g)
            a = len(d.DIFFS) - 2 * int(h == 2)
            if (
                not 0 <= int(i) < n
                or not 0 <= int(j) < k
                or len(vals) != len(d.DIFFS)
                or any(v not in ("-1", "0", "1") for v in vals[:a])
                or any(vals[a:])
            ):
                raise ValueError("Invalid positional difference")
            row = out[int(c), s][h, :a, int(i), int(j)]
            if not np.isnan(row).all():
                raise ValueError("Duplicate sample")
            row[:] = 100 * np.array(vals[:a], dtype=int)
    for key, values in out.items():
        if not np.allclose(values.mean(-1), collapsed[key], atol=1e-10, rtol=0, equal_nan=True):
            raise ValueError("Positional differences do not reproduce paired counts")
    return out


def restricted(x, y, w):
    """For each suite, center every draw column and exclude equal-position products."""
    if x.shape != y.shape or x.ndim != 3 or x.shape[2] < 2:
        raise ValueError("Need equal numbers of ordered grades")
    k = x.shape[2]
    all_cov, var_x = p.moments(x.mean(2), y.mean(2), w)
    u = y.mean(2)
    var_y = np.var(u, axis=1)
    matched = w @ np.mean(x * y, axis=2).T
    for j in range(len(x)):
        matched[:, j] -= np.einsum("ij,ij->i", w @ x[j], w @ y[j]) / k
    return all_cov, (k * all_cov - matched) / (k - 1), var_x, var_y


def analyze(inputs, cap):
    rng = np.random.default_rng(p.SEED)
    moments = []
    for s, (n, _) in d.SUITES.items():
        x, y = map(np.stack, zip(*(p.pair(inputs[cap, s], case) for case in p.CASES), strict=True))
        moments.append(restricted(x, y, p.sample_weights(rng, n, p.REPLICATES)))
    original, other, v, vy = (np.mean(u, axis=0) for u in zip(*moments, strict=True))
    if not np.all(v > 0) or not np.all(vy > 0):
        raise ValueError("Degenerate variance")
    scale = np.sqrt(v)
    return original / scale, other / scale, original[0] ** 2 / (v[0] * vy)


def describe(row):
    lo, hi = np.sort(row[1:])[[499, 19499]]
    return {"estimate": row[0], "low": lo, "high": hi}


def paired(r, s, original, off, rsq=""):
    return dict(
        contrast=r,
        size=s,
        original=original[0],
        r2_percent=rsq,
        **describe(off),
        **{"drop_" + k: v for k, v in describe(original - off).items()},
    )


def compute(inputs):
    rows = []
    for cap in d.CAPS:
        original, off, rsq = analyze(inputs, cap)
        for side in p.REFERENCES:
            for change in p.CHANGES:
                js = [
                    j for j, q in enumerate(p.CASES) if (q.reference, q.contrast) == (side, change)
                ]
                for j in js:
                    values = paired(
                        change, p.CASES[j].size, original[:, j], off[:, j], 100 * rsq[j]
                    )
                    rows.append(dict(cap=cap, reference=side, **values))
                values = paired(change, "pooled", original[:, js].mean(1), off[:, js].mean(1))
                rows.append(dict(cap=cap, reference=side, **values))
        before, after = differences(original), differences(off)
        for change in before:
            values = paired(change, "pooled", before[change], after[change])
            rows.append(dict(cap=cap, reference="paired", **values))
    return [
        {k: (round(float(v), 7) or 0.0) if isinstance(v, np.floating) else v for k, v in r.items()}
        for r in rows
    ]


def verify(root, write):
    rows = compute(load(root))
    with (root / "projections.csv").open(newline="") as f:
        main = {
            (r["cap"], r["reference"], r["contrast"], r["size"]): float(r["estimate"])
            for r in csv.DictReader(f)
        }
    with (root / "sensitivity.csv").open(newline="") as f:
        extra = {
            (r["cap"], "paired", r["comparison"], "pooled"): float(r["estimate"])
            for r in csv.DictReader(f)
        }
    checks = main | extra
    for r in rows:
        key = tuple(str(r[k]) for k in ("cap", "reference", "contrast", "size"))
        if abs(checks.pop(key) - r["original"]) > 1.1e-7:
            raise ValueError("Original estimate changed")
    if checks:
        raise ValueError("Missing estimate")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = root / "positions.csv"
    raw = buf.getvalue().encode()
    if write:
        target.write_bytes(raw)
    elif raw != target.read_bytes():
        raise ValueError("Position diagnostic changed")
    print("Checked", len(rows), "slopes and contrasts against the full and restricted pairings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.ROOT / "results")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.source:
        if not args.write:
            parser.error("Explicit --write required to rebuild position counts")
        export(args.source, args.root)
    verify(args.root, args.write)


if __name__ == "__main__":
    main()
