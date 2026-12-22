"""Sensitivity of observed rankings to a smaller set of questions and target samples."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import data, positions
from .projection import EPS, REFERENCES

B = 5000
SEED = 2026122218
KEEP = 25
DEPTH = 4
BLOCK = 50
PAIRS = ("dn_label", "dn_fixed", "dn_frozen", "fixed_label", "rerun_label")
PANELS = ("150", "1243")


def smallest(keys, k):
    if not 0 < k < keys.shape[-1]:
        raise ValueError("Need an available remainder")
    return np.argpartition(keys, k - 1, axis=-1)[..., :k]


def split(a, idx):
    """Select the target's four draws per question, then use the rest in the reference."""
    n = a.shape[-1]
    if a.shape[-2] != idx.shape[-2] or idx.shape[-1] != DEPTH or n <= DEPTH:
        raise ValueError("Incompatible sample positions")
    dn, other1, other2, rerun, fixed, frozen = (
        a[:, data.DIFFS.index(k)] for k in ("dn42", "dn43", "dn44", "rerun", "fixed", "frozen")
    )
    reference = (other1 + other2) / 2
    selected = np.take_along_axis(reference[None], idx[:, None], axis=-1)
    same = (reference.sum(-1)[None] - selected.sum(-1)) / (n - DEPTH)
    other = (same.sum(1, keepdims=True) - same) / 2
    target = np.stack((dn, dn - fixed, dn - frozen, fixed, rerun))
    y = np.take_along_axis(target[None], idx[:, None, None], axis=-1).mean(-1)
    return np.stack((same, other), axis=1), y


def moments(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    cov = np.einsum("brsi,bpsi->brps", x, y) / x.shape[-1]
    var = (x * x).mean(-1)
    return cov, var


def simulate(inputs, b=B):
    rng = np.random.default_rng(SEED)
    cov = np.zeros((2, b, 2, len(PAIRS), 3))
    var = np.zeros((2, b, 2, 3))
    for suite, (n, k) in data.SUITES.items():
        questions = smallest(rng.random((b, n)), KEEP)
        for start in range(0, b, BLOCK):
            count = min(BLOCK, b - start)
            span = slice(start, start + count)
            idx = smallest(rng.random((count, n, k)), DEPTH)
            x, y = split(inputs[16384, suite], idx)
            subset = questions[span, None, None, :]
            for j, (a, t) in enumerate(
                (
                    (
                        np.take_along_axis(x, subset, axis=-1),
                        np.take_along_axis(y, subset, axis=-1),
                    ),
                    (x, y),
                )
            ):
                c, v = moments(a, t)
                cov[j, span] += c / len(data.SUITES)
                var[j, span] += v / len(data.SUITES)
    if not np.isfinite(cov).all() or not np.all(var > 0):
        raise ValueError("Undefined subsample projection")
    return cov / np.sqrt(var[:, :, :, None, :])


def compare(x):
    """A strict rank is a descriptive statistic, separate from the original decision rule."""
    flags = x > EPS
    for j, pair in enumerate((*PAIRS, "above_all")):
        if j == len(PAIRS):
            good = np.all(flags[:, :3], axis=1)
            ties = np.any(np.abs(x[:, :3]) <= EPS, axis=1) & (x[:, :3].min(1) >= -EPS)
            numbers = [""] * 3
        else:
            good = flags[:, j]
            ties = np.abs(x[:, j]) <= EPS
            numbers = [
                round(float(y), 6) or 0.0
                for y in np.quantile(x[:, j], [0.5, 0.025, 0.975], method="linear")
            ]
        yield [
            pair,
            len(x),
            int(good.sum()),
            int(ties.sum()),
            round(100 * float(good.mean()), 4),
            *numbers,
        ]


def summarize(slopes):
    out = []
    for i, n in enumerate(PANELS):
        for j, ref in enumerate(REFERENCES):
            x = slopes[i, :, j]
            for g, size in enumerate((*data.SIZES, "pooled")):
                block = x[:, :, g] if size != "pooled" else x.mean(2)
                out.extend([n, ref, size, *r] for r in compare(block))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data.ROOT / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = summarize(simulate(positions.load(args.root)))
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(
        [
            "questions",
            "reference",
            "size",
            "comparison",
            "replicates",
            "positive",
            "ties",
            "percent",
            "median",
            "p025",
            "p975",
        ]
    )
    writer.writerows(rows)
    result = args.root / "subsamples.csv"
    output = text.getvalue().encode()
    if args.write:
        result.write_bytes(output)
    elif result.read_bytes() != output:
        raise ValueError("Different subsample scores")
    print("Verified", len(rows), "summaries from 5,000 paired subsets of published grades.")


if __name__ == "__main__":
    main()
