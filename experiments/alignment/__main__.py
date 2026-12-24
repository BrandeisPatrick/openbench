"""Recompute signed comparisons from archived per-problem measurements, offline."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.shift import design as d
from experiments.shift import measure as m

from . import data as db
from . import identify

K = len(db.EDGES) * len(db.TYPES)
PERMUTATIONS = 20_000
SEED = 24122026


def variants(c):
    main = sum(c[k] for k in db.SIZES) / 3
    result = {
        "original": main,
        "masked": c["masked"],
        "paired": c["masked"] - main,
        "first64": c["first64"],
        "no_prefix": (c["literal"] + c["shape"]) / 2,
        "same": c["same"],
        "first": c["first"],
        "last": c["last"],
    }
    for size in db.SIZES:
        result["without_" + size] = sum(c[s] for s in db.SIZES if s != size) / 2
    return result


def interval(values, w, k):
    a = values.reshape(len(values), -1)
    return m.bootstrap(a, w, k).reshape(*values.shape[1:], 3)


def numbers(values):
    return tuple(f"{float(v):.8f}" for v in values)


def bounds(values, w, k):
    report = interval(values, w, k)
    for (i, name), (j, edge) in zipgrid():
        yield (name, edge, *numbers(report[i, j]))


def zipgrid():
    for i, name in enumerate(db.TYPES):
        for j, edge in enumerate(db.EDGES):
            yield (i, name), (j, edge)


def gaps(scores, w):
    """Post hoc, compare the scores directly on the very same resampled cases."""
    variants_by_name = variants(scores)

    def samples(a):
        return (w @ a.reshape(len(a), -1)).reshape(-1, 3, 5)

    for view in ("original", "masked", "cosine"):
        raw = variants_by_name["original" if view == "cosine" else view]
        mean = raw.mean(0)
        sims = samples(raw)
        if view == "cosine":
            x, y = scores["energy_open"], scores["energy_opus"]
            mean = mean / np.sqrt(x.mean(0) * y.mean(0))
            sims = sims / np.sqrt(samples(x) * samples(y))
        for a, b in combinations(range(len(db.TYPES)), 2):
            delta = sims[:, a] - sims[:, b]
            low, high = np.quantile(delta, [0.025 / K, 1 - 0.025 / K], axis=0)
            for j, edge in enumerate(db.EDGES):
                left, right = mean[a, j], mean[b, j]
                yield (
                    view,
                    edge,
                    db.TYPES[a],
                    db.TYPES[b],
                    *numbers((left, right, left - right, low[j], high[j])),
                )


def matching(total, partners):
    """Compare matching cases with all five other cases in each six-case stratum."""
    blocks = db.groups()
    observed = total.mean(0)
    mismatched = (partners.sum(axis=-1) - total).mean(0) / 5
    center = partners.mean((0, 3))
    seed = np.random.default_rng(SEED)
    generated = np.zeros((PERMUTATIONS, 3, 5))
    for block in blocks:
        perm = seed.random((PERMUTATIONS, 6)).argsort(1)
        cell = partners[block].transpose(0, 3, 1, 2)
        generated += cell[np.arange(6), perm].sum(1) / len(total)
    extremes = (np.abs(generated - center) >= np.abs(observed - center)).sum(0)
    p = (1 + extremes) / (1 + PERMUTATIONS)
    for (i, name), (j, edge) in zipgrid():
        x, y, q = observed[i, j], mismatched[i, j], p[i, j]
        yield (name, edge, *numbers((x, y, x - y, q, min(1, K * q))))


def placement(total):
    """Sensitivity to preserving the four instruction placement pairs within topic."""
    cells = db.groups()
    n, size = cells.shape
    rng = np.random.default_rng(d.SEED)
    rows = rng.integers(size, size=(d.N_BOOT, n, size))
    draws = cells[np.arange(n)[None, :, None], rows].reshape(d.N_BOOT, n * size)
    weights = np.zeros((d.N_BOOT, len(total)), dtype=np.int32)
    np.add.at(weights, (np.arange(d.N_BOOT)[:, None], draws), 1)
    report = interval(total, weights / len(total), K)
    for (i, name), (j, edge) in zipgrid():
        mean, lo, hi = report[i, j]
        # The empirical variance within each small stratum uses n rather than n-1.
        scale = np.sqrt(size / (size - 1))
        yield (
            name,
            edge,
            *numbers([mean, lo, hi, mean + scale * (lo - mean), mean + scale * (hi - mean)]),
        )


def headings(counts):
    """Count responses that start with a Markdown heading on the coding task only."""
    tests = []
    for i, name in enumerate(db.TYPES):
        a, b = db.PAIRS[i]
        for k, size in enumerate(db.SIZES):
            tests.append((name, size, counts[:, 5 * k + a], counts[:, 5 * k + b], 8))
        tests.append((name, "pool", counts[:, a:15:5].sum(1), counts[:, b:15:5].sum(1), 24))
    for i, label in enumerate(db.EDGES):
        tests.append((label, "opus", counts[:, 15 + i], counts[:, 16 + i], 4))
    for name, size, a, b, draws in tests:
        n = len(a) * draws
        yield (
            name,
            size,
            n,
            a.sum(),
            b.sum(),
            *numbers(100 * np.array([a.sum(), b.sum(), (b - a).sum()]) / n),
        )


def compute(source=db.OUT):
    scores, partners, checks, counts = db.load(source)
    w = m.weights(96)
    results = {}

    def add(file, columns, rows):
        results[file + ".csv"] = db.encode(columns.split(), rows)

    held = db.heldout(source, checks)
    add("identification", " ".join(identify.COLUMNS), identify.screening(held, scores, w))
    add("joint", "target change screen comparison mean low high", identify.joint(held, w))
    add(
        "rule_sensitivity",
        "view family target change screen comparison mean low high",
        identify.alternative_rules(held, scores, w),
    )
    estimates = []
    for key, value in variants(scores).items():
        for row in bounds(value, w, K):
            estimates.append((key, *row))
    add("intervals", "view contrast edge mean low high", estimates)
    main = variants(scores)["original"]
    add("placement", "contrast edge mean low high scaled_low scaled_high", placement(main))
    add("gaps", "view edge left right left_score right_score difference low high", gaps(scores, w))
    add("pairing", "contrast edge matched other difference tail adjusted", matching(main, partners))
    add(
        "rates", "contrast size n before after before_pct after_pct difference_pp", headings(counts)
    )
    rows = []
    for (i, name), (j, edge) in zipgrid():
        terms = [scores[k][:, i, j].mean() for k in db.FIELDS[:9]]
        norm = np.sqrt(
            scores["energy_open"][:, i, j].mean() * scores["energy_opus"][:, i, j].mean()
        )
        omitted = m.omitted(main[:, i, j])
        scale = main[:, i, j].mean() / norm
        rows.append((name, edge, *numbers((*terms, scale, omitted.min(), omitted.max()))))
    add(
        "components", "contrast edge " + " ".join(db.FIELDS[:9]) + " cosine omit_min omit_max", rows
    )
    # The control intervals are pointwise. The subset uses exactly six cases per topic.
    controls = []
    for name, vals in zip(db.CHECKS[:11], m.bootstrap(checks[:, :11], w), strict=True):
        controls.append((name, 96, *numbers(vals)))
    subset = list(d.selected("48d"))
    for label, value in [("adaptive", main[subset, :, 3]), ("disabled", checks[subset, 11:])]:
        for name, vals in zip(db.TYPES, m.bootstrap(value, m.weights(24)), strict=True):
            controls.append((label + "_" + name, 24, *numbers(vals)))
    add("controls", "comparison n mean low high", controls)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Write the derived tables in an empty directory"
    )
    parser.add_argument("--inputs", type=Path, default=db.OUT, help="Alternative archive to verify")
    args = parser.parse_args()
    files = compute(args.inputs)
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        if any(args.export.iterdir()):
            raise ValueError("Use an empty destination")
    for name, content in files.items():
        if args.export:
            (args.export / name).write_bytes(content)
        elif (db.OUT / name).read_bytes() != content:
            raise ValueError("Different numbers in " + name)
    print("Exported" if args.export else "Verified", len(files), "tables of cross-family changes")


if __name__ == "__main__":
    main()
