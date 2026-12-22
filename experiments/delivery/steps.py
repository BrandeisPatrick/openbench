"""Post hoc checks of which Opus update stands out. Uses only public case summaries."""

import argparse
from itertools import combinations

import numpy as np

from experiments.replication.aggregate import fmt
from experiments.shift import calibrate, measure, release
from experiments.shift import design as primary

from . import assess, design, timing

ORDER = "step_order.csv"
COMPARISONS = "step_comparisons.csv"
ORDER_FIELDS = ("measure", "first", "second", "n", "draws", "k", "mean", "low", "high")
STEP_FIELDS = ("panel", "measure", "statistic", "comparison", "n", "mean", "low", "high")
MEASURES = ("def128", "def256", "def512", "function", "closed_function")
EDGES = tuple(release.codes(k) for k in timing.EDGES)
REPLICATES = 500_000


def binary_distance(x, y):
    """50 times unbiased MMD² with the equality kernel, two draws per prompt."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim == 0 or x.shape[-1] != 2:
        raise ValueError("Need two draws per endpoint")
    if not (np.isin(x, (0, 1)).all() and np.isin(y, (0, 1)).all()):
        raise ValueError("Expected binary flags")
    # k(a,b) = 1 - a - b + 2ab. Linear terms cancel in the distance.
    return 100 * (x.prod(-1) + y.prod(-1) - 2 * x.mean(-1) * y.mean(-1))


def effects(matrix):
    """Shape is three adjacent steps by number of situations."""
    a, b, c = matrix
    return {
        "47_48": a,
        "48_5": b,
        "5_55": c,
        "middle_minus_earlier": b - a,
        "middle_minus_later": b - c,
        "middle_excess": b - (a + c) / 2,
    }


def step_rows(panel, parsed):
    n, draws = (96, 2) if panel == assess.A else (48, 1)
    weights = measure.weights(n)
    for key in MEASURES:
        groups = np.array(
            [
                [
                    parsed[v, i, s, b, 512, "standard"][key]
                    for i in range(n)
                    for s in range(2)
                    for b in range(draws)
                ]
                for v in design.VERSIONS
            ],
            dtype=float,
        ).reshape(4, n, 2, draws)
        stats = {"loss": -100 * np.diff(groups.mean((2, 3)), axis=0)}
        if draws == 2:
            stats["binary_mmd"] = binary_distance(groups[:-1], groups[1:]).mean(axis=2)
        for label, matrix in stats.items():
            values = effects(matrix)
            estimates = measure.bootstrap(np.column_stack(list(values.values())), weights)
            for edge, q in zip(values, estimates, strict=True):
                yield [panel, key, label, edge, n, *fmt(q)]


def resample(values, iterations=REPLICATES, block=2048):
    """Paired topic bootstrap in bounded memory, with about 417 draws per adjusted tail."""
    if values.ndim != 2 or len(values) != 96 or not np.isfinite(values).all():
        raise ValueError("Expected a finite table in topic order")
    rng = np.random.default_rng(primary.SEED)
    means = np.empty((iterations, values.shape[1]))
    for start in range(0, iterations, block):
        n = min(block, iterations - start)
        idx = rng.integers(24, size=(n, 4, 24))
        idx += np.arange(4)[None, :, None] * 24
        idx += np.arange(n)[:, None, None] * 96
        weights = np.bincount(idx.ravel(), minlength=n * 96).reshape(n, 96)
        means[start : start + n] = weights @ values / 96
    return means


def order_rows(parsed):
    """Compare every pair of steps within each of the three Figure 1 panels."""
    items = release.load_items(primary.OUT / release.NAMES[1])[release.MAIN]
    scores = timing.derive(parsed, items)
    names = ("j", "mmd_code", "function")
    keys = [(name, edge) for name in names for edge in EDGES]
    values = np.column_stack([scores["all96", *key] for key in keys])
    boot = resample(values)
    pairs = [(i, j) for i, j in combinations(range(len(keys)), 2) if keys[i][0] == keys[j][0]]
    k = len(pairs)
    for i, j in pairs:
        name, first = keys[i]
        second = keys[j][1]
        lo, hi = np.quantile(boot[:, i] - boot[:, j], [0.025 / k, 1 - 0.025 / k])
        contrast = np.mean(values[:, i] - values[:, j])
        yield [name, first, second, len(values), len(boot), k, *fmt([contrast, lo, hi])]


def check(write=False):
    panels = {k: assess.load(k, design.OUT) for k in (assess.A, assess.B)}
    rows = (q for name, data in panels.items() for q in step_rows(name, data))
    calibrate.save_csv(design.OUT / COMPARISONS, STEP_FIELDS, rows, write)
    calibrate.save_csv(design.OUT / ORDER, ORDER_FIELDS, order_rows(panels[assess.A]), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Refresh both tables without inference"
    )
    check(parser.parse_args().write)
    print("Verified paired release comparisons, signed losses and symmetric binary distances.")
