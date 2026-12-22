"""Verify the locked factorial study and exploratory small-count and panel checks."""

import argparse
from collections import Counter

import numpy as np

from experiments.replication import aggregate as ag
from experiments.shift import calibrate, measure
from experiments.shift import design as primary

from . import assess
from . import design as d

FLAGS = ("function", "closed_function", "fence_pair", "starts_fence", "def128", "cap")
CHECKS = "comparison_panels.csv"
EXACT = "paired_counts.csv"


def paired_tail(doubled):
    """Exact sign-flip sensitivity for observed half-step differences under symmetry."""
    values = np.asarray(doubled)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values != np.rint(values)):
        raise ValueError("Integer differences required")
    counts = Counter({0: 1})
    for delta in np.abs(values.astype(int)).tolist():
        if delta:
            new = Counter()
            for total, n in counts.items():
                new[total + delta] += n
                new[total - delta] += n
            counts = new
    observed = abs(sum(values))
    return sum(n for k, n in counts.items() if abs(k) >= observed) / sum(counts.values())


def by_item(data, name, a, b, condition=(512, "standard"), first_only=False):
    n, p = condition
    groups = {}
    for (m, i, s, r, cap, arm), row in data.items():
        if m in (a, b) and cap == n and p == arm and (r == 0 or not first_only):
            key = m, i
            groups.setdefault(key, []).append((s, r, row[name]))
    size = 48 if len(data) == 1536 else 96

    def mean(v, i):
        obs = groups[v, i]
        if len(obs) not in (2, 4) or len({x[:2] for x in obs}) != len(obs):
            raise ValueError("Wrong observations")
        return sum(x[2] for x in obs) / len(obs)

    return np.array([mean(a, i) - mean(b, i) for i in range(size)])


def diagnostics(first, second):
    w = {n: measure.weights(n) for n in (24, 48, 96)}
    # Independent streams for resampling the two problem sets.
    rng = np.random.default_rng(22122028)
    idx = rng.integers(12, size=(20000, 4, 12)) + np.arange(4)[None, :, None] * 12
    pos = [k for k, q in enumerate(primary.layout()) if q[:2] == (0, 3)]
    if len(pos) != 24:
        raise ValueError("Incorrect position sample")
    for name in FLAGS:
        original = 100 * by_item(first, name, "48", "5")
        single = 100 * by_item(first, name, "48", "5", first_only=True)
        hold = 100 * by_item(second, name, "48", "5")
        for panel, v in (
            ("discovery", original),
            ("draw1", single),
            ("position_and_draw1", single[pos]),
            ("heldout", hold),
        ):
            stats = measure.bootstrap(v[:, None], w[len(v)])[0]
            yield [name, panel, len(v), *ag.fmt(stats)]
        dist = w[96] @ original - hold[idx].mean(axis=(1, 2))
        ci = np.quantile(dist, [0.025, 0.975])
        yield [name, "discovery_minus_heldout", 144, *ag.fmt([original.mean() - hold.mean(), *ci])]


def paired_rows(data):
    for name in FLAGS:
        tests = {}
        for label, condition in zip(
            ("initial", "first", "limit", "both"), d.CONDITIONS, strict=True
        ):
            tests[label] = by_item(data, name, "48", "5", condition)
        for intervention in ("first", "limit"):
            tests[intervention + "_reduction"] = tests["initial"] - tests[intervention]
        for label, vals in tests.items():
            yield [
                name,
                label,
                int((vals > 0).sum()),
                int((vals == 0).sum()),
                int((vals < 0).sum()),
                *ag.fmt([vals.mean() * 100, paired_tail(2 * vals)]),
            ]


def check(write=False):
    status = assess.check(assess.B)
    a, b = (assess.load(x, d.OUT) for x in (assess.A, assess.B))
    q = by_item(b, "function", "48", "5")
    if abs(q.mean() * 100 - status["function"]["initial"][0]) > 1e-10:
        raise ValueError("Initial contrast changed")
    calibrate.save_csv(
        d.OUT / CHECKS, ("measure", "panel", "n", "mean", "low", "high"), diagnostics(a, b), write
    )
    calibrate.save_csv(
        d.OUT / EXACT,
        ("measure", "test", "positive", "zero", "negative", "mean", "two_sided_symmetry_p"),
        paired_rows(b),
        write,
    )
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the two diagnostic tables only")
    print(
        "Checked the 48-problem factorial study and diagnostics.", check(parser.parse_args().write)
    )
