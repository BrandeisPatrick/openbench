"""Predictions for four reward rules under an assumed exponential tilt of common odds."""

from math import exp, isclose, log

import numpy as np

from .collect import encode
from .data import complete, panels, pct
from .selection import by_grade
from .transfer import binom

RULES = ("program", "ai", "after_failure", "pass_bonus")
STRATA = {
    "program_fails": ("01", "00"),
    "program_passes": ("11", "10"),
    "program_wins": ("10", "01"),
    "ai_fails": ("10", "00"),
    "ai_passes": ("11", "01"),
    "agree": ("11", "00"),
}


def rewards(grades):
    """Each candidate's grade is a two-character pair (M, J). Bonus size is one."""
    if len(grades) != 2 or set(grades) - {"0", "1"}:
        raise ValueError("Invalid candidate grade")
    m, j = map(int, grades)
    return (m, j, max(m, j), m + m * j)


def contrast(a, b):
    return tuple(x - y for x, y in zip(rewards(a), rewards(b), strict=True))


def conditional(base, gain):
    """Return switch probability, then winning direction given a switch."""
    if not 0 < base < 1:
        raise ValueError("Both choices must have support")
    tilted = base * exp(gain) / (1 - base + base * exp(gain))
    toward = (1 - base) * tilted
    away = base * (1 - tilted)
    return toward + away, toward / (toward + away)


def table():
    rows = []
    for source, raw in sorted(panels().items()):
        if source != "two" and not source.startswith("source/"):
            continue
        totals = by_grade(complete(raw))
        if not totals:
            continue
        for name, (a, b) in STRATA.items():
            rows.append((source, name, a, b, totals[tuple(sorted((a, b)))], *contrast(a, b)))
    return encode(("panel", "stratum", "first", "second", "pairs", *RULES), rows)


def identification(n, p):
    """Exact equal-prior accuracies. No trained policies or fitting."""
    if n < 1 or not 0.5 <= p <= 1:
        raise ValueError("Invalid design")
    matrix = np.array([contrast(*STRATA[k]) for k in ("program_fails", "program_passes")])
    if set(map(tuple, matrix.T)) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
        raise ValueError("Aliased rules")
    pmf = np.array([binom(n, 0.5), binom(n, p)])
    # At each observed count pair, choose a most likely rule. Prior is uniform.
    a, b = pmf[matrix]
    best = float(np.max(a[:, :, None] * b[:, None, :], axis=0).sum() / 4)
    independent = (pmf.max(axis=0).sum() / 2) ** 2
    if not isclose(independent, best, abs_tol=1e-10):
        raise ValueError("Joint calculation failed")
    # The same number of switches, all in one stratum. Two pairs of rules coincide.
    one = np.maximum(binom(2 * n, p), binom(2 * n, 0.5)).sum() / 4
    # Opposite rankings. Program and bonus coincide, fallback ties, AI prefers the other.
    opposite = (
        np.maximum.reduce([binom(2 * n, p), binom(2 * n, 0.5), binom(2 * n, 1 - p)]).sum() / 4
    )
    return best, one, opposite


def reports():
    rates = []
    budget = []
    for p in (0.5, 0.55, 0.6, 0.75, 1.0):
        for n in (1, 4, 12, 24, 48, 96, 192):
            v = identification(n, p)
            rates.append((p, n, 2 * n, *map(pct, v)))
        if p == 1:
            continue
        for base in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
            prob, conditional_p = conditional(base, log(p / (1 - p)))
            if not isclose(p, conditional_p, abs_tol=1e-10):
                raise ValueError("Odds ratio failed")
            budget.append((p, base, pct(prob), pct(conditional_p), f"{2 / prob:.6f}"))
    return {
        "rewards.csv": table(),
        "switches.csv": encode(
            ("conditional_p", "per_group", "switches", "both_strata", "one_stratum", "opposite"),
            rates,
        ),
        "yield.csv": encode(
            ("conditional_p", "baseline", "switch_pct", "toward_pct", "calls_per_switch"), budget
        ),
    }
