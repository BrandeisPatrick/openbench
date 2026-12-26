"""Exact probability model for best-of-two selection on fixed pools, evaluated in binary64."""

import math
from fractions import Fraction
from functools import cache

import numpy as np

from .conditional import ALPHA

REWARDS = {
    "unchanged": (0, 0, 0, 0),
    "program": (0, 0, 1, 1),
    "judge": (0, 1, 0, 1),
    "rescue": (0, 1, 1, 1),
    "bonus": (0, 0, 1, 2),
    "additive": (0, 1, 1, 2),
}


PRIMARY = ("unchanged", "program", "judge", "rescue", "bonus")


def policies(hist, rule, candidates=2):
    """Uniform draws before, highest reward of iid draws with fair ties after."""
    if candidates not in (2, 3):
        raise ValueError("Only two or three candidates are specified")
    r = REWARDS[rule]
    p = tuple(Fraction(x, sum(hist)) for x in hist)

    def selected(i):
        if not p[i]:
            return Fraction(0)
        below = sum(p[j] for j in range(4) if r[j] < r[i])
        tie = sum(p[j] for j in range(4) if r[j] == r[i])
        return p[i] * ((below + tie) ** candidates - below**candidates) / tie

    return p, tuple(selected(i) for i in range(4))


def orientations(hist, rule):
    """A block has two independent baseline and two independent selected replies."""
    p, q = policies(hist, rule)
    pos = 4 * p[1] * p[2] * q[0] * q[3]
    neg = 4 * p[0] * p[3] * q[1] * q[2]
    return pos, neg


@cache
def cutoffs(n):
    """Largest lower-tail count rejected by the inclusive two-sided fair sign test."""
    thresholds = []
    tail, k = 0, -1
    for t in range(n + 1):
        if t:
            tail = 2 * tail - (math.comb(t - 1, k) if k >= 0 else 0)
        while k < t:
            next_tail = tail + math.comb(t, k + 1)
            if 2 * ALPHA.denominator * next_tail > ALPHA.numerator * (1 << t):
                break
            k += 1
            tail = next_tail
        thresholds.append(k)
    return tuple(thresholds)


def distribution(rates):
    """Coefficient of x^t y^s in the product of (1-a-b) + b*x + a*x*y.

    Row t counts informative blocks, column s counts positive blocks. The next row
    after the last nonzero row can receive mass. Skip only exact floating zeros.
    """
    n = len(rates)
    # The backing arrays grow as needed. Underflow in extreme tails is harmless
    # at the stated precision. Check normalization and the first moment below.
    x = np.array([[1.0]])
    live = 1
    for pos, neg in rates:
        if min(pos, neg) < 0 or pos + neg > 1:
            raise ValueError("Invalid probabilities")
        a, b = float(pos), float(neg)
        y = np.zeros((live + 1, live + 1))
        x = x[:live, :live]
        y[:-1, :-1] = (1 - a - b) * x
        y[1:, :-1] += b * x
        y[1:, 1:] += a * x
        live += int(y[-1].any())
        x = y
    totals = x.sum(axis=1)
    mean = math.fsum(float(a + b) for a, b in rates)
    if (
        abs(totals.sum() - 1) > 1e-11
        or abs(totals @ np.arange(len(totals)) - mean) > 1e-10
        or live > n + 1
    ):
        raise ArithmeticError("Coefficient check failed")
    return x


def calls(rates):
    """Unconditional probabilities, including zero informative blocks."""
    x = distribution(rates)
    left, right = [], []
    for t, k in enumerate(cutoffs(len(x) - 1)):
        if k >= 0:
            left.append(x[t, : k + 1].sum())
            right.append(x[t, t - k : t + 1].sum())
    return math.fsum(left), math.fsum(right), float(x[0, 0])


def replay(pools):
    rows = []
    for rule in PRIMARY:
        rates = [orientations(pool, rule) for pool in pools]
        pos, neg = map(sum, zip(*rates, strict=True))
        for repeats in (1, 8):
            left, right, none = calls(rates * repeats)
            rows.append(
                [
                    rule,
                    len(pools),
                    repeats,
                    4 * len(pools) * repeats,
                    *(
                        f"{float(v):.10f}"
                        for v in (
                            repeats * neg,
                            repeats * pos,
                            repeats * (neg + pos),
                            none,
                            left,
                            right,
                            1 - left - right,
                        )
                    ),
                ]
            )
    return rows
