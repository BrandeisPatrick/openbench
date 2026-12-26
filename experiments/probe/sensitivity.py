"""Retrospective checks of selector effects and size-matched sign comparisons."""

import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from statistics import median

from .conditional import ALPHA
from .selectors import REWARDS, cutoffs, distribution, orientations


def boundary(t, k):
    """Lower-tail randomization probability at k + 1, where k is the inclusive cutoff."""
    mass = sum(math.comb(t, j) for j in range(k + 1))
    chance = ((1 << t) * ALPHA / 2 - mass) / math.comb(t, k + 1)
    if not 0 <= chance < 1:
        raise ValueError("Not a critical count")
    return chance


def randomized(rates):
    """Integrate over the boundary coin exactly. No Monte Carlo sampling is needed."""
    law = distribution(rates)
    low = []
    high = []
    for t, k in enumerate(cutoffs(len(law) - 1)):
        w = float(boundary(t, k))
        row = law[t, : t + 1]
        low.append(row[: k + 1].sum() + w * row[k + 1])
        high.append(row[t - k :].sum() + w * row[t - k - 1])
    return math.fsum(low), math.fsum(high)


def effects(pools):
    """Medians are over rows, including distinct rows with the same observed counts."""
    for rule in REWARDS:
        rates = [orientations(h, rule) for h in pools]
        ratios = [a / b for a, b in rates]
        neg, pos = randomized(rates * 8)
        yield (
            rule,
            len(pools),
            min(ratios),
            median(ratios),
            max(ratios),
            f"{neg:.10f}",
            f"{pos:.10f}",
        )


def histograms(pools):
    """Every possible positive integer allocation for a pool of four through eight."""
    freqs = Counter(pools)
    for n in range(4, 9):
        for i, j, k in combinations(range(1, n), 3):
            h = (i, j - i, k - j, n - k)
            x, y = h[0], h[1] + h[2]
            z = Fraction(x * (n + x + y), (2 * x + y) ** 2)
            ratios = []
            for rule in ("rescue", "bonus", "additive"):
                a, b = orientations(h, rule)
                ratios.append(a / b)
            if ratios[2] != z or not z < 1:
                raise ValueError("Additive identity failed")
            yield (n, *h, freqs[h], *ratios)
