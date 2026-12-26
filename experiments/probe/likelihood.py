"""Ideal observer. This comparison assumes known laws and no extra shifts in either grade."""

import math
from decimal import ROUND_CEILING, Context, Decimal
from itertools import combinations

from .magnitude import SCENARIOS
from .pooling import DRAW
from .selectors import policies

SCALE = 10**12
NAMES = ("unchanged", "program", "judge", "rescue", "bonus", "additive", "additive3")


def laws(pools):
    """One fully specified post-change grade distribution per hypothesis and prompt."""
    return {
        name: [policies(h, rule, n)[1] for h in pools]
        for name, (rule, n) in zip(NAMES, SCENARIOS, strict=True)
    }


def maximum(pools, post):
    """Return every maximizer. Factors common across hypotheses drop out."""
    scores = {}
    for name, cells in laws(pools).items():
        scores[name] = math.prod(
            v**k for q, obs in zip(cells, post, strict=True) for v, k in zip(q, obs, strict=True)
        )
    top = max(scores.values())
    return [name for name, s in scores.items() if s == top]


def upper(x):
    """Smallest integer at least SCALE times the square root of the rational x."""
    n, d = x.numerator * SCALE**2, x.denominator
    k = math.isqrt(n // d)
    return k + int(k * k * d < n)


def affinity(p, q):
    """Upper bound times SCALE, capped at the Cauchy-Schwarz limit."""
    return min(SCALE, sum(upper(a * b) for a, b in zip(p, q, strict=True)))


def bounds(pools, n=DRAW):
    """Use common-denominator integers until rounding upward for display."""
    law = laws(pools)
    d = SCALE ** (len(pools) * n)
    ctx = Context(prec=8, rounding=ROUND_CEILING)

    def show(x):
        return str(ctx.divide(Decimal(min(x, d)), Decimal(d)))

    total = dict.fromkeys(law, 0)
    for a, b in combinations(law, 2):
        u = math.prod(affinity(x, y) for x, y in zip(law[a], law[b], strict=True)) ** n
        total[a] += u
        total[b] += u
        yield (a, b, len(pools), n, show(u))
    for a, x in total.items():
        yield (a, "all", len(pools), n, show(x))
