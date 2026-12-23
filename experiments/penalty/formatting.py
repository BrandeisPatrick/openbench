"""What changes when wrong answers are split by a fourth observable?

The tail calculation is a sensitivity analysis for an independence model,
not a paired test on the original records. The published numbers are rounded.
"""

from fractions import Fraction as F
from math import ceil, comb, floor

from .filters import SIZE
from .records import RISK, half

# Table 4 of Mohamadi et al., format errors in percent of all rollouts.
ERRORS = ("1.59", "0.21", "0.11", "0.00", "0.04")
DRAWS = SIZE["math"] * 16


def counts(rate, n=DRAWS):
    """Interior of a rounding interval. No boundary count occurs at these denominators."""
    low = (F(rate) - half(rate)) * n / 100
    high = (F(rate) + half(rate)) * n / 100
    if low.denominator == 1 or high.denominator == 1:
        raise ValueError("Boundary affected by rounding conventions")
    return max(0, floor(low) + 1), ceil(high) - 1


def sign_tail(before, after):
    """Worst tail over unknown overlaps for independent pairs of matched draws."""
    if before >= after:
        return F(1)
    vals = []
    for shared in range(min(before, after) + 1):
        d = before + after - 2 * shared
        vals.append(F(sum(comb(d, j) for j in range(before - shared + 1)), 2**d))
    return max(vals)


def report():
    for i, value in enumerate(ERRORS):
        lo, hi = counts(value)
        lower = upper = tail = ""
        if i:
            x, y = counts(ERRORS[i - 1])
            lower = lo - y
            upper = hi - x
            if lower > 0:
                bound = max(sign_tail(u, v) for u in range(x, y + 1) for v in range(lo, hi + 1))
                tail = str(bound)
        yield dict(
            price=RISK[i],
            printed=value,
            draws=DRAWS,
            minimum=lo,
            maximum=hi,
            change_low=lower,
            change_high=upper,
            independent_pair_tail=tail,
        )


def split(table):
    """Attain the rounding lower bound while retaining Table 11's constraints.

    Each of the exceptional slots stays wrong throughout. It moves from an
    ordinary to a malformed answer only at the final setting. All other slots
    have an immutable grade and format label until hidden.
    """
    from . import mass, overlap

    cases = list(overlap.expand(table, "math"))
    original = overlap.verify("math", table)
    slots = [(t, g) for _, question in cases for t, g in question]
    m = len(ERRORS)
    low, high = zip(*(counts(s) for s in ERRORS), strict=True)
    fixed = [*low[:-2], high[-2], high[-2]]
    extra = low[-1] - high[-2]
    if extra <= 0:
        raise ValueError("No reversal")
    malformed = set()
    for i in range(m, 0, -1):
        need = fixed[i - 1] - len(malformed)
        choices = [j for j, s in enumerate(slots) if s == (i, 0)]
        if not 0 <= need <= len(choices):
            raise ValueError("Missing slots in the certificate")
        malformed.update(choices[:need])
    exceptions = [j for j, s in enumerate(slots) if s == (m, 0) and j not in malformed][:extra]
    if len(exceptions) != extra:
        raise ValueError("Not enough continuously wrong answers")
    rows = []
    for i in range(m):
        flags = malformed | (set(exceptions) if i == m - 1 else set())
        f = sum(t > i and j in flags for j, (t, _) in enumerate(slots))
        if not low[i] <= f <= high[i]:
            raise ValueError("Format discrepancy")
        c, w = (original[i][col] for col in ("correct", "wrong"))
        rows.append(
            dict(
                price=RISK[i],
                correct=c,
                ordinary_error=w - f,
                format_error=f,
                abstain=DRAWS - c - w,
                changed_since_zero=extra if i == m - 1 else 0,
            )
        )
    x = [(v["correct"], v["ordinary_error"], v["format_error"]) for v in rows]
    if mass.decompose(x, DRAWS)[0] != extra:
        raise ValueError("Failure to attain margin bound")
    return rows


def charge(menu):
    """Post hoc sensitivity if each MATH format error adds half an error.

    The charge is inspired by Mohamadi et al. section 3. It uses the printed
    format column as a proxy for penalized events. It does not measure the
    complete optimization objective or any other unobserved training terms.
    """
    from typing import NamedTuple

    from . import utility

    class Policy(NamedTuple):
        c: F
        w: F

        def value(self, price):
            return self.c - price * self.w

    for extra in [F(0), F(1, 2)]:
        costs = [Policy(row.c, row.w + extra * F(t)) for row, t in zip(menu, ERRORS, strict=True)]
        candidates = RISK[: len(costs)]
        for j, p in enumerate(candidates):
            span = utility.interval(costs, j)
            grid = [v for v in candidates if utility.contains(span, v)]
            if grid != [v for v in candidates if utility.regret(costs, j, v) == 0]:
                raise ValueError("Inconsistent optimum")
            yield dict(
                price=p,
                surcharge=float(extra),
                weighted_errors=float(costs[j].w),
                utility=float(costs[j].value(p)),
                gap=float(utility.regret(costs, j, p)),
                admitted=" ".join(map(str, grid)),
                exact=int(grid == [p]),
            )
