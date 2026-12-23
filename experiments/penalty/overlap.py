"""Check a synthetic finite filter population against Tables 4, 10 and 11.

A slot has a fixed answer grade and the number of cutoffs at which it remains.
Only the count of accepted cutoffs controls whether the slot is returned.
All populations here are mathematical witnesses. None are observed responses.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import pairwise

from . import filters
from .records import COVERAGE, DIRECT, RISK, half

# Appendix I, Table 11. Cumulative qualifying question counts and earlier
# (zero-price) correct and wrong rates in tenths of a percentage point.
TARGETS = {
    "math": ((154, 336, 651), (200, 414, 577), (321, 548, 446), (878, 752, 246)),
    "medmcqa": ((2020, 376, 623), (3448, 436, 564), (3958, 476, 524)),
    "medqa": ((292, 360, 640), (985, 453, 547), (1229, 510, 490)),
}
BASE = {"math": 885, "medmcqa": 501, "medqa": 525}
ROLLS = 16


def strata(panel):
    boundaries = [0, *[r[0] for r in TARGETS[panel]], filters.SIZE[panel]]
    return [b - a for a, b in pairwise(boundaries)]


def limits(n, tenths):
    return (n * (2 * tenths - 1) // 2000 + 1, (n * (2 * tenths + 1) - 1) // 2000)


def validate(panel, index, c, w):
    """Check displayed rates by direct rational arithmetic on integer counts."""
    total = filters.SIZE[panel] * ROLLS
    if min(c, w, total - c - w) < 0:
        raise ValueError("Negative outcome count")
    values = (c, w, total - c - w) if panel in DIRECT else (c + w, w)
    stated = (DIRECT | COVERAGE)[panel][index].split()
    for x, printed in zip(values, stated, strict=True):
        if abs(F(100 * x, total) - F(printed)) >= half(printed):
            raise ValueError("Aggregate rates differ")
    if not filters.allowed(F(100 * c, c + w), filters.CONDITIONAL[panel][index]):
        raise ValueError("Conditional accuracy differs")
    if index == 0 and abs(F(1000 * c, total) - BASE[panel]) >= F(1, 2):
        raise ValueError("Overall accuracy differs")


def expand(table, panel):
    """Split each band into questions. Early drops and late stays fit disjoint slots."""
    sizes = strata(panel)
    seen = set()
    for cohort, n in enumerate(sizes, 1):
        group = [r for r in table if r["panel"] == panel and r["cohort"] == cohort]
        if not group:
            raise ValueError("Missing cohort")
        slots = [[] for _ in range(n)]
        early, late, at = [], [], []
        for r in group:
            t, g, k = r["kept_for"], r["correct"], r["slots"]
            if t < 0 or t > len(sizes) or g not in (0, 1) or k <= 0 or (t == 0 and g == 1):
                raise ValueError("Invalid cell")
            if (cohort, t, g) in seen:
                raise ValueError("Duplicate cell")
            seen.add((cohort, t, g))
            block = early if t < cohort else late if t > cohort else at
            block.extend([(t, g)] * k)
        if len(early) > 7 * n or len(late) > 8 * n or len(early) + len(late) + len(at) != n * ROLLS:
            raise ValueError("Cohort totals violate the question bounds")
        for items in (early, late):
            for j, entry in enumerate(items):
                slots[j % n].append(entry)
        for q in slots:
            while len(q) < ROLLS:
                q.append(at.pop())
            yield cohort, tuple(q)
        if at:
            raise ValueError("Leftover mass")


def tally(q, index):
    return Counter(g if t > index else -1 for t, g in q)


def verify(panel, table):
    """Replay every slot, discarding the cohort labels when forming the evaluated sets."""
    cases = list(expand(table, panel))
    if len(cases) != filters.SIZE[panel]:
        raise ValueError("Question total differs")
    first = [tally(q, 0) for _, q in cases]
    rows = []
    for i in range(1 + len(TARGETS[panel])):
        c = w = bc = bw = n = 0
        for j, (cohort, q) in enumerate(cases):
            r = tally(q, i)
            c += r[1]
            w += r[0]
            if (r[-1] >= 8) != (i >= cohort):
                raise ValueError("Premature or late qualification")
            if r[-1] >= 8:
                n += 1
                bc += first[j][1]
                bw += first[j][0]
        validate(panel, i, c, w)
        if i:
            m, y, z = TARGETS[panel][i - 1]
            if n != m or any(
                abs(F(1000 * v, n * 16) - j) >= F(1, 2) for v, j in ((bc, y), (bw, z))
            ):
                raise ValueError("Conditional slice differs")
        rows.append(
            dict(
                panel=panel,
                price=RISK[i],
                questions=len(cases),
                slots=ROLLS * len(cases),
                correct=c,
                wrong=w,
                abstain=ROLLS * len(cases) - c - w,
                qualified=n,
                first_correct=bc,
                first_wrong=bw,
            )
        )
    return rows
