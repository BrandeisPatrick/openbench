"""Best attainable calibration given only the accepted grade counts."""

from fractions import Fraction as F
from itertools import pairwise

from . import filters, records


def isotonic(accuracy, weights):
    """Minimize weighted absolute error over nondecreasing fitted values.

    On each constant segment a weighted median can be taken at an observation.
    Dynamic programming over the sorted observations suffices.
    """
    if len(weights) != len(accuracy) or not weights or min(weights) <= 0:
        raise ValueError("Invalid block sizes")
    choices = sorted(set(accuracy))
    best = {q: (0, ()) for q in choices}
    for p, w in zip(accuracy, weights, strict=True):
        stage = {}
        for q in choices:
            v, path = min(best[e] for e in choices if e <= q)
            stage[q] = (v + w * abs(q - p), (*path, q))
        best = stage
    return min(best.values())


def outer(rows):
    """Bounds over closed display cells, assuming robust nesting.

    The sum of the individual block bounds can be conservative because
    adjacent blocks share a measurement. Initial withheld mass may all be wrong.
    """
    lo = hi = 0
    for i, a in enumerate(rows):
        left = filters.prob(records.RISK[i])
        right = filters.prob(records.RISK[i + 1]) if i + 1 < len(rows) else F(1)
        nxt = rows[i + 1].corners if i + 1 < len(rows) else [(0, 0)]
        pairs = [(c - u, w - v) for c, w in a.corners for u, v in nxt]
        if any(min(c, w) < 0 for c, w in pairs):
            raise ValueError("Nesting is uncertain")
        low = [left * (c + w) - c for c, w in pairs]
        high = [c - right * (c + w) for c, w in pairs]
        lo += max(0, min(low), min(high))
        hi += max(0, max(low), max(high))
    return lo, hi


def analyze(panel, basis, rows):
    n = len(rows)
    cells = filters.parts(panel, rows)
    fixed = []
    truth = []
    weights = []
    middle = []
    for item in cells:
        kept = item["kept_for"]
        c, w = F(item["correct"]), F(item["wrong"])
        lo = filters.prob(records.RISK[kept - 1]) if kept else F(0)
        hi = filters.prob(records.RISK[kept]) if kept < n else F(1)
        p = c / (c + w)
        truth.append(p)
        weights.append(c + w)
        fixed.append(min(hi, max(lo, p)))
        middle.append((lo + hi) / 2)

    # Expected absolute error in percentage points. The weights add to 100.
    def cost(values):
        return sum(w * abs(p - v) for w, p, v in zip(weights, truth, values, strict=True))

    free, fit = isotonic(truth, weights)
    if free > cost(fixed) or free != cost(fit):
        raise ValueError("Inconsistent isotonic fit")
    eps = F(1, 1000000)
    lax = [(1 - eps) * x + eps * y for x, y in zip(fixed, middle, strict=True)]
    alt = [(1 - eps) * x + eps * y for x, y in zip(fit, middle, strict=True)]
    for score, goal in ((lax, cost(fixed)), (alt, free)):
        if not (goal <= cost(score) <= goal + 100 * eps and all(x < y for x, y in pairwise(score))):
            raise ValueError("Approximation to infimum failed")
    for block, v in zip(cells, lax, strict=True):
        block["score"] = str(v)
    for i, t in enumerate(rows):
        if filters.replay(cells, records.RISK[i]) != (t.c, t.w):
            raise ValueError("Threshold failed to replay the original rates")

    def fmt(items):
        return " ".join(map(str, items))

    low = high = ""
    if basis == "rates" and filters.certified(rows):
        lo, hi = outer(rows)
        if not lo <= cost(fixed) <= hi:
            raise ValueError("Outside rounding envelope")
        low, high = float(lo), float(hi)
    residual = [abs(x - y) for x, y in zip(truth, fixed, strict=True)]
    return dict(
        panel=panel,
        low=low,
        high=high,
        supremum=float(100 * max(residual)),
        basis=basis,
        fixed=float(cost(fixed)),
        free=float(free),
        fixed_exact=str(cost(fixed)),
        free_exact=str(free),
        weights=fmt(weights),
        block_rates=fmt(truth),
        known=fmt(fixed),
        unknown=fmt(fit),
    )


def compute(panels, example):
    for key, rows in panels.items():
        yield analyze(key, "rates", rows)
        if key in records.GRID:
            continue
        data, _ = filters.representative(key, rows)
        yield analyze(key, "display", data)
        q = [
            records.Rate(F(100 * r["correct"], r["slots"]), F(100 * r["wrong"], r["slots"]), ())
            for r in example
            if r["panel"] == key
        ]
        if q:
            yield analyze(key, "synthetic", q)
