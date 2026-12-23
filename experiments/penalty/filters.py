"""Synthesize a nested filter from aggregate rates. These are mathematical witnesses."""

from fractions import Fraction as F
from itertools import pairwise
from math import ceil, floor

from .records import COVERAGE, DIRECT, HUNDRED, RISK, ZERO, Rate, half

SIZE = {"math": 2538, "filter": 2538, "medmcqa": 4183, "medqa": 1273}
CONDITIONAL = {
    "math": ("88.6", "93.3", "93.4", "94.0", "95.8"),
    "medmcqa": ("50.1", "59.3", "75.5", "87.0"),
    "medqa": ("52.5", "56.6", "72.8", "85.7"),
}


def allowed(x, printed):
    # Avoid relying on a particular convention for rounding an exact half.
    return abs(x - F(printed)) < half(printed)


def feasible(panel, index, row):
    """Integer counts matching all displayed C/W/A or coverage/W and conditional accuracy."""
    n = SIZE[panel] * 16
    line = (DIRECT | COVERAGE)[panel][index].split()
    ranges = []
    for col in zip(*row.corners, strict=True):
        ranges.append(range(ceil(min(col) * n / 100), floor(max(col) * n / 100) + 1))
    for k in ranges[0]:
        c = F(100 * k, n)
        for misses in ranges[1]:
            if k + misses > n:
                continue
            w = F(100 * misses, n)
            raw = (c, w, 100 - c - w) if panel in DIRECT else (c + w, w)
            if not all(allowed(x, t) for x, t in zip(raw, line, strict=True)):
                continue
            if panel in CONDITIONAL and not allowed(100 * c / (c + w), CONDITIONAL[panel][index]):
                continue
            yield (c, w)


def representative(panel, rows):
    """Find one display-consistent chain. If needed prefer more permissive early choices."""
    alternatives = [list(feasible(panel, i, row)) for i, row in enumerate(rows)]

    def visit(i, pc, pw):
        if i == len(rows):
            return []
        x = rows[i]
        for c, w in sorted(alternatives[i], key=lambda z: (abs(z[0] - x.c) + abs(z[1] - x.w), z)):
            if c <= pc and w <= pw:
                tail = visit(i + 1, c, w)
                if tail is not None:
                    return [Rate(c, w, x.corners), *tail]
        return None

    return visit(0, HUNDRED, HUNDRED), [len(x) for x in alternatives]


def prob(t):
    return F(t, 1 + t)


def parts(panel, points):
    """Threshold q for blocks with fixed grade outcomes independent of the queried price."""
    if any(a.c < b.c or a.w < b.w for a, b in pairwise(points)):
        raise ValueError("Non-nested outcomes")
    limits = [prob(t) for t in RISK[: len(points)]]
    cells = []
    # The initial abstainers can be assigned score 0, with rejection on a tie at 0.
    cells.append((0, ZERO, points[0].a, ZERO, ZERO))
    for j, (a, b) in enumerate(pairwise(points), 1):
        cells.append((j, a.c - b.c, a.w - b.w, limits[j - 1], limits[j]))
    cells.append((len(points), points[-1].c, points[-1].w, limits[-1], F(1)))
    if sum(k + misses for _, k, misses, _, _ in cells) != 100:
        raise ValueError("Missing probability mass")
    rows = []
    for j, k, misses, lo, hi in cells:
        if k + misses == 0:
            continue
        q = k / (k + misses)
        rows.append(
            dict(
                panel=panel,
                kept_for=j,
                correct=str(k),
                wrong=str(misses),
                mass=float(k + misses),
                score=str((lo + hi) / 2),
                empirical=float(q),
                min_score=float(lo),
                max_score=float(hi),
                calibrated_possible=int(lo <= q <= hi),
            )
        )
    return rows


def replay(rows, price):
    """Retain by score alone. The decision never reads the outcome."""
    active = [v for v in rows if F(v["score"]) > prob(price)]
    return tuple(sum((F(item[k]) for item in active), ZERO) for k in ("correct", "wrong"))


def construct(panel, raw):
    points, num = representative(panel, raw)
    if points is None:
        raise ValueError("No complete witness at published precision for " + panel)
    blocks = parts(panel, points)
    res = []
    for i, item in enumerate(points):
        price = RISK[i]
        restored = replay(blocks, price)
        if restored != (item.c, item.w):
            raise ValueError("Failed to reconstruct a row")
        n = SIZE[panel] * 16
        counts = [p * n / 100 for p in (item.c, item.w, item.a)]
        if not all(v.denominator == 1 for v in counts):
            raise ValueError("Grid inconsistent with draw count")
        res.append(
            dict(
                panel=panel,
                price=price,
                draws=n,
                solutions=num[i],
                correct=int(counts[0]),
                wrong=int(counts[1]),
                abstain=int(counts[2]),
            )
        )
    return blocks, res


def monotone(menu):
    return all(a.c >= b.c and a.w >= b.w for a, b in pairwise(menu))


def certified(menu):
    return all(
        all(min(y[i] for y in a.corners) >= max(y[i] for y in b.corners) for i in (0, 1))
        for a, b in pairwise(menu)
    )
