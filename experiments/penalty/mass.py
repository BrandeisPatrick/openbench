"""Sharp minimum mass outside a fixed-answer filter, given marginals only.

Rows are ordered from least to most restrictive. Columns are non-abstention
categories. Units can be counts or rates. Abstention is implicit.
"""

from itertools import accumulate, pairwise


def validate(rows, total):
    if not rows or not rows[0] or total <= 0:
        raise ValueError("Empty population or observations")
    for row in rows:
        if len(row) != len(rows[0]) or min(row) < 0 or sum(row) > total:
            raise ValueError("Inconsistent counts")


def prefix(rows):
    return list(zip(*(accumulate(col, min) for col in zip(*rows, strict=True)), strict=True))


def deficits(rows, total=100):
    validate(rows, total)
    return [sum(x) - sum(y) for x, y in zip(rows, prefix(rows), strict=True)]


def decompose(rows, total=100):
    """Return least exceptional mass and attaining nested and exceptional rows.

    The final column of each output is abstention. Integral inputs preserve
    integrality, so each count can be implemented with deterministic slots.
    """
    loss = max(deficits(rows, total))
    keep = total - loss
    common, other = [], []
    after = [0] * len(rows[0])
    for row, caps in reversed(list(zip(rows, prefix(rows), strict=True))):
        target = min(keep, sum(caps))
        need = target - sum(after)
        here = []
        for lower, high in zip(after, caps, strict=True):
            add = min(need, high - lower)
            need -= add
            here.append(lower + add)
        if need or sum(here) != target:
            raise ValueError("Nested population does not fit")
        after = here
        actual = (*row, total - sum(row))
        part = (*here, keep - target)
        rest = tuple(x - y for x, y in zip(actual, part, strict=True))
        if min(part) < 0 or min(rest) < 0 or sum(rest) != loss:
            raise ValueError("Invalid decomposition")
        common.append(part)
        other.append(rest)
    if any(any(x > y for x, y in zip(a[:-1], b[:-1], strict=True)) for a, b in pairwise(common)):
        raise ValueError("Invalid nested chain")
    return loss, common[::-1], other[::-1]


def bounds(lows, highs):
    """Outer bounds over coordinate boxes. Values need not be jointly attainable."""
    if any(low > h for a, b in zip(lows, highs, strict=True) for low, h in zip(a, b, strict=True)):
        raise ValueError("Inverted box")

    def extreme(x, y):
        # Compare with preceding rows only. The current row contributes zero
        # against itself, even if its coordinate interval has positive width.
        by_case = [0]
        for a, b in zip(x[1:], prefix(y)[:-1], strict=True):
            by_case.append(sum(max(0, i - j) for i, j in zip(a, b, strict=True)))
        return max(by_case)

    return extreme(lows, highs), extreme(highs, lows)
