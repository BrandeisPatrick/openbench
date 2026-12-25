"""Exact certificates on integer sums of archived predictions."""

from functools import reduce
from itertools import combinations_with_replacement
from math import gcd
from operator import mul

BASIS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def dot(a, b):
    return sum(map(mul, a, b))


def primitive(row):
    denom = reduce(gcd, row)
    if not denom:
        raise ValueError("Zero vector")
    return tuple(z // denom for z in row)


def clip(polygon, normal):
    """Clip a simplex polygon by a positive dot product in homogeneous coordinates.

    Keep the closure only when an interior point survives. A strict system
    that holds on the boundary of the simplex also holds just inside it.
    """
    values = [dot(p, normal) for p in polygon]
    if max(values) <= 0:
        return ()
    if min(values) >= 0:
        return polygon
    result = []
    for j, right in enumerate(polygon):
        a, b = values[j - 1], values[j]
        if a * b < 0:
            left = polygon[j - 1]
            point = tuple(abs(b) * x + abs(a) * y for x, y in zip(left, right, strict=True))
            result.append(primitive(point))
        if b >= 0:
            result.append(right)
    return tuple(result)


def best_mix(rows, labels):
    """Maximize correct calls with zero errors and no calls on controls.

    Each student we want to label must beat every nonstudent. Each merge
    must be below every nonmerge. The controls keep the two cutoffs ordered.
    """
    if 0 not in labels or len(labels) != len(rows):
        raise ValueError("Need a control and aligned rows")
    rows = [tuple(map(int, row)) for row in rows]
    if not rows or not all(len(row) == 3 for row in rows):
        raise ValueError("Three tasks required")
    tests = []
    for j, (r, t) in enumerate(zip(rows, labels, strict=True)):
        if t:
            tests.append(
                (
                    j,
                    [
                        tuple(t * (x - y) for x, y in zip(r, s, strict=True))
                        for s, u in zip(rows, labels, strict=True)
                        if u != t
                    ],
                )
            )
    best = ()

    def visit(start, selected, polygon):
        nonlocal best
        if len(selected) > len(best):
            best = selected
        for k in range(start, len(tests)):
            if len(selected) + len(tests) - k <= len(best):
                return
            j, normals = tests[k]
            overlap = polygon
            for normal in normals:
                overlap = clip(overlap, normal)
                if not overlap:
                    break
            if overlap:
                visit(k + 1, (*selected, j), overlap)

    visit(0, (), BASIS)
    return len(best)


def determinant(rows):
    """Fraction-free elimination with row pivoting."""
    z = [list(map(int, row)) for row in rows]
    n = len(z)
    if not n or any(len(row) != n for row in z):
        raise ValueError("Square matrix required")
    sign = last = 1
    for k in range(n - 1):
        if z[k][k] == 0:
            j = next((j for j in range(k + 1, n) if z[j][k]), None)
            if j is None:
                return 0
            z[k], z[j] = z[j], z[k]
            sign *= -1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                value = z[i][j] * z[k][k] - z[i][k] * z[k][j]
                z[i][j], remainder = divmod(value, last)
                if remainder:
                    raise ValueError("Inexact division")
        last = z[k][k]
    return sign * z[-1][-1]


def witness(positive, negative):
    """Prove convex hull intersection with a signed integer dependence."""
    rows = [(*map(int, row), 1) for row in (*positive, *negative)]
    if len(rows) != len(rows[0]) + 1:
        raise ValueError("Expected d+2 rows")
    dep = primitive(
        tuple((-1) ** j * determinant(rows[:j] + rows[j + 1 :]) for j in range(len(rows)))
    )
    if dep[0] < 0:
        dep = tuple(-x for x in dep)
    if min(dep[: len(positive)]) <= 0 or max(dep[len(positive) :]) >= 0:
        raise ValueError("These rows do not establish the claimed overlap")
    if any(dot(column, dep) for column in zip(*rows, strict=True)):
        raise ValueError("Invalid witness")
    return dep


def tail_rules(scores, truth):
    """All possible contiguous tails. Never split a tie using a label."""
    ranks = sorted(zip(scores, truth, strict=True))
    n = len(ranks)
    options = [0, *(j for j in range(1, n) if ranks[j][0] != ranks[j - 1][0]), n]
    for low, hi in combinations_with_replacement(options, 2):
        chosen = [(-1, t) for _, t in ranks[:low]] + [(1, t) for _, t in ranks[hi:]]
        good = sum(a == b for a, b in chosen)
        false = sum(b == 0 for _, b in chosen)
        yield low, n - hi, good, len(chosen) - good - false, false, hi - low
