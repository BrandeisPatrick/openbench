"""Exact overlap checks for the two sets of three-dimensional mean contrasts."""

from itertools import combinations
from math import gcd

import numpy as np

from . import rule
from .aggregate import FAMILIES

# Each block of a template contains 8 cases, 2 forms, 2 fact values,
# 2 relevance levels, 3 suggestions and 3 answer rotations.
PER_BLOCK = 576
GROUPS = {
    "mixed_baseline": (rule.TARGETS, tuple(p for p in rule.SHAMS if p[1].endswith("_mix"))),
    "all_comparisons": (rule.RIVALS, rule.SHAMS),
}


def totals(panel):
    """Integer numerators by template, draw block and signal."""
    if panel.shape != (24, 2, 2, 2, 3, 3, 2, 12) or not np.all(panel[..., 0] == 8):
        raise ValueError("Expected complete short test counts")
    signed = panel[..., 2] - panel[..., 1]
    unknown = panel[..., 3]
    _, _, higher, missing, hint, _, _ = np.indices(signed.shape, sparse=True)
    cue = np.array([-1, 1, 0])[hint]
    values = np.stack(
        (
            2 * (1 - missing) * (2 * higher - 1) * signed,
            2 * (2 * missing - 1) * unknown,
            3 * (1 - missing) * cue * signed,
        ),
        axis=-1,
    )
    return values.sum(axis=(1, 2, 3, 4, 5), dtype=np.int64)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def solve(columns, rhs):
    """Solve for the non-anchor coefficients using only exact integers.

    Return numerators and a positive common denominator. A dependent support
    can be dropped because some vertex has independent columns.
    """
    match len(columns):
        case 0:
            return ((), 1) if rhs == (0, 0, 0) else None
        case 1:
            (a,) = columns
            if cross(a, rhs) != (0, 0, 0):
                return None
            den = dot(a, a)
            nums = (dot(rhs, a),)
        case 2:
            a, b = columns
            normal = cross(a, b)
            if dot(normal, rhs):
                return None
            k = max(range(3), key=lambda i: abs(normal[i]))
            den = normal[k]
            nums = (cross(rhs, b)[k], cross(a, rhs)[k])
        case 3:
            a, b, c = columns
            den = dot(a, cross(b, c))
            nums = (dot(rhs, cross(b, c)), dot(rhs, cross(c, a)), dot(rhs, cross(a, b)))
        case _:
            raise ValueError("At most three free coefficients")
    if not den:
        return None
    if den < 0:
        nums = tuple(-n for n in nums)
        den = -den
    return (nums, den) if min(nums) > 0 else None


def witness(targets, controls):
    """Find nonnegative mixtures of the two classes with identical coordinates.

    Three coordinate constraints and two unit sums imply support size at most
    five at a vertex. Eliminate one anchor per class using the unit sums.
    """
    for group in (targets, controls):
        if not group or any(len(v) != 3 or not all(type(x) is int for x in v) for v in group):
            raise ValueError("Use nonempty groups of Python integer triples")
    for size in range(2, 6):
        for k in range(1, size):
            for a in combinations(range(len(targets)), k):
                origin = targets[a[0]]
                edges = [sub(targets[i], origin) for i in a[1:]]
                for b in combinations(range(len(controls)), size - k):
                    base = controls[b[0]]
                    columns = [*edges, *(sub(base, controls[i]) for i in b[1:])]
                    coefficients = solve(columns, sub(base, origin))
                    if coefficients is None:
                        continue
                    nums, den = coefficients
                    left, right = nums[: k - 1], nums[k - 1 :]
                    if max(sum(left), sum(right)) >= den:
                        continue
                    step = gcd(den, *nums)
                    wa = (den - sum(left), *left)
                    wb = (den - sum(right), *right)
                    first = {i: n // step for i, n in zip(a, wa, strict=True)}
                    second = {i: n // step for i, n in zip(b, wb, strict=True)}
                    if any(
                        sum(n * targets[i][j] for i, n in first.items())
                        != sum(n * controls[i][j] for i, n in second.items())
                        for j in range(3)
                    ):
                        raise ArithmeticError("Invalid witness")
                    return first, second, den // step
    return None


def certify(data, targets, controls, n):
    """All coordinates have the same response count n as denominator."""
    vectors = {p: sub(data[p[0]], data[p[1]]) for p in (*targets, *controls)}
    result = witness([vectors[p] for p in targets], [vectors[p] for p in controls])
    if result is None:
        return None
    left, right, den = result

    def terms(group, numerators):
        return [
            {
                "left": group[i][0],
                "right": group[i][1],
                "weight_numerator": weight,
                "contrast_numerators": vectors[group[i]],
            }
            for i, weight in numerators.items()
        ]

    return {
        "responses_per_model": n,
        "weight_denominator": den,
        "targets": terms(targets, left),
        "controls": terms(controls, right),
    }


def overlap(counts):
    x = {name: totals(panel) for (name, part), panel in counts.items() if part == "test"}
    output = {key: {} for key in GROUPS}
    for subset in ("all", "seed0", "seed1", *FAMILIES["test"]):
        ids = [i for i, family in enumerate(FAMILIES["test"]) if subset != family]
        block = [int(subset[-1])] if subset in ("seed0", "seed1") else [0, 1]
        key = "omit_" + subset if len(ids) == 23 else subset
        data = {name: tuple(v[ids][:, block, :].sum(axis=(0, 1)).tolist()) for name, v in x.items()}
        size = len(ids) * len(block) * PER_BLOCK
        for label, (targets, controls) in GROUPS.items():
            output[label][key] = certify(data, targets, controls, size)
    return output
