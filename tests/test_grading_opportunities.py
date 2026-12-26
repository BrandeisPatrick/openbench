"""Check all 165 eight-slot cell compositions against all nontrivial subsets."""

import itertools
from collections import Counter
from fractions import Fraction

import pytest
from experiments.factorial.grades import reward
from experiments.grading_results.opportunities import fractions


def changed(rows):
    values = [
        [reward(name, k // 2, k % 2) for k in rows] for name in ("program", "rescue", "bonus")
    ]

    def pref(v):
        return {(i, j) for i, x in enumerate(v) for j, y in enumerate(v) if x > y}

    def diff(v):
        return tuple(x - v[0] for x in v)

    a, b, c = values
    assert (diff(a) != diff(b)) == (pref(a) != pref(b))
    return diff(a) != diff(b), diff(a) != diff(c), pref(a) != pref(c)


def test_opportunities():
    for values in itertools.combinations_with_replacement(range(4), 8):
        table = Counter(values)
        for k in range(2, 9):
            actual = [changed(group) for group in itertools.combinations(values, k)]
            expected = tuple(Fraction(sum(q), len(q)) for q in zip(*actual, strict=True))
            assert fractions([table[j] for j in range(4)], k) == expected
    with pytest.raises(ValueError):
        fractions([1, 2, 1, 4], 9)
