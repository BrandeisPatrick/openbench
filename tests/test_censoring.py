"""Check bounds against every completion at small denominators."""

from itertools import combinations_with_replacement, product

import numpy as np
import pytest
from experiments.censoring import bounds, panels
from experiments.censoring.__main__ import run
from experiments.delivery import parse


def vectors(k, n):
    for v in combinations_with_replacement(range(k), n):
        yield tuple(v.count(j) for j in range(k))


def distributions(p, n):
    # Allow every unseen marker category as well as no marker at all.
    return [
        tuple(a + b for a, b in zip((*p, 0), extra, strict=True))
        for extra in vectors(1 + len(p), n - sum(p))
    ]


@pytest.mark.parametrize(("n", "d"), [(3, 4), (4, 2)])
def test_coarsening_bounds_are_attainable(n, d):
    all_counts = {x[:-1]: distributions(x[:-1], n) for x in vectors(d + 1, n)}
    for p, q in product(all_counts, repeat=2):
        distances = [
            sum(abs(a - b) for a, b in zip(x, y, strict=True)) // 2
            for x, y in product(all_counts[p], all_counts[q])
        ]
        assert bounds.extremes(p, q, n) == (min(distances), max(distances))
        for x, y in bounds.completions(p, q, n):
            assert tuple(x) in all_counts[p] and tuple(y) in all_counts[q]


def test_marker_and_unknown():
    def bin_number(s, stop="end_turn"):
        return panels.category(dict(zip(parse.MEASURES, parse.flags(s, stop), strict=True)))

    for offset, expected in [(128, 0), (129, 2), (256, 2), (257, 4), (512, 4), (513, 6)]:
        x = ("A" * (offset - 7)) + " def f("
        assert len(x) == offset
        assert bin_number(x) == expected
        assert bin_number(x + "x):\n return 1\n\ndef y(") == expected
        assert bin_number(x, "refusal") == -1
        assert bin_number(x[:-1], "max_tokens") == -1
    assert bin_number("`" * 3 + "python\nasync def _foo(") == 1
    assert bin_number("no code") == -1


def test_betting_score_and_monotonicity():
    x = np.array([[0.0] * 48, [1.0] * 48, [-1.0] * 48])
    score = bounds.product_score(x, 0)
    assert score[0] == 1 and score[1] > 1 and 0 < score[2] < 1
    assert np.all(bounds.product_score(x, 0.75) <= score + 1e-12)
    vals, _ = bounds.limits(x, (57, 3))
    assert 0 < vals[0] < vals[1] < 1
    assert np.isclose(bounds.product_score(x, vals[0])[1], 3 * 57 * 20)
    assert bounds.limits(x[:1], [1])[0] == [0]
    with pytest.raises(ValueError):
        bounds.extremes([1], [4], 3)
    with pytest.raises(ValueError):
        bounds.witnesses(np.ones((1, 4)), np.ones((1, 4)))


def test_calculation_on_published_opus_replies():
    results = run()
    rows = results["positions"]
    assert len(rows) == 57 and len(results["events"]) == 57 * 14
    primary = [r for r in rows if r["panel"] == "matched" and r["contrast"] == "release"]
    assert [(r["min_different"], r["max_different"]) for r in primary] == [
        (237, 237),
        (84, 93),
        (68, 78),
    ]
    assert [r["visible_a"] for r in primary] == ["342 8 32 2", "105 96 166 17", "17 112 234 12"]
    assert all(r["sensitivity_all"] == 0 for r in rows if r["contrast"] == "draw")
    assert all(r["replies"] == 384 and r["sensitivity_primary"] > 0 for r in primary)
    checks = [
        r
        for r in rows
        if r["contrast"] == "release" and r["panel"] == "transfer" and r["a"] == "48"
    ]
    assert [r["min_different"] for r in checks] == [37, 0, 44, 0]
