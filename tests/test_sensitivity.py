"""Stress the separation certificates and cross-block statistics without any model data."""

from itertools import product

import numpy as np
import pytest
from experiments.evidence import aggregate, geometry, rule, sensitivity


@pytest.mark.parametrize(
    "targets,controls,expected",
    [
        ([(1, 1, 1)], [(1, 1, 1)], ({0: 1}, {0: 1}, 1)),
        ([(1, 1, 1)], [(0, 0, 0), (3, 3, 3)], ({0: 3}, {0: 2, 1: 1}, 3)),
        (
            [(0, 2, 0), (4, 2, 0)],
            [(1, 1, 0), (1, 5, 0)],
            ({0: 3, 1: 1}, {0: 3, 1: 1}, 4),
        ),
        (
            [(0, 0, -1), (0, 0, 1)],
            [(-1, -1, 0), (1, 0, 0), (0, 1, 0)],
            ({0: 3, 1: 3}, {0: 2, 1: 2, 2: 2}, 6),
        ),
        (
            [(1, 1, 1)],
            [(0, 0, 0), (2, 0, 0), (0, 6, 0), (0, 0, 9)],
            ({0: 18}, {0: 4, 1: 9, 2: 3, 3: 2}, 18),
        ),
        ([(0, 0, 0)], [(1, 0, 0), (3, 0, 0)], None),
        ([(1, 2, 3), (2, 4, 6)], [(3, 6, 9), (3, 6, 9)], None),
        ([(1, 2, 3), (2, 4, 6)], [(1, 2, 4), (2, 4, 7)], None),
        ([(0, 0, 0), (2, 2, 0)], [(0, 1, 0), (1, 0, 1)], None),
        ([(0, 0, 0), (2, 2, 0)], [(0, 1, 0), (1, 0, 0)], ({0: 3, 1: 1}, {0: 2, 1: 2}, 4)),
    ],
)
def test_exact_mixtures(targets, controls, expected):
    for factor in (1, 10**18):
        a, b = [[tuple(i * factor for i in v) for v in group] for group in (targets, controls)]
        assert geometry.witness(a, b) == expected
        if expected is not None:
            left, right, den = expected
            assert geometry.witness(b, a) == (right, left, den)
        else:
            assert geometry.witness(b, a) is None


def test_later_support_and_exact_coordinates():
    targets = [(0, 0, 0), (9, -3, 0), (1, 1, 1)]
    assert geometry.witness(targets, [(1, 1, 1)]) == ({2: 1}, {0: 1}, 1)
    with pytest.raises(ValueError, match="integer triples"):
        geometry.witness([(0.0, 0, 0)], targets)
    with pytest.raises(ValueError, match="integer triples"):
        geometry.witness([], targets)
    with pytest.raises(ValueError, match="integer triples"):
        geometry.witness([(0, 0)], targets)


def test_numerators_match_the_original_measures():
    rnd = np.random.default_rng(893)
    x = rnd.integers(4, size=(*rule.shape("test"), 5))
    panel = aggregate.reduce_cases(x, "test")
    totals = geometry.totals(panel)
    assert totals.shape == (24, 2, 3)
    for b in (0, 1):
        y = x[..., b : b + 1, 0]
        np.testing.assert_allclose(totals[:, b] / geometry.PER_BLOCK, rule.profile(y), atol=1e-14)
    np.testing.assert_allclose(
        totals.mean(axis=1) / geometry.PER_BLOCK, rule.profile(x[..., 0]), atol=1e-14
    )
    with pytest.raises(ValueError, match="complete"):
        geometry.totals(panel[:20])
    assert [tuple(map(len, group)) for group in geometry.GROUPS.values()] == [(3, 5), (10, 12)]


def test_every_four_response_pattern_and_sharp_bounds():
    basis = np.eye(4)

    def directly(p):
        a, b, c, d = basis[list(p)]
        return (a - b) @ (c - d) / 2

    for p in sensitivity.PATTERNS:
        valid = [range(4) if x == 3 else (x,) for x in p]
        values = [directly(q) for q in product(*valid)]
        assert sensitivity.limits(p) == (directly(p), min(values), max(values))


def test_distance_uses_the_same_prompt_and_keeps_negative_values():
    a = np.zeros((24, 576, 2), dtype=int)
    b = np.ones_like(a)
    a[3, :, 1] = 1
    b[3, :, 1] = 0
    a[6] = 1
    cells = sensitivity.paired_counts(a, b)
    assert (cells.sum(axis=1) == 576).all()
    expected = np.ones(24)
    expected[3] = -1
    expected[6] = 0
    for x, y in [(a, b), (b, a)]:
        v = np.array([sensitivity.kernel(*p) for p in sensitivity.PATTERNS])
        assert np.array_equal(sensitivity.paired_counts(x, y) @ v / 576, expected)
    with pytest.raises(ValueError, match="Invalid"):
        sensitivity.paired_counts(a, b + 4)
    with pytest.raises(ValueError, match="Invalid"):
        sensitivity.paired_counts(a[:4], b)


def test_subject_references_ignore_global_advantage():
    from experiments.evidence import subjects

    m = np.ones((3, 3, 6)) * 0.12
    parts = subjects.partition(m)
    assert np.allclose(parts["assigned"], 0.12) and np.allclose(parts["excess"], 0)
    for i in range(3):
        m[i, i] += i * 0.05
    parts = subjects.partition(m)
    assert np.isclose(parts["assigned"].mean(), 0.17)
    check = subjects.subject_means(parts["excess"])
    assert all(np.isclose(stat, 0.05) for stat in check.values())


def test_group_omissions_are_nested():
    from experiments.evidence import cohorts

    models = {m for pair in (*rule.RIVALS, *rule.SHAMS) for m in pair}
    panel = np.zeros((24, 2, 2, 2, 3, 3, 2, 12), dtype=int)
    panel[..., 0] = panel[..., 1] = panel[..., 5] = 8
    results = cohorts.derive({(m, "test"): panel for m in models})
    assert len(results["mixed_baseline"]) == 3 and len(results["all_comparisons"]) == 6
    for key, group in results.items():
        for omit, answer in group.items():
            assert answer["students"] and answer["controls"]
            cert = answer["certificate"]
            assert cert["weight_denominator"] == 1
            assert not any(
                row["left"].startswith(omit) or row["right"].startswith(omit)
                for row in cert["targets"] + cert["controls"]
            )
            if key == "mixed_baseline":
                assert answer["students"] == 2
