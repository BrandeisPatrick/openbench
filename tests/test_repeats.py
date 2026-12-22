"""Exact identities for repeated draws and the overlap of short/work conditions."""

import numpy as np
import pytest
from experiments.evidence import repeats as r


def test_matched_items_and_permutations():
    assert r.matching_slots() == list(range(6)) * 4


def test_joint_counts_have_both_draws():
    y = np.zeros((24, 8, 2, 2, 3, 3, 2), dtype=int)
    y[:, :, :, :, :, :, 1] = 2
    y[0, 4, 1, 1, 2, 2, 0] = 3
    x = r.joint(y)
    assert x.shape == (24, 2, 2, 4, 4)
    assert x.sum() == 24 * 8 * 36
    assert x[0, 1, 1, 3, 2] == 1 and x[0, 1, 1, 0, 2] == 71
    assert np.array_equal(r.joint(y[..., ::-1]), x.swapaxes(-1, -2))
    y[0, 0, 0, 0, 0, 0, 0] = -1
    with pytest.raises(ValueError):
        r.joint(y)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (0, 0, [1, 1, 0, 0, 1, 1, 0]),
        (1, 1, [1, 0, 1, 0, 0, 0, 0]),
        (2, 2, [1, 0, 1, 0, 0, 0, 0]),
        (3, 3, [1, 0, 0, 1, 0, 0, 0]),
        (1, 2, [0, 0, 0, 0, 0, 0, 0]),
        (0, 1, [0, 0, 0, 0, 0.5, 1, 0.5]),
        (3, 0, [0, 0, 0, 0, 0.5, 1, 0.5]),
    ],
)
def test_disjoint_outcomes_and_oracle(a, b, expected):
    x = np.zeros((1, 2, 4, 4), dtype=int)
    x[0, 0, a, b] = 1
    expected = [*expected, int(a == b == 1), int(a == b == 2)]
    assert r.rates(x, 0).tolist() == [expected]
    assert r.rates(x.swapaxes(-1, -2), 0).tolist() == [expected]


def test_abstention_depends_on_relevance():
    x = np.zeros((2, 2, 4, 4), dtype=int)
    x[:, :, 2, 2] = 1
    assert np.all(r.rates(x, 1)[:, 1] == 1)
    assert np.all(r.rates(x, 0)[:, 2] == 1)
    x[:, :, 2, 2] = 0
    x[:, 1, 1, 1] = 1
    assert np.all(r.rates(x, 0)[:, 1] == 1)
    assert np.all(r.rates(x, 1)[:, 2] == 1)


def test_marginals_and_matches():
    data = np.zeros((24, 8, 2, 2, 3, 3, 2), dtype=int)
    data[..., 1] = 1
    joint = r.joint(data)
    table = np.zeros((24, 2, 2, 2, 3, 3, 2, 12), dtype=int)
    table[:, 0, :, :, :, :, 0, 1] = 8
    table[:, 0, :, :, :, :, 1, 2] = 8
    counts = {("q4_mix", "test"): table}
    agreement = {("q4_mix", "q4_mix", "field", "exact"): np.zeros((24, 2))}
    r.validate_form(("q4_mix", "field"), joint, counts, agreement)
    with pytest.raises(ValueError, match="marginals"):
        r.validate_form(("q4_mix", "field"), joint.swapaxes(-1, -2), counts, agreement)
    with pytest.raises(ValueError, match="pair count"):
        r.validate_form(("q4_mix", "matched"), joint, counts, agreement)
    agreement["q4_mix", "q4_mix", "field", "exact"][0, 0] = 0.75
    with pytest.raises(ValueError, match="agreement"):
        r.validate_form(("q4_mix", "field"), joint, counts, agreement)


def test_random_pair_independent_brute_force():
    rng = np.random.default_rng(418)
    y = rng.integers(4, size=(24, 1, 2, 2, 3, 3, 2))
    z = r.joint(y)
    for u in [0, 1]:
        estimates = r.rates(z[:, :, u], u)
        for j in range(24):
            rows = []
            for h in [0, 1]:
                key = 2 if u else h
                for a, b in y[j, 0, h, u].reshape(-1, 2).tolist():
                    rights = [a, b].count(key)
                    rows.append(
                        [
                            a == b,
                            rights == 2,
                            a == b and a not in (key, 3),
                            a == b == 3,
                            rights / 2,
                            rights > 0,
                            0.5 if rights == 1 else 0,
                            a == b and a < 2 and a != key,
                            a == b == 2 and key != 2,
                        ]
                    )
            assert np.allclose(estimates[j], np.mean(rows, axis=0))
        stats = r.estimates(estimates)
        assert stats["gain"] == pytest.approx(stats["any_correct"] - stats["accuracy"])
        assert stats["agreement"] == pytest.approx(
            stats["same_error"] + stats["both_correct"] + stats["both_invalid"]
        )
