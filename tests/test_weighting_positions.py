"""Check ordered sample handling against explicit, different-position covariance."""

from itertools import permutations

import numpy as np
import pytest
from experiments.weighting import positions


def test_position_exclusion_is_the_mean_over_all_unequal_columns():
    rng = np.random.default_rng(13)
    a = rng.normal(size=(3, 20, 6))
    b = rng.normal(size=(3, 20, 6)) + a
    indices = [np.arange(20), *rng.integers(20, size=(11, 20))]
    w = np.array([np.bincount(i, minlength=20) / 20 for i in indices])
    full, off, var, vy = positions.restricted(a, b, w)
    for trial, idx in enumerate(indices):
        for j in range(3):
            x = a[j, idx]
            y = b[j, idx]
            x = x - x.mean(0)
            y = y - y.mean(0)
            cross = [np.mean(x[:, r] * y[:, s]) for r, s in permutations(range(6), 2)]
            assert np.mean(cross) == pytest.approx(off[trial, j])
            assert np.mean(x.mean(1) * y.mean(1)) == pytest.approx(full[trial, j])
            assert np.var(x.mean(1)) == pytest.approx(var[trial, j])
    np.testing.assert_allclose(vy, b.mean(2).var(1))


def test_position_invariant_sequences_are_unchanged():
    x = np.broadcast_to(np.arange(6)[None, :, None], (1, 6, 4))
    y = 3 * x + 8
    w = np.full((1, 6), 1 / 6)
    full, off, _, _ = positions.restricted(x, y, w)
    np.testing.assert_allclose(full, off)
    with pytest.raises(ValueError):
        positions.restricted(x[:, :, :1], y[:, :, :1], w)


def test_difference_can_be_carried_only_by_equal_positions():
    # The two columns are centered and orthogonal.
    v = np.array([[[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]])
    full, off, _, _ = positions.restricted(v, v, np.full((1, 4), 0.25))
    assert full.item() == pytest.approx(0.5)
    assert off.item() == pytest.approx(0.0)
