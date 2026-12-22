import numpy as np
import pytest
from experiments.evidence.routing import actions as a


def test_general_teacher_advantage_cancels():
    k = np.tile([0.1, 0.1, 0.7], (7, 3, 1))
    gains = a.contrasts(a.center(k))
    assert np.allclose(gains[:, 2, 0], 0.6)
    assert np.allclose(gains[:, :, 1], 0)


def test_common_task_change_does_not_favor_a_reference():
    matrix = np.repeat(np.arange(3).reshape(3, 1), 3, axis=1)
    assert np.allclose(a.contrasts(a.center(matrix)), 0)


def test_matched_teacher_only():
    delta = np.diag([0, 0, 1.0])
    effect = a.contrasts(a.center(delta))
    assert np.allclose(effect[:, 0], [0, 0, 1])
    assert np.allclose(effect[:, 1], [0.25, 0.25, 1])
    assert np.allclose(a.contrasts(-a.center(delta)), -effect)


def test_unpaired_rows_and_nonfinite_values_rejected():
    with pytest.raises(ValueError):
        a.contrasts(np.zeros((1, 2, 3)))
    with pytest.raises(ValueError):
        a.contrasts(np.full((3, 3), np.inf))


def test_band_zero_variance_and_maximum():
    exact = np.array([2.0, 4.0, 0.0])
    z = np.random.default_rng(42).normal(size=(10000, 3))
    z[:, 2] = 0
    boot = exact + z
    widths = a.bands(exact, boot)
    assert widths[2] == 0 and 2.1 < widths[0] < 2.4
    assert (np.abs(z) <= widths).all(axis=1).sum() in (9499, 9500)
    assert np.allclose(a.bands(exact[:1], boot[:, :1]), np.sort(abs(z[:, 0]))[9499])
    with pytest.raises(ValueError):
        a.bands(exact, boot[:8])


def test_actions_agree_with_direct_subtraction():
    k = np.random.default_rng(4413).uniform(size=(21, 3, 3))
    z = a.contrasts(a.center(k))
    for i in range(21):
        for t in range(3):
            other = [j for j in range(3) if j != t]
            gap = k[i, :, t] - (k[i, :, other[0]] + k[i, :, other[1]]) / 2
            assert z[i, t, 0] == pytest.approx(gap[t])
            assert z[i, t, 1] == pytest.approx(gap[t] - (gap[other[0]] + gap[other[1]]) / 2)
