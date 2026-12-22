"""Sample depth, disjoint references and rankings of toy contrasts."""

import numpy as np
from experiments.weighting import data
from experiments.weighting import subsamples as s


def test_sampling_and_model_dimensions():
    rng = np.random.default_rng(1)
    keys = rng.normal(size=(5, 9, 8))
    idx = s.smallest(keys, 4)
    assert np.array_equal(np.sort(idx), np.sort(np.argsort(keys)[..., :4]))
    a = rng.normal(size=(3, 8, 9, 8))
    x, y = s.split(a, idx)
    assert x.shape == (5, 2, 3, 9) and y.shape == (5, 5, 3, 9)
    for i in range(5):
        for t in range(9):
            other = np.setdiff1d(np.arange(8), idx[i, t])
            for j in range(3):
                z = a[j, :, :, :]
                assert np.isclose(x[i, 0, j, t], z[1:3, t, other].mean())
                assert np.isclose(x[i, 1, j, t], np.delete(x[i, 0, :, t], j).mean())
                assert np.isclose(y[i, 1, j, t], (z[0, t, idx[i, t]] - z[4, t, idx[i, t]]).mean())


def test_exact_linear_patterns_and_ties():
    rng = np.random.default_rng(2)
    sample = {}
    for k, (n, q) in data.SUITES.items():
        a = rng.normal(size=(1, 1, n, 1))
        x = np.broadcast_to(a, (3, 8, n, q)).copy()
        x[:, 3] = 0
        x[:, 5] *= -1
        sample[16384, k] = x
    z = s.simulate(sample, b=2)
    assert z.shape == (2, 2, 2, 5, 3)
    assert np.all(z[:, :, :, 0, :] > 0) and np.allclose(z[:, :, :, 1, :], 0)
    assert np.allclose(z[:, :, :, 2, :], 2 * z[:, :, :, 0, :])
    summary = s.summarize(z)
    assert len(summary) == 96
    assert all(row[5] == 0 and row[6] == 2 for row in summary if row[3] == "above_all")
    assert all(row[5] == 2 and row[6] == 0 for row in summary if row[3] == "dn_label")
