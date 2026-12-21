"""Check what is removed by averaging over the three cyclic option orders."""

from itertools import product

import numpy as np
import pytest
from experiments.evidence import probes, rotation, rule
from experiments.evidence.sensitivity import kernel


def test_fixed_letter_distinction_disappears_after_averaging():
    a, b = [
        np.array([q.order[i] for q in probes.tasks("test")]).reshape(rule.shape("test"))
        for i in (0, 1)
    ]
    assert np.all(rule.profile(a) == 0) and np.all(rule.profile(b) == 0)
    assert np.all((a[..., 0] != b[..., 0]) & (a[..., 1] != b[..., 1]))
    assert np.all(a[..., 0] == a[..., 1]) and np.all(b[..., 0] == b[..., 1])
    assert kernel(0, 1, 0, 1) == 1
    assert np.all(rotation.histograms(a) == "1110")
    assert np.all(rotation.histograms(b) == "1110")
    assert rotation.scaled(*(["1110"] * 4)) == (0, 0, 0)


def test_distinct_values_survive_rotation_and_anticorrelation():
    p = np.zeros(rule.shape("test"), dtype=int)
    assert np.all(rotation.histograms(p) == "3000")
    assert np.all(rotation.histograms(1 + p) == "0300")
    assert rotation.scaled("3000", "0300", "3000", "0300") == (18, 18, 18)
    assert rotation.scaled("3000", "0300", "0300", "3000") == (-18, -18, -18)
    assert rotation.scaled("0003", "0003", "0003", "0003") == (0, -18, 18)
    with pytest.raises(ValueError, match="Incomplete"):
        rotation.histograms(p[:8])


def test_relabeling_all_matches_individual_enumeration():
    def assignments(label):
        # Assign invalids one by one and allow different choices in the same group.
        sample = np.repeat(np.arange(4), rotation.HIST[label])
        n = rotation.HIST[label][3]
        all_choices = set()
        for x in product(range(4), repeat=n):
            sample[3 - n :] = x
            all_choices.add(tuple(np.bincount(sample, minlength=4)))
        return np.array(sorted(all_choices))

    rng = np.random.default_rng(424)
    for _ in range(150):
        pattern = rng.choice(sorted(rotation.HIST), size=4)
        a, b, c, d = [assignments(k) for k in pattern]
        x = (a[:, None, :] - b).reshape(-1, 4)
        y = (c[:, None, :] - d).reshape(-1, 4)
        ref = x @ y.T
        u, v, w, z = (np.array(rotation.HIST[k]) for k in pattern)
        assert rotation.scaled(*pattern) == ((u - v) @ (w - z), ref.min(), ref.max())
