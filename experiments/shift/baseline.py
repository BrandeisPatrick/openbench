"""Descriptive same-prompt squared MMD as an alternative to measuring alignment."""

from itertools import product

import numpy as np

from experiments.evidence.routing import features as f

from . import design as d


def k(x, y):
    return sum(f.dot(a, b) for a, b in zip(f.features(x), f.features(y), strict=True)) / 3


def mmd(a, b):
    if len(a) != 2 or len(b) != 2:
        raise ValueError("Expected two replies per endpoint")
    within = k(*a) + k(*b)
    cross = sum(k(i, j) for i, j in product(a, b)) / 4
    return 50 * (within - 2 * cross)


def distance(a, b):
    if a.shape != (3, 2, 2) or b.shape != a.shape:
        raise ValueError("Three matched tasks, two specifications and two replies required")
    values = np.array([mmd(a[t, s], b[t, s]) for t, s in np.ndindex(3, 2)]).reshape(3, 2)
    f.features.cache_clear()
    return [float(values.mean()), *values.mean(axis=1).tolist()]


FIELDS = ("mmd", *("mmd_" + k for k in d.TASKS))
