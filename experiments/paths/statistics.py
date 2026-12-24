"""One score per problem, with shared indices across compared observations."""

from functools import cache

import numpy as np

from . import data as d


@cache
def weights(n):
    r = np.random.default_rng(d.SEED + n)
    cells = n // d.TOPICS
    indices = (
        r.integers(cells, size=(d.BOOT, d.TOPICS, cells))
        + np.arange(d.TOPICS)[None, :, None] * cells
    )
    counts = np.zeros((d.BOOT + 1, n), dtype=np.int32)
    np.add.at(counts, (np.arange(1, d.BOOT + 1)[:, None], indices.reshape(d.BOOT, n)), 1)
    counts[0] = 1
    return counts / n


def resample(cases):
    return (weights(len(cases)) @ cases.reshape(len(cases), -1)).reshape(
        d.BOOT + 1, *cases.shape[1:]
    )


def suites(blocks):
    """Averaging one within-suite mean per block, not one vote per individual draw."""
    from experiments.weighting.data import SUITES

    rng = np.random.default_rng(d.SEED + sum(n for n, _ in SUITES.values()))
    result = 0
    seen = []
    for domain, x in blocks:
        seen.append(domain)
        n = len(x)
        if n != SUITES[domain][0]:
            raise ValueError("Wrong question count")
        y = x.reshape(n, -1)
        # A small count matrix avoids materializing an array of resampled datasets.
        if not isinstance(result, np.ndarray):
            result = np.zeros((d.BOOT + 1, y.shape[1]))
            target = x.shape[1:]
        result[0] += y.mean(0)
        for j in range(0, d.BOOT, 500):
            b = min(d.BOOT - j, 500)
            draws = rng.integers(n, size=(b, n))
            h = np.zeros((b, n), dtype=np.int32)
            np.add.at(h, (np.arange(b)[:, None], draws), 1)
            result[j + 1 : j + 1 + b] += (h / n) @ y
    if tuple(seen) != tuple(SUITES):
        raise ValueError("Changed suite order or roster")
    return result.reshape(d.BOOT + 1, *target) / len(SUITES)


def interval(values, k=1):
    alpha = 0.025 / k
    if len(values) != d.BOOT + 1 or not np.isfinite(values).all():
        raise ValueError("Invalid paired resamples")
    return (values[0], *np.quantile(values[1:], [alpha, 1 - alpha], axis=0))


def number(x):
    return "" if not np.isfinite(x) else f"{x:.8f}"


def numbers(values):
    return tuple(number(x) for x in values)
