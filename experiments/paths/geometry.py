"""Prompt-matched distances and a test of mixtures of unchanged reply sources."""

from itertools import combinations, product

import numpy as np


def take(grams, sample_ids):
    """Extract a square submatrix along the last two axes. IDs may depend on prompt."""
    ix = np.asarray(sample_ids)
    if ix.ndim == 1:
        return grams[..., ix[:, None], ix]
    source = np.broadcast_to(ix, (*grams.shape[:-2], ix.shape[-1]))
    rows = np.take_along_axis(grams, source[..., :, None], axis=-2)
    return np.take_along_axis(rows, source[..., None, :], axis=-1)


def indexed(models, draws, keep=None):
    if keep is None:
        keep = range(draws)
    return np.asarray([m * draws + b for m in models for b in keep])


def distances(grams):
    """Unbiased squared distances AB, BC, AC. Samples are grouped by checkpoint."""
    n = grams.shape[-1] // 3
    if n < 2 or grams.shape[-2:] != (3 * n, 3 * n):
        raise ValueError("Three equal blocks with two or more samples required")
    by = grams.reshape(*grams.shape[:-2], 3, n, 3, n)
    avg = by.mean(axis=(-1, -3))
    within = (np.diagonal(avg, axis1=-2, axis2=-1) * n - 1) / (n - 1)
    return np.stack(
        [within[..., a] + within[..., b] - 2 * avg[..., a, b] for a, b in ((0, 1), (1, 2), (0, 2))],
        axis=-1,
    )


def coordinates(dist):
    """Signed timing, turn and projected location. No clipping of noisy estimates."""
    a, b, c = np.moveaxis(dist, -1, 0)
    gap = a - b
    turn = (a + b - c) / 2
    x = np.divide(gap, c, where=c > 0, out=np.full_like(c, np.nan, dtype=float))
    return gap, turn, (1 + x) / 2


def canonical_det(cross):
    """Make row permutations exactly antisymmetric, including at near ties."""
    n = cross.shape[-1]
    if n < 2 or cross.shape[-2] != n:
        raise ValueError("Square matrix required")
    # Sort left replies by their similarities to the ordered right replies only.
    order = np.lexsort(np.moveaxis(cross[..., ::-1], -1, 0), axis=-1)
    canonical = np.take_along_axis(cross, order[..., None], axis=-2)
    distinct = (np.diff(canonical, axis=-2) != 0).any(axis=-1).all(axis=-1)
    inversions = sum(order[..., i] > order[..., j] for i, j in combinations(range(n), 2))
    return np.linalg.det(canonical) * (1 - 2 * (inversions % 2)) * distinct


def parity(grams):
    """Symmetrize all assignments of one draw per version to each side."""
    n = grams.shape[-1] // 2
    if n < 2 or grams.shape[-2:] != (2 * n, 2 * n):
        raise ValueError("Two draws per version required")
    left = 2 * np.arange(n) + np.array(list(product((0, 1), repeat=n)))
    right = left ^ 1
    cross = grams[..., left[:, :, None], right[:, None, :]]
    z = canonical_det(cross)
    sign = np.where(np.abs(z) > 1e-10, np.sign(z), 0)
    return np.stack([sign.mean(-1), z.mean(-1), (sign == 0).mean(-1)], axis=-1)


def evalue(values):
    """Equal mixture of ten bounded bets. Each entry is one problem cluster."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.abs(x).max() > 1:
        raise ValueError("Scores must lie in [-1,1]")
    bets = np.arange(1, 11) / 10
    return np.prod(1 + x[:, None] * bets, axis=0).mean()


def router(grams, probability, rng):
    """A and C use draws 0 and 1. Route B to their unused draws 2 and 3."""
    if grams.shape[-2:] != (12, 12) or not 0 <= probability <= 1:
        raise ValueError("Expected three checkpoints with four draws")
    # Run exactly the same assignments in the original and masked views.
    dims = (*grams.shape[:-3], 2)
    b = 2 + np.arange(2) + 8 * (rng.random(dims) < probability)
    a, c = np.broadcast_to([0, 1], dims), np.broadcast_to([8, 9], dims)
    return take(grams, np.concatenate([a, b, c], axis=-1)[..., None, :])


def lower_limit(values, threshold=80):
    """Invert the product test for the positive part of the mean expected sign."""
    if threshold <= 1:
        raise ValueError("Evidence threshold must exceed one")
    x = np.asarray(values)
    if evalue(x) < threshold:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if evalue((x - mid) / (1 + mid)) >= threshold:
            lo = mid
        else:
            hi = mid
    return lo
