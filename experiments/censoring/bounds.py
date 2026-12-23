"""Sharp categorical total-variation bounds and a conditional lower limit."""

import numpy as np


def extremes(left, right, total):
    """Equal sample sizes. Allow the missing category to include strict absence."""
    left, right = np.array(left), np.array(right)
    if (
        left.ndim != 1
        or not len(left)
        or left.shape != right.shape
        or total <= 0
        or min(left.min(), right.min()) < 0
        or max(left.sum(), right.sum()) > total
    ):
        raise ValueError("Invalid response counts")
    lower = max(0, np.maximum(left, right).sum() - total)
    upper = total - np.minimum(left, right).sum()
    return int(lower), int(upper)


def completions(left, right, total):
    """Exhibit both endpoints. Final column means a full reply with no marker."""
    endpoints = extremes(left, right, total)
    if any(int(z) != z for z in [*left, *right, total]):
        raise ValueError("Need integer counts")
    p, q = np.r_[left, 0].astype(int), np.r_[right, 0].astype(int)
    ceiling = np.maximum(p, q)

    def match(x):
        z = x.copy()
        for j, u in enumerate(ceiling):
            z[j] += min(total - z.sum(), u - z[j])
        z[-1] += total - z.sum()
        return z

    lower = match(p), match(q)
    # Put the missing counts on two distinct coordinates that do not
    # increase the overlap. The last coordinate is always available.
    for i in np.flatnonzero(p >= q):
        for j in np.flatnonzero(q >= p):
            if i != j:
                a, b = p.copy(), q.copy()
                a[i] += total - p.sum()
                b[j] += total - q.sum()
                upper = a, b
                if any(
                    abs(x - y).sum() != 2 * v
                    for v, (x, y) in zip(endpoints, (lower, upper), strict=True)
                ):
                    raise ValueError("Bound not attained")
                return lower, upper
    raise ValueError("Could not separate the missing counts")


def witnesses(left, right):
    """One row per nonempty proper event, one column per problem."""
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 4:
        raise ValueError("Need four bins per problem")
    if min(left.min(), right.min()) < 0 or max(left.sum(axis=1).max(), right.sum(axis=1).max()) > 1:
        raise ValueError("Rates outside the simplex")
    masks = np.array([[(k >> j) & 1 for j in range(4)] for k in range(1, 15)])
    return masks @ left.T + (1 - masks) @ right.T - 1


def product_score(samples, b, scale=1):
    """Mixture of nonnegative products. Rows need not be independent of other rows."""
    splits = np.arange(1, 10) / 10
    factors = 1 + splits[:, None, None] * ((samples[None, :, :] - b) / (scale + b))
    return np.mean(factors.prod(axis=-1), axis=0)


def limits(samples, families, scale=1):
    """Invert using a union bound across all event and comparison choices."""
    x = np.asarray(samples)
    if (
        min(families) < 1
        or x.ndim != 2
        or np.any(~np.isfinite(x))
        or not 0 < scale <= 1
        or x.min() < -scale
        or x.max() > 1
    ):
        raise ValueError("Invalid problem-level values")
    # Only the best event is needed at each trial value of the lower bound.
    # Skip events that cannot reach even the lowest threshold at b=0.
    initial = product_score(x, 0, scale)
    out = []
    for k in families:
        threshold = 20 * k * len(x)
        active = x[initial >= threshold]
        if not len(active):
            out.append(0.0)
            continue
        lo, hi = 0.0, 1.0
        for _ in range(46):
            b = (lo + hi) / 2
            if product_score(active, b, scale).max() >= threshold:
                lo = b
            else:
                hi = b
        out.append(lo)
    return out, initial
