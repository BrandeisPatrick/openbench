"""Test whether one threshold can keep different labels across two requests."""

from itertools import product

import numpy as np

from experiments.delivery import design
from experiments.paths import cohort, single_draw

from .panel import UNIT, score

SEED = 25122027
DRAWS = 200_000


def codes():
    z = single_draw.read()[..., 4:]
    x = (z[..., 2:].sum(-1) - z[..., :2].sum(-1)).sum(2)
    return dict(zip(design.CONDITIONS, x, strict=True))


def ranges(cells):
    for cap in design.CAPS:
        a, b = (cells[cap, o].sum(0) for o in design.ORDERS)
        for k, release in enumerate(design.VERSIONS):
            yield cap, release, int(a[k]), int(b[k]), score(a[k] / 96), score(b[k] / 96)


def crosses(cells):
    """First-request i minus standard j. All sixteen ordered pairs per cap."""
    keys = list(product(design.CAPS, range(4), range(4)))
    x = np.column_stack(
        [cells[cap, "first"][:, i] - cells[cap, "standard"][:, j] for cap, i, j in keys]
    )
    if x.shape != (48, 32):
        raise ValueError("Unexpected paired comparisons")
    lo, hi = cohort.precise(x / (2 * UNIT), SEED, DRAWS, len(keys))
    for k, (cap, i, j) in enumerate(keys):
        total = int(x[:, k].sum())
        loo = (total - x[:, k]) / 94
        yield (
            cap,
            design.VERSIONS[i],
            design.VERSIONS[j],
            total,
            score(total / 96),
            f"{lo[k]:.8f}",
            f"{hi[k]:.8f}",
            score(loo.min()),
            score(loo.max()),
        )


def overlap(cells):
    """Measure the best possible gap between any two stable score intervals."""
    for cap in design.CAPS:
        data = np.stack([cells[cap, o] for o in design.ORDERS], axis=1)
        for i in range(-1, len(data)):
            z = data.sum(0)
            if i >= 0:
                z = z - data[i]
            denom = (48 - int(i >= 0)) * 2
            # Each release contributes two scores. A fixed cutoff can separate
            # a pair across both prompts iff their closed ranges are disjoint.
            left = z.min(0).max()
            right = z.max(0).min()
            yield (
                cap,
                "none" if i < 0 else i,
                score(left / denom),
                score(right / denom),
                score((left - right) / denom),
                int(left > right),
            )
