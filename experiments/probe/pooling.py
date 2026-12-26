"""Paired Monte Carlo comparison of two ways of using 16 + 16 draws per question."""

import math

import numpy as np

from .conditional import ALPHA, test_tables
from .selectors import PRIMARY, REWARDS, cutoffs, policies

SEED = 26122601
DRAW = 16
REPLICATES = 4096
BATCH = 64
THRESHOLD = float(ALPHA) / 2
CHOOSE = np.array(
    [[math.comb(n, k) for k in range(2 * DRAW + 1)] for n in range(2 * DRAW + 1)], float
)


def draws(rng, histograms, rule, n, candidates=2):
    """Draw cells independently from the two exact categorical laws."""
    den = np.array([sum(row) ** candidates for row in histograms])
    laws = [policies(h, rule, candidates) for h in histograms]
    out = []
    for s in (0, 1):
        cuts = np.array(
            [[int(z * d) for z in pair[s]] for d, pair in zip(den.tolist(), laws, strict=True)]
        )
        if not np.array_equal(cuts.sum(axis=1), den):
            raise ValueError("Inexact cumulative masses")
        z = rng.integers(0, den[:, None], size=(n, len(laws), DRAW))
        c = cuts.cumsum(axis=1)
        out.append(sum((z >= c[None, :, k, None]).astype(np.int8) for k in range(3)))
    return tuple(out)


def blocks(pre, post):
    """Count only pairs with opposite diagonal assignments."""

    def state(x):
        a, b = x[:, :, ::2], x[:, :, 1::2]
        return np.where(a + b == 3, np.where(a * b == 0, 1, -1), 0)

    before, after = state(pre), state(post)
    pos = ((before == -1) & (after == 1)).sum(axis=(1, 2))
    neg = ((before == 1) & (after == -1)).sum(axis=(1, 2))
    t = pos + neg
    k = np.asarray(cutoffs(pre.shape[1] * (DRAW // 2)))[t]
    return np.where(pos <= k, -1, np.where(neg <= k, 1, 0)), t


def null_weights(x, y):
    """Vectorized version of the reference law with fixed margins. x,y end in four cells."""
    down = np.minimum.reduce([x[..., 1], x[..., 2], y[..., 0], y[..., 3]])
    up = np.minimum.reduce([x[..., 0], x[..., 3], y[..., 1], y[..., 2]])
    width = down + up
    k = np.arange(int(width.max()) + 1)
    delta = k - down[..., None]
    w = np.ones_like(delta, dtype=float)
    for i, sgn in enumerate((1, -1, -1, 1)):
        z = y[..., i, None] + sgn * delta
        n = x[..., i, None] + y[..., i, None]
        w *= CHOOSE[n, np.where(k <= width[..., None], z, 0)]
    w[k > width[..., None]] = 0
    w /= w.sum(axis=-1, keepdims=True)
    return down, width, w


def exact(x, y, ratios=None):
    result = test_tables(zip(x.tolist(), y.tolist(), strict=True), ratios)
    return {"negative": -1, "inconclusive": 0, "positive": 1}[result.direction]


def pooled(x, y, check=False):
    """Convolve in double precision. Recheck borderline decisions with integer arithmetic."""
    counts, widths, weights = null_weights(x, y)
    return conditional_calls(x, y, (counts, widths, weights), check=check)


def conditional_calls(x, y, base, ratios=None, check=False):
    """A fixed candidate multiplies the central law at each step by its own K."""
    counts, widths, weights = base
    if ratios is not None:
        shifts = np.asarray(ratios, dtype=float)[:, None] ** np.arange(weights.shape[-1])
        weights = weights * shifts
        weights /= weights.sum(axis=-1, keepdims=True)
    calls = []
    for i, observed in enumerate(counts.sum(axis=1)):
        law = np.array([1.0])
        for size, w in zip(widths[i].tolist(), weights[i], strict=True):
            if size:
                law = np.convolve(law, w[: size + 1])
        if abs(law.sum() - 1) > 1e-11:
            raise ArithmeticError("Lost conditional mass")
        left = law[: observed + 1].sum()
        right = law[observed:].sum()
        decision = -1 if left <= THRESHOLD else int(right <= THRESHOLD)
        if abs(min(left, right) - THRESHOLD) < 1e-8:
            decision = exact(x[i], y[i], ratios)
        if check and i == 0 and decision != exact(x[i], y[i], ratios):
            raise ArithmeticError("Discrepant exact decision")
        calls.append(decision)
    return np.array(calls), (widths > 0).sum(axis=1)


def cell_counts(z):
    return np.stack([(z == i).sum(axis=-1) for i in range(4)], axis=-1)


def simulate(pools, rule, n=REPLICATES):
    rng = np.random.Generator(np.random.PCG64([SEED, list(REWARDS).index(rule)]))
    rows = []
    for start in range(0, n, BATCH):
        pre, post = draws(rng, pools, rule, min(BATCH, n - start))
        a, b = blocks(pre, post)
        u, v = pooled(cell_counts(pre), cell_counts(post), check=start == 0)
        rows.append(np.column_stack((a, u, b, v)))
    return np.vstack(rows)


def summary(pools, rules=PRIMARY):
    for rule in rules:
        sim = simulate(pools, rule)
        goal = {"rescue": -1, "bonus": 1, "additive": -1}.get(rule)
        d = (sim[:, :2] != 0 if goal is None else sim[:, :2] == goal).astype(int)
        diff = d[:, 1] - d[:, 0]
        record = [rule, len(pools), 2 * DRAW * len(pools), len(sim)]
        for i in (0, 1):
            record.extend(
                (f"{sim[:, i + 2].mean():.8f}", *(int((sim[:, i] == j).sum()) for j in (-1, 1, 0)))
            )
        yield [
            *record,
            "either" if goal is None else ("negative" if rule == "additive" else rule),
            int((diff == 1).sum()),
            int((diff == -1).sum()),
            f"{diff.mean():.8f}",
            f"{diff.std(ddof=1) / math.sqrt(len(sim)):.8f}",
        ]
