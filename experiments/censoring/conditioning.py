"""How much does pooling hide, and can independent draws explain prompt differences?"""

import hashlib
from functools import cache
from itertools import product

import numpy as np

from . import bounds, panels

PLAN = "ecbda4c7acb9de02e9b3d25eedef915a83a3e4a1"
SHA = "eeff654ae844327571d27345be585b5b0a0c0d1632c80b7ee72bd1945c56d114"


def difference(a, b, c, d):
    """Half the unbiased squared MMD for the equality kernel at two draws per arm."""
    within = sum((a == b, c == d))
    across = sum((a == c, a == d, b == c, b == d))
    return float(within / 2 - across / 4)


@cache
def interval(a, b, c, d):
    # -1 hides a value, which may be any position or 'never' (4).
    choices = [range(5) if t < 0 else [t] for t in (a, b, c, d)]
    scores = [difference(*x) for x in product(*choices)]
    if min(scores) < -0.5 or max(scores) > 1:
        raise ValueError("Unexpected agreement score")
    return min(scores), max(scores)


def conditional(cases):
    if hashlib.sha256((panels.ROOT / "conditioning.md").read_bytes()).hexdigest() != SHA:
        raise ValueError("Changed secondary design")
    result = []
    repeats = []
    eligible = sum(x.shape[1] == 4 for _, x, _ in cases)
    if eligible != 15:
        raise ValueError("Unexpected paired sample collection")
    for meta, lhs, rhs in cases:
        # One row per prompt. Adjacent columns come from distinct calls,
        # with the two prompt variants grouped within each problem.
        m = lhs.shape[1] // 2
        if lhs.shape != rhs.shape or m not in (1, 2):
            raise ValueError("Unmatched prompts")
        a, b = [(v // 2).reshape(-1, m) for v in (lhs, rhs)]
        x, y = [(v[:, :, None] == np.arange(4)).sum(axis=1) for v in (a, b)]
        low = int((np.maximum(x, y).sum(axis=1) - m).clip(min=0).sum())
        high = int((m - np.minimum(x, y).sum(axis=1)).sum())
        pooled = bounds.extremes(x.sum(axis=0), y.sum(axis=0), lhs.size)
        if not pooled[0] <= low <= high <= lhs.size:
            raise ValueError("Inconsistent prompt bounds")
        # The within-prompt maximum need not be below the pooled maximum,
        # since the coupling is now required to respect prompt strata.
        result.append(
            dict(
                **meta,
                problems=len(lhs),
                prompts=len(a),
                draws=m,
                replies=lhs.size,
                pooled_min=pooled[0],
                pooled_max=pooled[1],
                stratified_min=low,
                stratified_max=high,
                minimum=100 * low / lhs.size,
                maximum=100 * high / lhs.size,
            )
        )
        if m == 1:
            continue
        if meta["cap_a"] != meta["cap_b"] or meta["order_a"] != meta["order_b"]:
            raise ValueError("Second draw available on an unexpected condition")
        cells = np.c_[a, b].tolist()
        z = np.array([interval(*q) for q in cells]).reshape(-1, 2, 2).mean(axis=1)
        primary = meta["panel"] == "matched" and meta["contrast"] == "release"
        limits, null = bounds.limits(
            z[:, 0][None, :], [eligible, *([3] if primary else [])], scale=0.5
        )
        repeats.append(
            dict(
                **meta,
                problems=len(lhs),
                prompts=len(a),
                incomplete=sum(-1 in q for q in cells),
                min_score=100 * float(z[:, 0].mean()),
                max_score=100 * float(z[:, 1].mean()),
                primary=100 * limits[-1] if primary else "",
                all_contrasts=100 * limits[0],
                score_zero=float(null[0]),
            )
        )
    return result, repeats
