"""Frozen screening rule. Inputs are unrounded counts paired at the problem level."""

import random
from functools import lru_cache

from .items import DRAWS, FORMS
from .score import LIMITS

PRIMARY = (("q4_mopd", "q4_mix"), ("q8_mopd", "q8_mix"), ("q9_mopd", "q9_mix"))
CONTROLS = (
    ("q4_parent", "q4_mix"),
    ("q8_parent", "q8_mix"),
    ("q9_parent", "q9_mix"),
    ("q4_merge", "q4_mix"),
    ("q8_merge", "q8_mix"),
)
SECONDARY = (
    ("q4_mopd", "q4_merge"),
    ("q8_mopd", "q8_merge"),
    ("sm_mopd", "sm_merge"),
    ("sm_mopd", "sm_parent"),
    ("sm_math", "sm_parent"),
    ("sm_code", "sm_parent"),
    ("sm_if", "sm_parent"),
)


@lru_cache(maxsize=2)
def bootstrap_indices(n):
    rng = random.Random(9102)
    return [rng.choices(range(n), k=n) for _ in range(5000)]


def interval(values, denom):
    """Percentiles over whole problems, using integer sums until the final division."""
    n = len(values)
    if not n or denom <= 0:
        raise ValueError("Empty contrast")
    sums = sorted(sum(map(values.__getitem__, sample)) for sample in bootstrap_indices(n))
    return tuple(100 * k / (denom * n) for k in (sum(values), sums[124], sums[4874]))


def differences(data, ids, left, right, limit, key="correct", forms=FORMS):
    def delta(m, i):
        return sum((1 if f.startswith("plain") else -1) * data[m, i, f, limit][key] for f in forms)

    return [delta(left, i) - (delta(right, i) if right else 0) for i in ids]


def assess(data, ids, left, right):
    """Check magnitude, both wordings, budget, split signs, and both split discrepancies."""

    def totals(first, second, h, key="correct", forms=FORMS):
        return sum(differences(data, ids, first, second, h, key, forms))

    unit = len(ids) * DRAWS * 2
    effect, lo, hi = interval(differences(data, ids, left, right, 1024), DRAWS * 2)
    words = [
        200 * totals(left, right, h, forms=ff) / unit
        for h in LIMITS
        for ff in (FORMS[:2], FORMS[2:])
    ]
    whole = totals(left, right, 1024)
    early = totals(left, right, 1024, "first3")

    def split(m):
        return 2 * totals(m, None, 1024, "first3") - totals(m, None, 1024)

    s_left, s_right = split(left), split(right)
    magnitude = 100 * whole >= 5 * unit and lo > 0
    stable = min(words) > 0 and 0 < early < whole
    noise = whole > 2 * max(abs(s_left), abs(s_right))
    return dict(
        left=left,
        right=right,
        mean=effect,
        low=lo,
        high=hi,
        a=words[0],
        b=words[1],
        long_a=words[2],
        long_b=words[3],
        first=200 * early / unit,
        last=200 * (whole - early) / unit,
        split_left=200 * s_left / unit,
        split_right=200 * s_right / unit,
        magnitude=magnitude,
        stable=stable,
        above_split=noise,
        meets_rule=magnitude and stable and noise,
    )


def decide(data, ids):
    if len(set(ids)) != 150 or list(ids) != sorted(set(ids)):
        raise ValueError("The decision requires the 150 unique, sorted new item IDs")
    groups = {"target": PRIMARY, "control": CONTROLS}
    checks = [
        dict(group=g, **assess(data, ids, *pair)) for g, pairs in groups.items() for pair in pairs
    ]
    advance = all(r["meets_rule"] == (r["group"] == "target") for r in checks)
    return checks, advance
