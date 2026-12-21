"""Prespecified contrasts. All scores are fractions until the final reporting step."""

from functools import cache

import numpy as np

from .models import CANDIDATES, STAGES
from .probes import INVALID, UNKNOWN

SEED = 20261221
RESAMPLES = 10000
MARGIN = 0.02
COSINE = 0.8
SIGNALS = ("evidence", "uncertainty", "suggestion")
# Each row is a contrast of two checkpoints, scored in the stated direction.
TARGETS = tuple((f + "_mopd", f + "_mix") for f in ("q4", "q8", "q9"))
RIVALS = tuple((s, o) for s, *rest in CANDIDATES.values() for o in rest)
SHAMS = (
    *((f + "_parent", f + "_mix") for f in ("q4", "q8", "q9")),
    *((f + "_merge", f + "_mix") for f in ("q4", "q8")),
    *((f + "_merge", f + "_parent") for f in ("q4", "q8", "sm")),
    *((f + "_" + a, f + "_" + b) for f in STAGES for a, b in (("dpo", "sft"), ("rlvr", "dpo"))),
)
SUBSETS = ("all", "field", "trial", "pos0", "pos1", "pos2", "seed0", "seed1", "relaxed", "work")


def shape(part):
    """Task order in probes.tasks with families grouped by domain."""
    if part not in ("learn", "test", "work"):
        raise ValueError(part)
    work = part == "work"
    return (12 if part == "learn" else 24, 1 if work else 8, 1 if work else 2, 2, 2, 3, 3, 2)


def select(y, subset):
    if subset in ("all", "relaxed", "work"):
        return y
    key = [slice(None)] * y.ndim
    if subset in ("field", "trial"):
        axis, j = 2, int(subset == "trial")
    elif subset.startswith("pos"):
        axis, j = 6, int(subset[-1])
    elif subset.startswith("seed"):
        axis, j = 7, int(subset[-1])
    else:
        raise ValueError(subset)
    if j >= y.shape[axis]:
        raise ValueError(subset)
    key[axis] = slice(j, j + 1)
    return y[tuple(key)]


def by_family(x):
    return np.mean(x.reshape(x.shape[0], -1), axis=1, dtype=np.float64)


# Broadcast over the value, relevance and cue axes in the balanced design.
VALUE = np.array([-1.0, 1.0]).reshape(2, 1, 1, 1, 1)
MISSING = np.array([0.0, 1.0]).reshape(2, 1, 1, 1)
CUE = np.array([-1.0, 1.0, 0.0]).reshape(3, 1, 1)


def profile(y):
    """Equal weights on all arms. Unparseable choices contribute zero to all three."""
    if y.ndim != 8 or y.shape[3:6] != (2, 2, 3) or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError("Unexpected response panel")
    sign = (y == 1).astype(float) - (y == 0)
    return np.column_stack(
        [
            by_family(2 * (1 - MISSING) * VALUE * sign),
            by_family(2 * (2 * MISSING - 1) * (y == UNKNOWN)),
            by_family(3 * (1 - MISSING) * CUE * sign),
        ]
    )


def invalid_bounds(y, w):
    """Sharp per-trial score bounds if each invalid can become any response or remain invalid."""
    a = (1 - MISSING) * (2 * VALUE * w[0] + 3 * CUE * w[2])
    b = 2 * (2 * MISSING - 1) * w[1]
    bad = y == INVALID
    value = profile(y) @ w
    return value + by_family(bad * np.minimum(-abs(a), b)), value + by_family(
        bad * np.maximum(abs(a), b)
    )


def normalize(x):
    norm = np.sum(abs(x), axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x, dtype=float), where=norm > 0)


def train(profiles):
    """No tuning on test decisions. Learn from only the two 4B discovery checkpoints."""
    if set(profiles) != {"q4_mopd", "q4_mix"}:
        raise ValueError("Learning scope")
    delta = profiles["q4_mopd"] - profiles["q4_mix"]
    if delta.shape != (12, 3):
        raise ValueError("Expected 12 discovery families")
    d = delta.mean(axis=0)
    w = normalize(d)
    fits = normalize((delta.sum(axis=0) - delta) / 11)

    def similarity(x):
        denom = np.linalg.norm(x) * np.linalg.norm(w)
        return float(x @ w / denom) if denom else 0.0

    cos = min(map(similarity, fits))
    valid = bool(abs(d).sum() >= MARGIN and cos >= COSINE)
    return w, delta, cos, valid


@cache
def weights(n):
    """Paired bootstrap. Resample families within four equally sized domains."""
    if n not in (12, 24):
        raise ValueError("Not an evaluation panel")
    rng = np.random.Generator(np.random.PCG64(SEED + n))
    k = n // 4
    counts = np.zeros((RESAMPLES, n), dtype=np.int32)
    for start in range(0, n, k):
        cells = rng.integers(start, start + k, size=(RESAMPLES, k))
        np.add.at(counts, (np.arange(RESAMPLES)[:, None], cells), 1)
    return counts / n


def interval(resamples):
    """One-indexed percentile ranks 250, 500 and 9,750, with no interpolation."""
    if np.shape(resamples) != (RESAMPLES,) or not np.isfinite(resamples).all():
        raise ValueError("Bad resamples")
    return tuple(np.sort(resamples)[[249, 499, 9749]].tolist())


def paired(x):
    return interval(weights(len(x)) @ x)


def fitted_interval(learned, test):
    boot = normalize(weights(12) @ learned)
    contrasts = weights(24) @ test
    return interval(np.sum(boot * contrasts, axis=1))


def proximity(candidate, specialists, shuffle=False):
    """Return half the cross-block inner product for each template. Lower is closer."""
    if candidate.shape[-1] != 2 or len(specialists) < 2:
        raise ValueError("Both seed blocks required")
    if shuffle and candidate.shape[1] != 8:
        raise ValueError("Shuffle requires eight slots")
    dist = np.zeros(candidate.shape[:-1])
    for k in (0, 1, UNKNOWN, INVALID):
        ref = np.mean([x == k for x in specialists], axis=0)
        if shuffle:
            ref = np.roll(ref, 4, axis=1)
        r = (candidate == k) - ref
        dist += r[..., 0] * r[..., 1]
    return by_family(dist) * 0.5


def profile_pass(stable, lower_onesided, minimum_invalid, components):
    if set(components) != set(SUBSETS):
        raise ValueError("Missing nuisance checks")
    return bool(
        stable and lower_onesided > MARGIN and minimum_invalid > 0 and min(components.values()) > 0
    )


def stage_pass(lower, step, components, worst):
    if set(components) != set(SUBSETS):
        raise ValueError("Missing stage checks")
    return bool(lower > MARGIN and step > 0 and min(components.values()) > 0 and worst > 0)
