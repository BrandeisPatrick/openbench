"""Paired estimates for prespecified correct and permuted task assignments."""

from functools import cache
from itertools import permutations

import numpy as np

from .. import rule
from . import aggregate as ag
from . import design as d

EPS = 1e-6  # In 100-point units.
RESAMPLES = 10000
ASSIGNMENTS = tuple(permutations(range(3)))
SPECS = {
    test: tuple(
        (a, b, "student" if (a, b) in rule.RIVALS else "control")
        for a, b in (*rule.RIVALS, *rule.SHAMS)
        if test == "B" or a[:2] in d.GROUPS
    )
    for test in ag.TAGS
}


@cache
def weights(n):
    if n not in (24, 48):
        raise ValueError("Expected a prespecified panel")
    size = n // 4
    rng = np.random.default_rng(74100 + n)
    picks = rng.integers(0, size, (RESAMPLES, 4, size)) + np.arange(4)[None, :, None] * size
    counts = np.zeros((RESAMPLES, n), dtype=float)
    np.add.at(counts, (np.arange(RESAMPLES)[:, None], picks.reshape(RESAMPLES, n)), 1)
    return counts / n


def bootstrap(a):
    """Each evaluation situation stays paired. B uses independent discovery resamples."""
    if a.shape == (48, 1):
        return weights(48) @ a[:, 0]
    if a.shape != (48, 24):
        raise ValueError("Unexpected bootstrap input")
    return np.sum((weights(48) @ a) * weights(24), axis=1)


def summary(a):
    if not np.all(np.isfinite(a)):
        raise ValueError("Missing kernel")
    lo, hi = np.sort(bootstrap(a))[[249, 9749]]
    omit = (a.sum() - a.reshape(4, 12, -1).sum((1, 2))) / (a.size * 0.75)
    return dict(mean=a.mean(), low=lo, high=hi, omit_low=omit.min(), omit_high=omit.max())


def to_points(record):
    out = {}
    for k, v in record.items():
        if isinstance(v, (float, np.floating)):
            v = round(100 * float(v), 8)
            if not np.isfinite(v):
                raise ValueError("Nonfinite output")
            if v == 0:
                v = 0.0
        if isinstance(v, np.bool_):
            v = bool(v)
        out[k] = v
    return out


def contrasts(kernel, assignment=(0, 1, 2)):
    """Matched task less the other two. Retain task contributions and the three views."""
    if assignment not in ASSIGNMENTS or kernel.shape[-3:] != (3, 3, 3):
        raise ValueError("Need a bijection on the three tasks")
    matrix = ag.CONTRAST[list(assignment)]
    return np.einsum("...tjv,tj->...tv", kernel, matrix)


def describe(K, tests):
    diff = contrasts(K)
    array = diff.mean((-1, -2))
    result = summary(array)
    result["global_mean"] = K.mean()
    for t, task in enumerate(d.DOMAINS):
        result[task] = diff[:, :, t, :].mean()
    for j, view in enumerate(ag.f.VIEWS):
        result[view] = diff[:, :, :, j].mean()
    result["math_code"] = np.mean(
        (K[:, :, 0, 0, :] - K[:, :, 0, 1, :] + K[:, :, 1, 1, :] - K[:, :, 1, 0, :]) / 2
    )
    for j, label in enumerate(ag.CHECKS):
        result[label] = tests[:, j].mean() if j < tests.shape[-1] else ""
    other = []
    for p in ASSIGNMENTS[1:]:
        key = "perm_" + "".join(map(str, p))
        value = contrasts(K, p).mean()
        other.append(value)
        result[key] = value
    result["lead"] = result["mean"] - max(other)
    return result


def rule_pass(record):
    return min(record[k] for k in ("low", "first", "last", "draw12", "draw34", "lead")) > EPS / 100


def analyze(kernels, checks, assay):
    controls = []
    eligible = {}
    for g in d.GROUPS:
        x = assay[g]
        gap = summary((x[:, 0] - x[:, 1])[:, None])
        eligible[g] = bool(gap["low"] > EPS / 100)
        controls.append(
            to_points(
                dict(
                    group=g,
                    routed=x[:, 0].mean(),
                    uniform=x[:, 1].mean(),
                    **gap,
                    eligible=eligible[g],
                )
            )
        )
    levels = []
    pairs = []
    for (test, m), K in kernels.items():
        levels.append(to_points(dict(test=test, model=m, **describe(K, checks[test, m]))))
    decisions = {}
    for test in ag.TAGS:
        group = []
        for a, b, role in SPECS[test]:
            matrix = kernels[test, a] - kernels[test, b]
            z = checks[test, a] - checks[test, b]
            stats = describe(matrix, z)
            available = test == "B" or eligible[a[:2]]
            call = rule_pass(stats)
            group.append(
                to_points(
                    dict(
                        test=test,
                        left=a,
                        right=b,
                        role=role,
                        **stats,
                        eligible=available,
                        rule_pass=call,
                        passed=bool(available and call),
                    )
                )
            )
        pairs.extend(group)
        goal = [r for r in group if r["role"] == "student"]
        null = [r for r in group if r["role"] == "control"]
        wins = sum(r["passed"] for r in goal)
        false = sum(r["passed"] for r in null)
        all_eligible = all(r["eligible"] for r in group)
        decisions[test] = dict(
            students=len(goal),
            student_passes=wins,
            controls=len(null),
            control_passes=false,
            all_eligible=all_eligible,
            general_lead=all_eligible and wins == len(goal) and false == 0,
            qwen8_vs_mixed=next(
                r["passed"] for r in goal if r["left"] == "q8_mopd" and r["right"] == "q8_mix"
            ),
        )
    return dict(assay_results=controls, levels=levels, comparisons=pairs), decisions
