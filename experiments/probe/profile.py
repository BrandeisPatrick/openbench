"""Retain question-specific conditional likelihoods with an explicit coverage guarantee."""

import math
from collections import Counter
from fractions import Fraction

import numpy as np

from .conditional import ALPHA, counts, stratum
from .index import flags
from .magnitude import GROUPS, REPLICATES, SCENARIOS, SEED, candidates, read_pools
from .pooling import BATCH, CHOOSE, DRAW, cell_counts, conditional_calls, draws, null_weights

SECOND = 26122603


def other_pools():
    from ..graders.data import archive

    return [
        counts(m, j)
        for _, _, _, _, _, m, j, r, n in archive()
        if m != r and flags(m, j, r)[0]
        for _ in range(n)
    ]


def group(k):
    return "additive" if k == "additive3" else k


def combine(names):
    groups = set(map(group, names))
    return [g for g in GROUPS if g in groups]


def single(y):
    """Central weights for a later table given only its two grade margins."""
    n = sum(y)
    u = y[2] + y[3]
    v = y[1] + y[3]
    lo = max(0, u + v - n)
    return y[3] - lo, tuple(
        math.comb(u, k) * math.comb(n - u, v - k) for k in range(lo, min(u, v) + 1)
    )


def single_batch(y):
    """Vectorized central law. The pool odds enter through the alternative tilts."""
    u = y[..., 2] + y[..., 3]
    v = y[..., 1] + y[..., 3]
    n = y.sum(axis=-1)
    lo = np.maximum(0, u + v - n)
    width = np.minimum(u, v) - lo
    active = np.arange(width.max() + 1)
    k = lo[..., None] + active
    w = CHOOSE[u[..., None], k] * CHOOSE[(n - u)[..., None], np.maximum(0, v[..., None] - k)]
    w[active > width[..., None]] = 0
    w /= w.sum(axis=-1, keepdims=True)
    return y[..., 3] - lo, width, w


def known_odds(pools):
    """Post-change odds = the independently known baseline odds times the interaction."""
    odds = [Fraction(a * d, b * c) for a, b, c, d in pools]
    return {k: [w * t for w, t in zip(v, odds, strict=True)] for k, v in candidates(pools).items()}


def exact_profile(tables, ratios):
    """Exact likelihoods relative to the unit law. k is centered on its feasible minimum."""
    likelihood = dict.fromkeys(ratios, Fraction(1))
    for i, (x, y) in enumerate(tables):
        k, w = single(y) if x is None else stratum(x, y)
        if len(w) == 1:
            continue
        for key, v in ratios.items():
            u = v[i]
            den = sum(z * u**t for t, z in enumerate(w))
            likelihood[key] *= sum(w) * u**k / den
    top = max(likelihood.values())
    total = sum(likelihood.values())
    keep = combine(
        [k for k, v in likelihood.items() if (total - v) * ALPHA < (len(likelihood) - 1) * v]
    )
    winners = combine([k for k, v in likelihood.items() if v == top])
    return keep, winners


def score(stream, posts_only=False):
    pools, tables = read_pools(stream, posts_only)
    keep, winners = exact_profile(tables, known_odds(pools) if posts_only else candidates(pools))
    return {
        "prompts": len(tables),
        "confidence_set": keep,
        "conditional_maximum": winners,
        "scope": "Known candidate pools and the five specified interactions only.",
    }


def likelihoods(base, ratios):
    """Batch conditional log likelihoods, dropping constants common to the five hypotheses."""
    obs, _, w = base
    support = np.arange(w.shape[-1])
    log = []
    for vec in ratios.values():
        k = np.asarray(vec, dtype=float)
        norm = (w * k[:, None] ** support).sum(axis=-1)
        log.append((obs * np.log(k) - np.log(norm)).sum(axis=-1))
    return np.stack(log, axis=1)


def profile_decisions(x, y, base, ratios):
    lp = likelihoods(base, ratios)
    z = np.exp(lp - lp.max(axis=1, keepdims=True))
    threshold = z.sum(axis=1) / (1 + (len(ratios) - 1) / float(ALPHA))
    for i, row in enumerate(z):
        if min(abs(row - threshold[i])) < 1e-8 or (row > 1 - 1e-8).sum() > 1:
            yield exact_profile(
                zip(
                    x[i].tolist() if x is not None else [None] * len(y[i]),
                    y[i].tolist(),
                    strict=True,
                ),
                ratios,
            )
        else:
            keep = combine(k for k, w in zip(ratios, row, strict=True) if w > threshold[i])
            yield keep, [group(list(ratios)[row.argmax()])]


def label(options):
    if len(options) == 1:
        return options[0]
    return "several" if options else "none"


def simulation(pools, panel, n=REPLICATES):
    seed = {"stable": SEED, "other": SECOND}[panel]
    ratios = candidates(pools)
    for i, (rule, d) in enumerate(SCENARIOS):
        rng = np.random.Generator(np.random.PCG64([seed, i]))
        truth = "neutral" if rule in ("unchanged", "program", "judge") else rule
        counters = {method: Counter() for method in ("total", "profile", "maximum")}
        gain = loss = 0
        for start in range(0, n, BATCH):
            pre, post = draws(rng, pools, rule, min(BATCH, n - start), d)
            x, y = cell_counts(pre), cell_counts(post)
            base = null_weights(x, y)
            accepted = {key: conditional_calls(x, y, base, r)[0] == 0 for key, r in ratios.items()}
            for t, (keep, win) in enumerate(profile_decisions(x, y, base, ratios)):
                orig = combine([k for k, v in accepted.items() if v[t]])
                for method, options in (("total", orig), ("profile", keep), ("maximum", win)):
                    counters[method][label(options)] += 1
                    counters[method]["excludes_true"] += int(truth not in options)
                gain += int(label(keep) == truth and label(orig) != truth)
                loss += int(label(keep) != truth and label(orig) == truth)
        for method, z in counters.items():
            yield (
                panel,
                rule,
                d,
                method,
                len(pools),
                2 * len(pools) * DRAW,
                n,
                truth,
                *(z[k] for k in (*GROUPS, "several", "none", "excludes_true")),
                gain if method == "profile" else "",
                loss if method == "profile" else "",
            )


def comparison(pools):
    yield from simulation(pools, "stable")
    yield from simulation(other_pools(), "other")


def fixed_baseline(pools, panel, n=REPLICATES):
    seed = {"stable": SEED, "other": SECOND}[panel]
    odds = known_odds(pools)
    for i, (rule, d) in enumerate(SCENARIOS):
        rng = np.random.Generator(np.random.PCG64([seed, i]))
        truth = "neutral" if rule in ("unchanged", "program", "judge") else rule
        counters = {method: Counter() for method in ("profile", "maximum")}
        for start in range(0, n, BATCH):
            # Advance the same stream as in the previous simulation. The test never sees pre.
            _, post = draws(rng, pools, rule, min(BATCH, n - start), d)
            y = cell_counts(post)
            for keep, win in profile_decisions(None, y, single_batch(y), odds):
                for method, options in (("profile", keep), ("maximum", win)):
                    counters[method][label(options)] += 1
                    counters[method]["excludes_true"] += int(truth not in options)
        for method, z in counters.items():
            yield (
                panel,
                rule,
                d,
                method,
                len(pools),
                len(pools) * DRAW,
                n,
                truth,
                *(z[k] for k in (*GROUPS, "several", "none", "excludes_true")),
            )


def selected(pools):
    yield from fixed_baseline(pools, "stable")
    yield from fixed_baseline(other_pools(), "other")
