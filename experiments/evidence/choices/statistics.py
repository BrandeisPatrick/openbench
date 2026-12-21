"""Matched interface sensitivity. No alternative weights, classifier or new pass criteria."""

import numpy as np

from .. import analyze, rule
from ..drafts import design as d

PAIRS = (("q4_mopd", "q4_mix"), ("q8_mopd", "q8_mix"), ("q9_mopd", "q9_mix"), ("ol_dpo", "ol_sft"))
ARMS = ("original", "restricted")
SIGN = np.array([-1.0, 1.0, 0.0, 0.0])


def margins(x, interface):
    if x.shape[-2:] != (4, 3) or np.any(x < 0) or not (x.sum(axis=(-2, -1)) == 24).all():
        raise ValueError("Expected 24 paired decisions per cell")
    if interface == "original":
        return x.sum(axis=-1) / 24
    if interface != "restricted":
        raise ValueError("Unknown interface")
    out = np.zeros(x.shape[:-1])
    out[..., :3] = x.sum(axis=-2) / 24
    return out


def features(x):
    """Short probabilities are indexed by template, form, fact, missing, cue, category."""
    if x.shape != (24, 2, 2, 2, 3, 4):
        raise ValueError("Incomplete short panel")
    yes = x[:, :, :, 0]
    sign = yes @ SIGN
    t = (sign[:, :, 1] - sign[:, :, 0]).mean(axis=(1, 2)) / 2
    u = (x[:, :, :, 1, :, 2] - x[:, :, :, 0, :, 2]).mean(axis=(1, 2, 3))
    s = (sign[:, :, :, 1] - sign[:, :, :, 0]).mean(axis=(1, 2)) / 2
    return np.stack((t, u, s), axis=1)


def reading(m, x, y):
    """Draft probabilities are indexed by template, fact, source condition, category."""
    pool = d.WRITERS[m[:2]]
    if y.shape != (24, 2, 1 + 2 * len(pool), 4) or m not in pool:
        raise ValueError("Incomplete reader panel")
    signed = y @ SIGN
    tracking = (signed[:, 1] - signed[:, 0]) / 2
    direct = x[:, 0, :, 0, 2] @ SIGN
    matched = tracking[:, 1::2].mean(axis=1)
    swapped = tracking[:, 2::2].mean(axis=1)
    return dict(
        direct=(direct[:, 1] - direct[:, 0]) / 2,
        key=tracking[:, 0],
        own=tracking[:, 1 + 2 * pool.index(m)],
        matched=matched,
        swapped=swapped,
        influence=(matched - swapped) / 2,
        reader_invalid=y[..., 3].mean(axis=(1, 2)),
    )


def compare(data, w, delta):
    models = {}
    levels = []
    for (m, part), counts in data.items():
        if part != "test":
            continue
        for arm in ARMS:
            short = margins(counts, arm)
            reader = margins(data[m, "draft"], arm)
            v = features(short)
            r = reading(m, short, reader)
            models[m, arm] = (v, r["influence"])
            levels.append(
                analyze.report(
                    dict(
                        model=m,
                        interface=arm,
                        invalid=short[..., 3].mean(),
                        score=(v @ w).mean(),
                        **dict(zip(rule.SIGNALS, v.mean(axis=0), strict=True)),
                        **{k: z.mean() for k, z in r.items()},
                    )
                )
            )
    results = []
    for left, right in PAIRS:
        values = {}
        for arm in ARMS:
            first, i = models[left, arm]
            second, j = models[right, arm]
            # Score uses student minus mixed RL. Draft influence uses the reverse order.
            values[arm] = (first - second, j - i)
        natural, forced = (values[k] for k in ARMS)
        values["change"] = (forced[0] - natural[0], forced[1] - natural[1])
        for label, (diff, shift) in values.items():
            lo, _, hi = rule.fitted_interval(delta, diff)
            x, _, y = rule.paired(shift)
            results.append(
                analyze.report(
                    dict(
                        left=left,
                        right=right,
                        interface=label,
                        score=(diff @ w).mean(),
                        score_low=lo,
                        score_high=hi,
                        influence=shift.mean(),
                        influence_low=x,
                        influence_high=y,
                        **dict(zip(rule.SIGNALS, diff.mean(axis=0), strict=True)),
                    )
                )
            )
    return levels, results
