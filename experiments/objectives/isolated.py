"""One checkpoint at a time, with no knowledge of the other candidates' scores."""

from itertools import product

import numpy as np

from . import design as d
from .measurement import reference


def isolated(cap, profiles):
    rows, totals, refs = [], [], []
    path = (slice(1, 4), slice(4, 7))
    for source, target in product((0, 1), repeat=2):
        keys = dict(cap=cap, fit=d.ROUTES[source], test=d.ROUTES[target])
        for feature in ("gains", "endpoint", "largest"):
            x = profiles if feature == "endpoint" else profiles - profiles[..., :1, :]
            train = d.held_out(x[..., path[source], :])
            test = x[..., path[target], :]
            pred = d.top(test)[0] if feature == "largest" else d.nearest(test, train)
            correct = pred == np.arange(3)
            counts = correct.sum(axis=(1, 2))
            totals.append(
                dict(**keys, rule=feature, n=9, **d.interval(counts), ties=int((pred[0] < 0).sum()))
            )
            if (source, target) == (0, 1):
                refs.append(
                    reference(
                        "labels",
                        cap,
                        feature,
                        counts[0],
                        (pred[0][None] == d.PERMS).sum(axis=(1, 2)),
                    )
                )
            for i, j in product(range(3), repeat=2):
                rows.append(
                    dict(
                        **keys,
                        rule=feature,
                        size=d.SIZES[i],
                        truth=d.DOMAINS[j],
                        predicted=d.label(pred[0, i, j]),
                        bootstrap=float(np.mean(correct[1:, i, j])),
                    )
                )
        # The two-way single-target baseline only observes the unrelated domain's mean.
        for rule in ("gains", "endpoint"):
            x = profiles if rule == "endpoint" else profiles - profiles[..., :1, :]
            train = d.held_out(x[..., path[source], :])
            test = x[..., path[target], :]
            calls = []
            for i, j in d.PAIRS:
                k = 3 - i - j
                pred = d.nearest(test[..., [i, j], k, None], train[..., [i, j], k, None])
                calls.append(pred)
            pred = np.concatenate(calls, axis=2)
            counts = (pred == np.tile([0, 1], 3)).sum(axis=(1, 2))
            totals.append(
                dict(
                    **keys,
                    rule=rule + "_outside",
                    n=18,
                    **d.interval(counts),
                    ties=int((pred[0] < 0).sum()),
                )
            )
    return rows, totals, refs


def reject(cap, profiles):
    """Lowest expert separation at the two calibration sizes supplies the cutoff."""
    gains = profiles - profiles[..., :1, :]
    pred, gaps = d.top(gains)
    bottom = gaps[..., 1:4].min(axis=-1)
    floor = np.minimum(np.roll(bottom, 1, axis=-1), np.roll(bottom, -1, axis=-1))
    rows, summary = [], []
    accept = (gaps >= floor[..., None] - d.EPS) & (pred >= 0)
    for s, j in product(range(3), range(4, len(d.NAMES))):
        rows.append(
            dict(
                cap=cap,
                size=d.SIZES[s],
                role=d.NAMES[j],
                truth=d.DOMAINS[j - 4] if j < 7 else "mixed",
                predicted=d.label(pred[0, s, j]),
                gap=float(gaps[0, s, j]),
                cutoff=float(floor[0, s]),
                accepted=int(accept[0, s, j]),
                bootstrap=float(accept[1:, s, j].mean()),
            )
        )
    for case, flags in [
        ("single_accepted", accept[..., 4:7]),
        ("single_correct_accepted", accept[..., 4:7] & (pred[..., 4:7] == np.arange(3))),
        ("mixed_accepted", accept[..., 7:]),
    ]:
        summary.append(
            dict(cap=cap, case=case, n=flags[0].size, **d.interval(flags.sum(axis=(1, 2))))
        )
    return rows, summary
