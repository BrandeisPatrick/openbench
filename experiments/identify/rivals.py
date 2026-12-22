"""Does a different shared reference suffice to identify the weighting rule?"""

from itertools import combinations, product

import numpy as np

from . import bounds, companions
from . import calibration as cal
from . import design as d
from .specificity import ADAPT, FIXED, UNIT, interval

PLAN = "0dd7932aae0678d77eeb0a131afcacc54847ab55"
PLAN_HASH = "6b37c27a5cfc7878dad2034871c2d10e449f5ab383d6c8c6297f81a045b525d0"
VIEWS = ("combined", "accuracy", "length", "capped", "all_three", "aime_capped")


def optimal(x, y):
    """Enumerate every open interval across four cases per resample."""
    shifts = np.stack([x * 0, y, -x, y - x], axis=1)
    cuts = np.sort(np.column_stack([shifts - 0.5, shifts + 0.5]), axis=1)
    checks = np.column_stack([cuts[:, 0] - 1, (cuts[:, 1:] + cuts[:, :-1]) / 2, cuts[:, -1] + 1])
    pred = cal.classify(shifts[:, None, :] - checks[:, :, None])
    return (pred == bounds.LABELS).sum(axis=-1).max(axis=1)


def cases():
    yield "primary", "adaptive", UNIT[:1], ADAPT[:1], UNIT[0], ADAPT[0]
    for fixed in FIXED:
        yield "imitator", fixed, UNIT, ADAPT, UNIT[0], fixed
        yield "imitator42", fixed, UNIT[:1], ADAPT[:1], UNIT[0], fixed
        yield "specific", fixed, (fixed,), ADAPT[:1], fixed, ADAPT[0]


def check(get, first, second, source, train0, train1, test0, test1):
    t = np.mean(
        [get(source, b) - get(source, a) for a, b in zip(train0, train1, strict=True)], axis=0
    )
    empty = (np.square(t).sum(axis=2) == 0).any(axis=1)
    t[empty] = 1

    def effect(a, b):
        return cal.scores(get(second, b) - get(first, a), t)

    raw = np.stack([effect(a, b) for a, b in product((test0, test1), repeat=2)], axis=1)
    offset = effect(companions.PRIMARY, companions.PRIMARY)
    x = cal.scores(get(first, test1) - get(first, test0), t)
    y = cal.scores(get(second, test1) - get(second, test0), t)
    z = raw - raw[:, 0, None]
    np.testing.assert_allclose(z, np.stack([x * 0, y, -x, y - x], axis=1), atol=1e-9)

    def hits(points):
        return (cal.classify(points) == bounds.LABELS).sum(axis=1)

    best = optimal(x, y)
    if not empty[0] and best[0] != bounds.best_offset(float(x[0]), float(y[0]), 1):
        raise ValueError("Offset cell enumeration does not match exact arithmetic")
    results = dict(
        raw=hits(raw),
        companion=hits(raw - offset[:, None]),
        best=best,
        ordered=((x > 0) & (y > 0)).astype(int),
    )
    for arr in results.values():
        arr[empty] = 0
    if np.any(results["companion"] > best) or np.any(results["raw"] > best):
        raise ValueError("Observed rule outperformed best attainable count")
    return (float(x[0]), float(y[0])), results, empty


def run(names, grades, lengths):
    data = []
    summary = []
    for c, cap in enumerate(d.CAPS):
        for view in VIEWS:
            if view == "all_three":
                acc = cal.inputs(names, grades, lengths, c, "all", "combined")
                caps = cal.inputs(names, grades, lengths, c, "all", "capped")

                def get(size, role, acc=acc, caps=caps):
                    return np.concatenate([acc(size, role), caps(size, role)], axis=1)
            else:
                get = cal.inputs(
                    names,
                    grades,
                    lengths,
                    c,
                    "math" if view == "aime_capped" else "all",
                    "capped" if view == "aime_capped" else view,
                )
            for task, rule, *roles in cases():
                totals = {}
                invalid = []
                meta = dict(cap=cap, view=view, test=task, rule=rule)
                for a, b in combinations(d.SIZES, 2):
                    (k,) = set(d.SIZES) - {a, b}
                    (x, y), scores, bad = check(get, a, b, k, *roles)
                    data.append(
                        dict(
                            **meta,
                            first=a,
                            second=b,
                            calibration=k,
                            x=x,
                            y=y,
                            empty=int(bad[0]),
                            empty_resamples=int(bad[1:].sum()),
                            **{label: int(v[0]) for label, v in scores.items()},
                        )
                    )
                    for key, z in scores.items():
                        totals[key] = totals.get(key, 0) + z
                    invalid.append(bad)
                row = dict(
                    **meta,
                    n=12,
                    empty=int(np.sum(invalid, axis=0)[0]),
                    invalid_resamples=int(np.any(invalid, axis=0)[1:].sum()),
                )
                for label, z in totals.items():
                    q = interval(z)
                    row[label] = int(q["estimate"])
                    row[label + "_low"] = int(q["low"])
                    row[label + "_high"] = int(q["high"])
                summary.append(row)
    return data, summary
