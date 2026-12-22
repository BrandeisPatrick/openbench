"""Stress-test a missed alternative, changing recipient and teacher pool at a fixed recipe."""

from collections import defaultdict
from itertools import combinations, product

import numpy as np

from . import design as d
from . import limits
from .specificity import ADAPT, UNIT, interval

PLAN = "d1a31a9281d2384c334ac763b22257787da21981"
PLAN_HASH = "53f415896dd5e37721eb96487d517c108d7376f466c9a67d94f1be476f65c072"


def contrasts(names, left, right):
    """Two sizes withheld simultaneously. Both contribute matched within-size controls."""
    if left == right or not {left, right} < set(d.SIZES):
        raise ValueError("Two distinct test sizes required")
    for size in (left, right):
        for panel, group, start, end, truth in limits.test_pairs(names, size):
            if panel == "core":
                yield "within", group, start, end, truth
    for c in (0, 1):
        base = (names.index(d.model(left, "base")), c)
        dest = (names.index(d.model(right, "base")), c)
        yield "initial", "untuned", base, dest, limits.NULL
        for seed, i, j in product(range(3), range(2), range(2)):
            first = (names.index(d.model(left, (UNIT, ADAPT)[i][seed])), c)
            last = (names.index(d.model(right, (UNIT, ADAPT)[j][seed])), c)
            role = "unchanged" if i == j else "forward" if j == 1 else "reverse"
            yield "across", role, first, last, (j - i, 0)


def run(names, grades, lengths):
    get = limits.observations(names, grades, lengths)
    rows = []
    totals = defaultdict(list)
    for a, b in combinations(d.SIZES, 2):
        train = [s for s in d.SIZES if s not in (a, b)]
        raw, labels = limits.fit(names, get, train)
        weight = limits.scale(raw, "combined")
        ref = raw * weight[:, None, :]
        ref = np.concatenate([ref, np.zeros_like(ref[:, :1])], axis=1)
        base = {s: names.index(d.model(s, "base")) for s in (a, b)}
        for panel, group, start, end, truth in contrasts(names, a, b):
            change = get(end) - get(start)
            target = limits.DIRECTIONS.index(truth)
            deltas = {"raw": change}
            if panel == "across":
                correction = get((base[b], end[1])) - get((base[a], start[1]))
                deltas["baseline_subtracted"] = change - correction
            for method, v in deltas.items():
                p = limits.full_predict(v * weight, ref, [*labels, limits.NULL])
                joint = p == target
                w = (p >= 0) & (p // 3 == target // 3)
                h = (p >= 0) & (p % 3 == target % 3)
                we, he = limits.describe(target)
                wp, hp = limits.describe(p[0])
                rows.append(
                    dict(
                        arm=panel,
                        kind=group,
                        train=train[0],
                        method=method,
                        start=names[start[0]],
                        end=names[end[0]],
                        cap0=d.CAPS[start[1]],
                        cap1=d.CAPS[end[1]],
                        weighting=we,
                        predicted_weighting=wp,
                        budget=he,
                        predicted_budget=hp,
                        correct=int(joint[0]),
                        bootstrap_correct=float(joint[1:].mean()),
                    )
                )
                if panel == "across":
                    categories = (
                        (group, "all") if group == "unchanged" else (group, "different", "all")
                    )
                else:
                    categories = ("all",)
                for label, z in (("training", w), ("budget", h), ("joint", joint)):
                    for cat in categories:
                        for test in (a + "-" + b, "all"):
                            totals[panel, cat, method, test, label].append(z)
    stats = []
    for (panel, group, method, pair, quantity), flags in totals.items():
        r = np.sum(flags, axis=0)
        stats.append(
            dict(
                arm=panel,
                kind=group,
                method=method,
                sizes=pair,
                quantity=quantity,
                n=len(flags),
                **interval(r),
            )
        )
    return rows, stats
