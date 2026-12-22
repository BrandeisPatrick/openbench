"""Retrospective checks on simpler measurements and balance of the comparison set."""

from itertools import combinations, product

import numpy as np

from . import calibration, companions
from . import design as d
from .specificity import ADAPT, FIXED, UNIT, interval


def project(delta, axis):
    """Normalize each active channel separately. No contrast means no prediction."""
    norms = (axis**2).sum(axis=-1)
    ok = (norms > 0).all(axis=-1)
    values = ((delta * axis).sum(axis=-1) / np.where(norms > 0, norms, 1)).mean(axis=-1)
    return np.where(ok, values, np.nan)


def call(values):
    finite = np.isfinite(values)
    return np.where(finite, calibration.classify(np.where(finite, values, 0)), -2)


def compare(names, grades, lengths, cap, view, suite=None):
    """Return matched point and bootstrap decisions. Score fixed substitutes separately."""
    if suite is not None:
        j = list(d.SUITES).index(suite)

        def get(size, role):
            i = names.index(d.model(size, role))
            return np.log(lengths[:, i, cap, j])[:, None, None]

    else:
        domain = "math" if view == "capped" else "all"
        get = calibration.inputs(names, grades, lengths, cap, domain, view)
    rows = []
    fixed = {r: [] for r in FIXED}
    for a, b in combinations(d.SIZES, 2):
        (fit,) = set(d.SIZES) - {a, b}
        axis = np.mean(
            [get(fit, v) - get(fit, u) for u, v in zip(UNIT, ADAPT, strict=True)], axis=0
        )

        def score(left, right, a=a, b=b, axis=axis):
            return project(get(b, right) - get(a, left), axis)

        offset = 0 if view == "capped" else score(companions.PRIMARY, companions.PRIMARY)
        raw = []
        for u, v, seed in product(range(2), range(2), range(3)):
            raw.append(score((UNIT, ADAPT)[u][seed], (UNIT, ADAPT)[v][seed]))
        scores = np.stack(raw)
        rows.append((scores, scores - offset))
        for rival in FIXED:
            for first, last in ((UNIT[0], rival), (rival, UNIT[0])):
                fixed[rival].append(call(score(first, last) - offset))
    return np.stack(rows), fixed


def checks(names, grades, lengths):
    """Hold support fixed in each paired comparison, including the unbalanced subsets."""
    labels = np.repeat([0, 1, -1, 0], 3)
    for cap, limit in enumerate(d.CAPS):
        full, _ = compare(names, grades, lengths, cap, "combined")
        correct = call(full[:, 1]) == labels[None, :, None]

        def report(method, calls, keep, cap=limit, matched=correct):
            truth = labels[keep][None, :, None]
            hits = calls == truth
            total = hits.sum(axis=(0, 1))
            gain = interval(matched[:, keep].sum(axis=(0, 1)) - total)
            return dict(
                cap=cap,
                method=method,
                n=hits.shape[0] * hits.shape[1],
                **interval(total),
                combined_minus_method=gain["estimate"],
                paired_low=gain["low"],
                paired_high=gain["high"],
                constant="",
                frozen="",
            )

        for drop in (0, -1, 1):
            keep = np.ones_like(labels, dtype=bool) if drop == 0 else labels != drop
            raw = full[:, 0, keep]
            centered = raw - raw.mean(axis=1, keepdims=True)
            label = {0: "panel_all", -1: "panel_without_reverse", 1: "panel_without_forward"}[drop]
            yield report(label, call(centered), keep)
        for mode, suite in [("capped", None), ("length", None), *(("length", j) for j in d.SUITES)]:
            values, fixed = compare(names, grades, lengths, cap, mode, suite)
            row = report(
                mode if suite is None else "length_" + suite, call(values[:, 1]), slice(None)
            )
            for col, rival in zip(("constant", "frozen"), FIXED, strict=True):
                predicted = np.stack(fixed[rival])[:, 0]
                row[col] = int((predicted == np.tile([1, -1], 3)).sum())
            yield row
