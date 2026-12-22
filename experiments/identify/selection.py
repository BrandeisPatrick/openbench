"""Retrospective comparison of reference choice and agreement on switches."""

from itertools import combinations, product

import numpy as np

from . import calibration as cal
from . import companions
from . import design as d
from .specificity import ADAPT, FIXED, UNIT


def nearest(distance):
    """Break ties by role name, including roundoff when the median is between roles."""
    m = min(distance.values())
    return min(k for k, v in distance.items() if v <= m + 1e-10)


def selection(get, source, first, second, roles):
    """Select before constructing a test pair. Use no weighting labels at the test sizes."""
    a, b = [np.mean([get(source, u)[0] for u in group], axis=0) for group in (UNIT, ADAPT)]
    t = b - a
    center = (a + b) / 2
    at_source = {k: abs(float(cal.scores(get(source, k)[0] - center, t))) for k in roles}
    offsets = {k: float(cal.scores(get(second, k)[0] - get(first, k)[0], t)) for k in roles}
    median = float(np.median(list(offsets.values())))
    medoid = nearest({k: abs(x - median) for k, x in offsets.items()})
    choices = {
        "calibration": nearest(at_source),
        "central": medoid,
        "median": "median",
        "original": companions.PRIMARY,
    }
    return t, offsets, choices, median, at_source


def panel(get, t, first, second, alternative):
    groups = (UNIT[:1], (alternative,)) if alternative != "adaptive" else (UNIT, ADAPT)
    expected, scores = [], []
    for i, j, k in product(range(2), range(2), range(len(groups[0]))):
        v = get(second, groups[j][k])[0] - get(first, groups[i][k])[0]
        expected.append(j - i)
        scores.append(float(cal.scores(v, t)))
    return np.array(expected), np.array(scores)


def compare(get, reference, cap, alternative, first, second):
    (source,) = set(d.SIZES) - {first, second}
    roles = [k for k in reference if k != alternative]
    t, offsets, choices, median, at_source = selection(get, source, first, second, roles)
    expected, z = panel(get, t, first, second, alternative)
    lo, hi = cal.valid_window(z, expected)
    metas = dict(cap=cap, contrast=alternative, left=first, right=second, fit=source, n=len(z))
    rows = []
    predictions = {}
    for ref, off in offsets.items():
        calls = cal.classify(z - off)
        predictions[ref] = calls
        hits = calls == expected
        if (lo < off < hi) != bool(hits.all()):
            raise ValueError("Invalid offset window")
        rows.append(
            dict(
                **metas,
                reference=ref,
                source_distance=at_source[ref],
                shift=off,
                inside=int(hits.all()),
                correct=int(hits.sum()),
            )
        )
    votes = np.stack(list(predictions.values()))
    unanimous = (votes == votes[:1]).all(axis=0) & (votes[0] != -2)
    picked = []
    for method, role in choices.items():
        off = median if method == "median" else offsets[role]
        calls = cal.classify(z - off)
        ok = calls == expected
        picked.append(
            dict(
                **metas,
                available=len(roles),
                rule=method,
                reference=role,
                shift=off,
                no_alarm=int((ok & (expected == 0)).sum()),
                direction=int((ok & (expected != 0)).sum()),
                correct=int(ok.sum()),
            )
        )
    summary = dict(
        **metas,
        references=len(roles),
        inside=sum(r["inside"] for r in rows),
        unanimous=int(unanimous.sum()),
        unchanged=int((unanimous & (expected == 0)).sum()),
        switched=int((unanimous & (expected != 0)).sum()),
        correct=int((unanimous & (votes[0] == expected)).sum()),
    )
    return rows, picked, summary


def seeds(get, cap):
    for i in range(4):
        cases = []
        for a, b in combinations(d.SIZES, 2):
            (k,) = set(d.SIZES) - {a, b}
            t = np.stack([get(k, w)[0] - get(k, u)[0] for u, w in zip(UNIT, ADAPT, strict=True)])
            axis = t.mean(axis=0) if i == 3 else t[i]
            ref = get(b, companions.PRIMARY)[0] - get(a, companions.PRIMARY)[0]
            for u, v, f, g in product(range(2), range(2), range(3), range(3)):
                if (i == 3) == (f == g):
                    continue
                delta = get(b, (UNIT, ADAPT)[v][g])[0] - get(a, (UNIT, ADAPT)[u][f])[0]
                cases.append(cal.classify(cal.scores(delta - ref, axis)) == v - u)
        yield dict(
            cap=cap,
            fit=str(42 + i) if i != 3 else "all",
            test="unmatched" if i == 3 else "matched",
            n=len(cases),
            correct=int(sum(cases)),
        )


def run(names, grades, lengths):
    overview, choices, summary, sensitivity = [], [], [], []
    pool = companions.eligible(names)
    for i, cap in enumerate(d.CAPS):
        get = cal.inputs(names, grades[:1], lengths[:1], i, "all", "combined")
        for first, second in combinations(d.SIZES, 2):
            for k in ("adaptive", *FIXED):
                long, picked, result = compare(get, pool, cap, k, first, second)
                overview.extend(long)
                choices.extend(picked)
                summary.append(result)
        sensitivity.extend(seeds(get, cap))
    return overview, choices, summary, sensitivity
