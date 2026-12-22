"""Can a change in teacher weighting be detected in a second training project?

Input facts from Sun et al., Distill What You Trust, Table 11, p. 31, v4.
https://arxiv.org/abs/2609.23697v4 . No samples, prompts or seed-level records.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product

import numpy as np

from . import bounds
from . import design as d
from .specificity import ADAPT, UNIT

PLAN = "e4a4847c3d680e53b574780372b3e4af50433183"
PLAN_HASH = "398e2a8bff1919b78819e647051cd1a6721661d099c8b881ca9ab580120ee2a3"
# Hundredths of one percentage point relative to original SmolLM3 Init.
# Math, code, instruction following, reported overall. Mixture 0 = SingleCap,
# 1 = MultiCap. Rule 0 = Uniform, 1 = TrustMOPD. Init is shared across mixtures.
SCORES = {
    "original_init": (0, 0, 0, 0),
    "original_0_0": (312, 270, 338, 306),
    "original_0_1": (489, 470, 590, 515),
    "original_1_0": (318, 290, 222, 276),
    "original_1_1": (590, 472, 596, 552),
    "model_init": (2600, 1102, -1353, 782),
    "model_0_0": (3265, 1403, -883, 1261),
    "model_0_1": (3585, 1494, -875, 1401),
    "model_1_0": (3353, 1440, -998, 1264),
    "model_1_1": (3566, 1545, -973, 1379),
    "prompts_0_0": (228, 225, 246, 233),
    "prompts_0_1": (434, 372, 561, 455),
    "prompts_1_0": (301, 250, 284, 278),
    "prompts_1_1": (531, 377, 512, 473),
}
PAIRS = {
    "both": ("original", "prompts", "model"),
    "model": ("prompts", "original", "model"),
    "prompts": ("model", "original", "prompts"),
}
ADJUST = {
    "none": None,
    "initial": "initial",
    "uniform": (0, 0),
    "trust": (1, 1),
    "uniform_to_trust": (0, 1),
    "trust_to_uniform": (1, 0),
}
MODES = ("sun_domains", "sun_overall", "qwen_domains")


def init(group):
    return "model_init" if group == "model" else "original_init"


def model(group, mix, rule):
    return f"{group}_{mix}_{rule}"


def diff(positive, negative):
    """Preserve cancellation of repeated measurements, including a shared Init."""
    terms = Counter(positive)
    terms.subtract(negative)
    return {k: n for k, n in terms.items() if n}


def vector(expr, mode):
    if sum(expr.values()):
        raise ValueError("Use differences so the common centering cancels")
    js = (3,) if mode == "sun_overall" else (0, 1, 2)
    return tuple(F(sum(z * SCORES[k][j] for k, z in expr.items()), 100) for j in js)


def radius(expr):
    # The original printed scores are rounded to the nearest 0.01 point.
    return F(sum(abs(n) for n in expr.values()), 200)


def qwen(names, grades):
    """Average equally over the three sizes, three seeds and two suites per domain."""
    rows = []
    for size in d.SIZES:
        for a, b in zip(UNIT, ADAPT, strict=True):
            aa, bb = (names.index(d.model(size, x)) for x in (a, b))
            z = grades[0, bb, 0, 0] - grades[0, aa, 0, 0]
            rows.append(z.reshape(3, 2).mean(axis=1))
    return tuple(F(str(float(v))) for v in np.mean(rows, axis=0))


def dot(a, b):
    return sum(u * v for u, v in zip(a, b, strict=True))


def cut_range(v, w, rv, rw, cut):
    """Extrema of d*t - cut*t^2 over printed-mean boxes, summed over domains."""
    if not cut:
        raise ValueError("Use a nonzero cutoff")
    low = high = F(0)
    for d0, t0 in zip(v, w, strict=True):
        y = []
        for trial in (d0 - rv, d0 + rv):
            tlo, thi = t0 - rw, t0 + rw
            vertex = min(thi, max(tlo, trial / (2 * cut)))
            y.extend(trial * u - cut * u * u for u in (tlo, thi, vertex))
        low += min(y)
        high += max(y)
    return low, high


def classify(delta, t, rd, rt):
    """Check whether the decision is invariant even at worst-case printed rounding."""
    half = F(1, 2)
    if max(map(abs, t)) <= rt:
        raise ValueError("Calibration contrast can vanish")
    z = dot(delta, t) / dot(t, t)
    predicted = -2 if abs(z) == half else -1 if z < -half else 1 if z > half else 0
    lo = cut_range(delta, t, rd, rt, -half)
    hi = cut_range(delta, t, rd, rt, half)
    stable = lo[1] < 0 or hi[0] > 0 or (lo[0] > 0 and hi[1] < 0)
    return z, predicted, stable


def reference(left, right, mix, method):
    a = ADJUST[method]
    if a is None:
        return ([], [])
    if a == "initial":
        return ([init(right)], [init(left)])
    return ([model(right, 1 - mix, a[1])], [model(left, 1 - mix, a[0])])


def fold(mode, change, mix, external):
    source, first, second = PAIRS[change]

    def effect(s):
        return diff([model(s, mix, 1)], [model(s, mix, 0)])

    t, rt = (
        (external, F(0))
        if mode == "qwen_domains"
        else (vector(effect(source), mode), radius(effect(source)))
    )
    fit = "qwen35" if mode == "qwen_domains" else source
    meta = dict(
        view=mode,
        change=change,
        mixture=("single", "multi")[mix],
        fit=fit,
        left=first,
        right=second,
    )
    x, y = (dot(vector(effect(s), mode), t) / dot(t, t) for s in (first, second))
    geometry = dict(
        **meta,
        **{f"t{j}": float(t[j]) if j < len(t) else "" for j in range(3)},
        x=float(x),
        y=float(y),
        ordered=int(min(x, y) > 0),
        best=bounds.best_offset(x, y, 1),
    )
    decisions = []
    for method in ADJUST:
        pos, neg = reference(first, second, mix, method)
        off = vector(diff(pos, neg), mode)
        for u, v in product(range(2), repeat=2):
            expr = diff([model(second, mix, v), *neg], [model(first, mix, u), *pos])
            z, call, stable = classify(vector(expr, mode), t, radius(expr), rt)
            decisions.append(
                dict(
                    **meta,
                    reference=method,
                    first=u,
                    second=v,
                    truth=v - u,
                    offset=float(dot(off, t) / dot(t, t)),
                    score=float(z),
                    predicted=call,
                    correct=int(call == v - u),
                    stable=int(stable),
                )
            )
    return decisions, geometry


def run(names, grades):
    studies = []
    pairs = []
    summary = []
    q = qwen(names, grades)
    for mode, change in product(MODES, PAIRS):
        cases = []
        diagnostics = []
        for mix in (0, 1):
            rows, r = fold(mode, change, mix, q)
            cases.extend(rows)
            diagnostics.append(r)
        studies.extend(cases)
        pairs.extend(diagnostics)
        for method in ADJUST:
            items = [r for r in cases if r["reference"] == method]
            n = sum(r["correct"] for r in items)
            maximum = sum(r["best"] for r in diagnostics)
            if n > maximum or len(items) != 8:
                raise ValueError("Inconsistent transfer results")
            summary.append(
                dict(
                    view=mode,
                    change=change,
                    reference=method,
                    n=8,
                    same=sum(r["correct"] for r in items if r["truth"] == 0),
                    direction=sum(r["correct"] for r in items if r["truth"] != 0),
                    correct=n,
                    single=sum(r["correct"] for r in items if r["mixture"] == "single"),
                    multi=sum(r["correct"] for r in items if r["mixture"] == "multi"),
                    ties=sum(r["predicted"] == -2 for r in items),
                    stable=sum(r["stable"] for r in items),
                    best=maximum,
                )
            )
    return studies, pairs, summary
