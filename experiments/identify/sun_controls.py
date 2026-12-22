"""Simpler explanations for cross-project predictions. All checks use release means."""

from fractions import Fraction as F
from itertools import pairwise, permutations, product
from math import sqrt

from . import sun
from .sun import diff, dot, model, vector

PLAN = "7db9d7576713daab7d2873d1f45b4a846acb3ac7"
PLAN_HASH = "52b4ac361622107f40973bde84c4eae505bc03470f91d8a0c8b8129b308d65be"
# Sun et al., https://arxiv.org/abs/2609.23697v4, Table 11. Across-seed standard
# deviations on math, code and instruction following, in hundredths of a point.
SD = {
    "original_0_0": (23, 38, 123),
    "original_0_1": (61, 75, 48),
    "original_1_0": (43, 52, 142),
    "original_1_1": (140, 50, 141),
    "model_0_0": (311, 124, 170),
    "model_0_1": (54, 72, 46),
    "model_1_0": (213, 103, 131),
    "model_1_1": (71, 83, 128),
    "prompts_0_0": (62, 47, 151),
    "prompts_0_1": (144, 42, 104),
    "prompts_1_0": (98, 62, 129),
    "prompts_1_1": (252, 48, 115),
}
# Table 1. Changes from same-mixture Uniform in hundredths of a point.
ALTERNATIVES = {
    (0, "router"): (244, 181, 245),
    (0, "random"): (8, -36, -42),
    (0, "math"): (166, -166, -424),
    (0, "code"): (30, 210, -287),
    (0, "instruction"): (-373, -307, 329),
    (1, "random"): (4, 8, 81),
    (1, "math"): (168, -167, -208),
    (1, "code"): (-2, 238, -205),
    (1, "instruction"): (-468, -417, 310),
}
DOMAINS = ("math", "code", "instruction")
VIEW = "qwen_domains"


def judgments():
    for change, (_, left, right) in sun.PAIRS.items():
        for mix, u, v in product(range(2), repeat=3):
            pos, neg = sun.reference(left, right, mix, "uniform")
            expr = diff([model(right, mix, v), *neg], [model(left, mix, u), *pos])
            meta = dict(
                change=change, mixture=("single", "multi")[mix], first=u, second=v, truth=v - u
            )
            yield meta, expr, vector(expr, VIEW)


def call(v, h):
    if abs(v) == h:
        return -2
    return 1 if v > h else -1 if v < -h else 0


def grid(records, score, h):
    correct = {k: 0 for k in sun.PAIRS}
    for (meta, _, _), v in zip(records, score, strict=True):
        correct[meta["change"]] += int(call(v, h) == meta["truth"])
    return dict(halfwidth=float(h), **correct, total=sum(correct.values()))


def optimistic(records, score):
    cuts = sorted({F(0), *[abs(v) for v in score]})
    mids = [(a + b) / 2 for a, b in pairwise(cuts)]
    # A tied observation gets no credit. Show the first optimal open interval.
    options = [grid(records, score, h) for h in [*mids, cuts[-1] + 1]]
    return max(options, key=lambda row: row["total"])


def other_rules(records, t):
    for perm in permutations(range(3)):
        name = "".join(str(j) for j in perm)
        axis = [t[j] for j in perm]
        z = [dot(v, axis) / dot(axis, axis) for _, _, v in records]
        yield dict(rule="fixed_axis", measure=name, **grid(records, z, F(1, 2)))
    for j, k in enumerate(DOMAINS):
        z = [v[j] for _, _, v in records]
        yield dict(rule="source", measure=k, **grid(records, z, t[j] / 2))
        yield dict(rule="oracle", measure=k, **optimistic(records, z))
    overall = [sum(v) / 3 for _, _, v in records]
    yield dict(rule="source", measure="mean", **grid(records, overall, sum(t) / 6))
    yield dict(rule="one_point", measure="mean", **grid(records, overall, 1))
    yield dict(rule="oracle", measure="mean", **optimistic(records, overall))


def perturbations(records, t):
    norm = dot(t, t)
    for meta, expr, v in records:
        z = dot(v, t) / norm
        margin = abs(abs(z) - F(1, 2))
        common = sum(map(abs, expr.values())) * sum(map(abs, t)) / norm
        # Simultaneous movement at the most adverse sign per mean.
        s = sum(abs(n) * dot(list(map(abs, t)), SD[key]) for key, n in expr.items())
        radius = float(s / norm) / 100 / sqrt(5)
        predicted = call(z, F(1, 2))
        yield dict(
            **meta,
            score=float(z),
            predicted=predicted,
            correct=int(predicted == meta["truth"]),
            math_change=float(v[0]),
            math_call=call(v[0], t[0] / 2),
            pp_to_cut=float(margin / common),
            worst_shift=radius,
            stable=int(radius < float(margin)),
        )


def substitute(t):
    def row(change, mix, kind, v):
        z, decision, stable = sun.classify(v, t, F(1, 100), 0)
        return dict(
            group=change,
            mixture=("single", "multi")[mix],
            alternative=kind,
            score=float(z),
            call=decision,
            stable=int(stable),
        )

    for s, mix in product(("original", "model", "prompts"), range(2)):
        delta = diff([model(s, mix, 1)], [model(s, mix, 0)])
        yield row(s, mix, "trust", vector(delta, VIEW))
    for (mix, label), vals in ALTERNATIVES.items():
        yield row("original", mix, label, [F(v, 100) for v in vals])


def run(names, grades):
    records = list(judgments())
    t = sun.qwen(names, grades)
    if min(t) <= 0:
        raise ValueError("Single-domain directions changed")
    return list(other_rules(records, t)), list(perturbations(records, t)), list(substitute(t))
