"""Sensitivity to controls, observables and the distinction between two nonuniform rules."""

from itertools import combinations, product

import numpy as np

from . import design as d
from . import limits, predict
from .specificity import ADAPT, FIXED, UNIT, interval

PLAN = "1d6e2b29920b0e6fc10dd0c30517b71a04526028"
PLAN_HASH = "c2ab71bc59a6b70dc539bdd35a0e3f2890eae4f14d902d3d4e2072177c490fa9"
ALT = (
    "accuracy",
    "length",
    "mean_acc",
    "mean_log",
    "center",
    "drop_math",
    "drop_code",
    "drop_instruction",
    "cross_forward",
    "cross_reverse",
)
PRIMARY = "s_manneal"


def eligible(names):
    shared = set.intersection(
        *[
            {
                name.removeprefix(d.model(size, ""))
                for name in names
                if name.startswith(d.model(size, ""))
            }
            for size in d.SIZES
        ]
    )
    keep = shared - {*ADAPT, *UNIT, "ctl_observe_s42"}
    if len(shared) != 25 or len(keep) != 18:
        raise ValueError("Changed set of possible references")
    return sorted(keep)


def reduce(v, variant, train):
    """Map batch by twelve measurements to batch by channels by suites."""
    w = v.reshape(len(v), 2, 6)
    if variant == "accuracy":
        return w[:, :1]
    if variant == "length":
        return w[:, 1:]
    if variant == "mean_acc":
        return w[:, :1].mean(axis=2, keepdims=True)
    if variant == "mean_log":
        return w[:, 1:].mean(axis=2, keepdims=True)
    if variant == "center":
        return w - w.mean(axis=2, keepdims=True)
    if variant.startswith("drop_"):
        k = d.DOMAINS.index(variant[5:])
        return w[:, :, np.arange(6) // 2 != k]
    if variant.startswith("cross_"):
        k = int((variant == "cross_forward") != train)
        return w[:, :, k::2]
    if variant != "full":
        raise ValueError("Unrecognized view")
    return w


def decide(template, changes, variant):
    """For the binary switch the three templates are zero, +t and -t."""
    t = reduce(template, variant, True)
    v = reduce(changes, variant, False)
    power = (t * t).sum(axis=-1)
    if np.any(power <= 0):
        raise ValueError("Degenerate template")
    z = ((v * t).sum(axis=-1) / power).mean(axis=1)
    # -2 denotes equality of two distinct classes.
    return np.where(
        np.abs(abs(z) - 0.5) < predict.TOL, -2, np.where(abs(z) < 0.5, 0, np.sign(z))
    ).astype(int)


def experiment(names, get, cap, kind, reference, variant="full", rival=None):
    """Fit on the third size, then label all same-seed combinations at both others."""

    def v(size, k):
        return get((names.index(d.model(size, k)), cap))

    matched, changed = [], []
    details = []
    for a, b in combinations(d.SIZES, 2):
        (source,) = set(d.SIZES) - {a, b}
        if reference in ("average", "median"):
            aggregate = np.mean if reference == "average" else np.median
            anchor = aggregate([v(b, r) - v(a, r) for r in eligible(names)], axis=0)
        elif reference == "none":
            anchor = 0.0
        else:
            anchor = v(b, reference) - v(a, reference)
        fit = (UNIT, ADAPT)
        query = (UNIT, ADAPT)
        if kind == "imitator":
            query = (UNIT[:1], (rival,))
        if kind == "specific":
            query = ((rival,), ADAPT[:1])
            fit = query
        for seed in range(len(query[0])):
            trainer = [
                v(source, t) - v(source, u)
                for n, (u, t) in enumerate(zip(*fit, strict=True))
                if not (variant.startswith("cross_") and n == seed)
            ]
            difference = np.mean(trainer, axis=0)
            for j, k in product(range(2), repeat=2):
                shift = v(b, query[k][seed]) - v(a, query[j][seed]) - anchor
                result = decide(difference, shift, variant)
                target = k - j
                flag = result == target
                (changed if target else matched).append(flag)
                details.append(
                    dict(
                        cap=d.CAPS[cap],
                        test=kind,
                        reference=reference,
                        view=variant,
                        alternative=rival or "",
                        fit=source,
                        left=a,
                        right=b,
                        start=query[j][seed],
                        end=query[k][seed],
                        expected=target,
                        predicted=int(result[0]),
                        bootstrap_correct=float(flag[1:].mean()),
                    )
                )
    if len(matched) != len(changed):
        raise ValueError("Unbalanced switch task")
    return details, np.sum(matched, axis=0), np.sum(changed, axis=0)


def summarize(cap, kind, ref, variant, rival, details, matched, changed):
    return dict(
        cap=d.CAPS[cap],
        test=kind,
        reference=ref,
        view=variant,
        alternative=rival or "",
        n=len(details),
        same_correct=int(matched[0]),
        direction_correct=int(changed[0]),
        **interval(100 * (matched + changed) / len(details)),
    )


def run(names, grades, lengths):
    table = []
    rows = []
    gain = []
    get = limits.observations(names, grades, lengths)
    for cap in range(2):
        jobs = [
            ("reference", r, "full", None) for r in ["none", *eligible(names), "average", "median"]
        ]
        jobs.extend(("observable", PRIMARY, r, None) for r in ALT)
        jobs.extend((kind, PRIMARY, "full", r) for r in FIXED for kind in ("imitator", "specific"))
        correct = {}
        for kind, ref, variant, rival in jobs:
            details, s, c = experiment(names, get, cap, kind, ref, variant, rival)
            table.append(summarize(cap, kind, ref, variant, rival, details, s, c))
            rows.extend(details)
            if kind in ("reference", "observable"):
                correct[ref if kind == "reference" else variant] = 100 * (s + c) / len(details)
        for k in ("base", "none", "mean_acc", "mean_log"):
            gain.append(
                dict(cap=d.CAPS[cap], relative_to=k, **interval(correct[PRIMARY] - correct[k]))
            )
    return rows, table, gain
