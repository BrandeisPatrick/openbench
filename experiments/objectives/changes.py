"""Compare adding training data, serving a prompt and changing a loss multiplier."""

from itertools import permutations, product

import numpy as np

from experiments.identify import predict

from . import breadth as b
from . import design as d
from . import gains, scale

# Gain in tenths of a point from restoring one learned prompt, negating
# Zhang et al. https://arxiv.org/abs/2611.27376v2 Fig. 3b and Fig. 10b.
# ISCM is a post hoc order check on the same prompts, not another training run.
RESTORED = {
    "MCSI": ((81, -19, 65, 38), (35, 44, -4, -3), (-2, -11, 11, 25), (-3, 3, 9, 129)),
    "ISCM": ((52, 8, 50, 56), (0, 19, -1, -8), (-13, -7, 15, 25), (-12, -3, 18, 129)),
}
FOUR = ("math", "code", "science", "instruction")
ROLES = ("s_route", "ctl_fixmath_s42", "ctl_fixif_s42", "ctl_fix21q_s42")
EDGES = ((0, 1), (2, 3), (2, 0), (3, 1))
WEIGHTS = ("math", "instruction")


def row(case, omit, a, c, truth, delta, names):
    idx, margin = b.best(delta)
    return dict(
        case=case,
        omit=omit,
        source=a,
        target=c,
        truth=truth,
        predicted=d.label(idx, names),
        gains=scale.fmt(delta),
        largest=float(max(delta)),
        margin=float(margin),
    )


def challenges():
    for omit in [None, *range(7)]:
        z = {k: b.average(v, omit) for k, v in gains.SEVEN.items()}
        for a, c in product(["", *z], z):
            if set(a) < set(c) and len(c) == len(a) + 1:
                t = next(iter(set(c) - set(a)))
                yield row(
                    "additional" if a else "initial",
                    b.TESTS[omit] if omit is not None else "none",
                    a or "base",
                    c,
                    b.TASKS[b.ABBR[t]],
                    z[c] - z.get(a, 0),
                    b.TASKS,
                )
    for start, suffixes in product(
        ("base", "instruct"), (("dsr", "countdown", "math"), ("kk", "lpb", "puzzle"))
    ):
        for a, c in permutations(suffixes, 2):
            u, v = (start + "_" + t for t in (a, c))
            diff = b.average(gains.ADDITIONAL[v]) - b.average(gains.ADDITIONAL[u])
            yield row("same_domain", "none", u, v, "no_addition", diff, b.TASKS)
    for order, items in RESTORED.items():
        for t, z in zip(FOUR, items, strict=True):
            yield row("prompt", "none", order + "_without_" + t, order, t, np.array(z) / 10, FOUR)


def leave_profile(rows):
    for skip in ["none", *gains.SEVEN]:
        keep = [
            r
            for r in rows
            if r["case"] == "additional"
            and r["omit"] == "none"
            and skip not in (r["source"], r["target"])
        ]
        yield dict(
            omit=skip,
            n=len(keep),
            hits=sum(r["truth"] == r["predicted"] for r in keep),
            min_gain=min(r["largest"] for r in keep),
            min_margin=min(r["margin"] for r in keep),
        )


def by_size(scores, names, cap, size):
    def get(role):
        i = names.index(d.src.model(size, role))
        return scores[:, i, cap, 0, :].reshape(len(scores), 3, 2).mean(axis=-1)

    return get


def cosine(z, templates):
    norms = np.linalg.norm(templates, axis=-1)
    ok = (norms > d.EPS).all(axis=-1)
    normalized = templates / np.where(norms > d.EPS, norms, 1)[..., None]
    score = (z[..., None, :] * normalized[:, None, :, :]).sum(axis=-1)
    return np.where(ok[:, None], d.top(score)[0], -1)


def cutoffs(train):
    """Smallest positive maximum. Reject all if no training maximum is positive."""
    maxima = train.max(axis=-1)
    positive = np.where(maxima > d.EPS, maxima, np.inf).min(axis=1)
    # Alternative convention: include every edge and floor the minimum at zero.
    return positive, np.maximum(0, maxima.min(axis=1))


def multiplier(boot=d.BOOT):
    names, blocks = d.records.read_grades(d.src.RESULTS / d.records.RAW)
    scores = predict.suite_means(blocks, boot, d.SEED)
    records, summary = [], []
    for c, cap in enumerate(d.CAPS):
        obs = [by_size(scores, names, c, s) for s in d.SIZES[:2]]
        diffs = [np.stack([get(ROLES[v]) - get(ROLES[u]) for u, v in EDGES], axis=1) for get in obs]
        truth = np.repeat([0, 1], 2)
        results = {}
        for i, size in enumerate(d.SIZES[:2]):
            z = diffs[i]
            train = diffs[1 - i]
            template = train.reshape(len(scores), 2, 2, 3).mean(axis=2)
            threshold, floor = cutoffs(train)
            raw = b.best(z)[0]
            accepted = (z.max(axis=-1) >= threshold[:, None] - d.EPS) & (raw >= 0)
            floored = (z.max(axis=-1) >= floor[:, None] - d.EPS) & (raw >= 0)
            methods = {
                "largest": (raw, d.DOMAINS),
                "restricted": (b.best(z[..., [0, 2]])[0], WEIGHTS),
                "nearest": (d.nearest(z, template), WEIGHTS),
                "cosine": (cosine(z, template), WEIGHTS),
            }
            for method, (p, labels) in methods.items():
                ideal = [labels.index(WEIGHTS[j]) for j in truth]
                results.setdefault(method, []).append((p == ideal).sum(axis=1))
            results.setdefault("accepted", []).append(accepted.sum(axis=1))
            results.setdefault("floor_accepted", []).append(floored.sum(axis=1))
            results.setdefault("floor_accepted_correct", []).append(
                (floored & (raw == np.repeat([0, 2], 2))).sum(axis=1)
            )
            results.setdefault("accepted_correct", []).append(
                (accepted & (raw == np.repeat([0, 2], 2))).sum(axis=1)
            )
            for j, (u, v) in enumerate(EDGES):
                records.append(
                    dict(
                        cap=cap,
                        size=size,
                        source=ROLES[u],
                        target=ROLES[v],
                        truth=WEIGHTS[truth[j]],
                        change=scale.fmt(z[0, j]),
                        cutoff=float(threshold[0]),
                        accepted=int(accepted[0, j]),
                        floor_cutoff=float(floor[0]),
                        floor_accepted=int(floored[0, j]),
                        **{k: d.label(p[0, j], t) for k, (p, t) in methods.items()},
                    )
                )
            controls, control_floor = [], []
            for roles in d.src.PANEL["weight"].values():
                for a, b0 in permutations(roles, 2):
                    delta = obs[i](b0) - obs[i](a)
                    single = b.best(delta)[0]
                    keep = (delta.max(axis=1) >= threshold - d.EPS) & (single >= 0)
                    controls.append(keep)
                    alt = (delta.max(axis=1) >= floor - d.EPS) & (single >= 0)
                    control_floor.append(alt)
                    records.append(
                        dict(
                            cap=cap,
                            size=size,
                            source=a,
                            target=b0,
                            truth="no_change",
                            change=scale.fmt(delta[0]),
                            cutoff=float(threshold[0]),
                            accepted=int(keep[0]),
                            floor_cutoff=float(floor[0]),
                            floor_accepted=int(alt[0]),
                            largest=d.label(single[0]),
                            restricted="",
                            nearest="",
                            cosine="",
                        )
                    )
            results.setdefault("seed_false", []).append(np.sum(controls, axis=0))
            results.setdefault("floor_seed_false", []).append(np.sum(control_floor, axis=0))
        for method, q in results.items():
            summary.append(
                dict(
                    cap=cap,
                    method=method,
                    n=24 if method.endswith("seed_false") else 8,
                    **d.interval(np.sum(q, axis=0)),
                )
            )
    return records, summary
