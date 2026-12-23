"""Post hoc direction and no-change controls on the two factorial grids."""

from itertools import permutations, product

import numpy as np

from experiments.identify import predict

from . import changes, scale
from . import design as d

LABELS = (
    "math_up",
    "instruction_up",
    "math_down",
    "instruction_down",
    "same",
    "math_up_instruction_down",
    "both_up",
    "math_down_instruction_up",
    "both_down",
)


def task(profiles, cap):
    """Keep one direction per known edge. The opposite directions are redundant by symmetry."""
    xs = []
    seeds = []
    extras = []
    for size in range(2):
        v = profiles[cap, size]
        xs.append(
            np.stack([v[changes.ROLES[j]] - v[changes.ROLES[i]] for i, j in changes.EDGES], axis=1)
        )
        seeds.append(
            np.stack(
                [
                    v[b] - v[a]
                    for roles in d.src.PANEL["weight"].values()
                    for a, b in permutations(roles, 2)
                ],
                axis=1,
            )
        )
        extras.append(
            np.stack(
                [
                    v[changes.ROLES[3]] - v[changes.ROLES[0]],
                    v[changes.ROLES[1]] - v[changes.ROLES[2]],
                ],
                axis=1,
            )
        )
    return xs, seeds, extras


def fit(values, train, select, view):
    x, y = values[select], train[select]
    spec = {"all": slice(None), "math": [0], "code": [1], "instruction": [2]}[view]
    template = y.reshape(len(y), 2, 2, 3).mean(axis=2)[..., spec]
    signed = np.concatenate((template, -template), axis=1)
    directions = np.concatenate((signed, np.zeros_like(signed[:, :1])), axis=1)
    diagonals = np.stack((template[:, 0] - template[:, 1], template[:, 0] + template[:, 1]), axis=1)
    expanded = np.concatenate((directions, diagonals, -diagonals), axis=1)
    return {
        "include_both": d.nearest(x[..., spec], expanded),
        "named_increases": d.nearest(x[..., spec], template),
        "unknown_direction": d.nearest(x[..., spec], signed),
        "allow_same": d.nearest(x[..., spec], directions),
    }


def run(boot=d.BOOT):
    names, blocks = d.records.read_grades(d.src.RESULTS / d.records.RAW)
    data = predict.suite_means(blocks, boot, d.SEED)
    profiles = {}
    order = (
        list(changes.ROLES)
        + list(d.src.PANEL["weight"]["unit"][1:])
        + list(d.src.PANEL["weight"]["adaptive"])
    )
    order = list(dict.fromkeys(order))
    for c, i in product(range(2), repeat=2):
        get = changes.by_size(data, names, c, d.SIZES[i])
        profiles[c, i] = {r: get(r) for r in order}
    tables = [task(profiles, c) for c in range(2)]
    detail, summary = [], []
    for cap, fit_at in product([0, 1], repeat=2):
        xs, controls, extra = tables[cap]
        training = tables[fit_at][0][::-1]
        for view in ("all", "math", "code", "instruction"):
            counts = {}
            for j in range(2):
                for group, values, truth in [
                    ("edges", xs, [0, 0, 1, 1]),
                    ("seed", controls, [4] * 12),
                    ("both", extra, [5, 6]),
                ]:
                    models = fit(values, training, j, view)
                    if group == "edges" and view == "math":
                        models["math_sign"] = np.where(
                            values[j][..., 0] > d.EPS,
                            0,
                            np.where(values[j][..., 0] < -d.EPS, 1, -1),
                        )
                    for condition, pred in models.items():
                        if group == "seed" and condition not in ("allow_same", "include_both"):
                            continue
                        if group == "both" and condition != "include_both":
                            continue
                        correct = pred == np.array(truth)
                        counts.setdefault((group, condition), []).append(correct)
                        for k, ref in enumerate(truth):
                            detail.append(
                                dict(
                                    cap=d.CAPS[cap],
                                    trained=d.CAPS[fit_at],
                                    view=view,
                                    group=group,
                                    setting=condition,
                                    size=d.SIZES[j],
                                    item=k,
                                    label=LABELS[ref],
                                    predicted=d.label(pred[0, k], LABELS),
                                    delta=scale.fmt(values[j][0, k]),
                                    fraction_correct=float(correct[1:, k].mean()),
                                )
                            )
            for (group, case), c in counts.items():
                flags = np.concatenate(c, axis=1)
                summary.append(
                    dict(
                        cap=d.CAPS[cap],
                        trained=d.CAPS[fit_at],
                        view=view,
                        group=group,
                        setting=case,
                        n=flags.shape[1],
                        **d.interval(flags.sum(axis=1)),
                    )
                )
    return detail, summary
