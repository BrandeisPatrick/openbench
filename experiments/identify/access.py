"""Do task contrasts, paired caps or observable reference checkpoints help transfer?"""

from collections import defaultdict
from itertools import combinations, permutations, product

import numpy as np

from . import design as d
from . import limits, predict
from .specificity import interval

PLAN = "5fe66d475f900b9dce4a691ce5365b5a09fbec69"
PLAN_HASH = "b9813e19068353e61fb898b18ca537e4bed7bbd3825026269caba701f72210a6"
BASIC = ("raw", "center", "two_caps", "initial", "companion")
UNSTABLE = ("switch_up", "switch_down")


def forecast(centers, changes, text):
    """One template per ordered switch and one null. Each label occupies only one row."""
    index = list(permutations(range(len(centers)), 2))
    t = np.stack([centers[j] - centers[i] for i, j in index], axis=1)
    if not text:
        power = (t**2).reshape(len(t), len(index), 2, 6).sum(axis=-1).mean(axis=1)
        if power.min() <= 0:
            raise ValueError("Unidentified channel")
        scale = np.repeat(1 / np.sqrt(power), 6, axis=1)
        t = t * scale[:, None]
    t = np.concatenate([t, np.zeros_like(t[:, :1])], axis=1)
    for z in changes:
        v = z if text else z * scale
        yield predict.classify(v, t)[0]


def recode(labels):
    return [labels[i] + "_to_" + labels[j] for i, j in permutations(range(len(labels)), 2)] + [
        "same"
    ]


def evaluate(arm, task, method, source, a, b, labels, centers, pairs):
    keys = recode(labels)
    results = forecast(centers, (v for _, _, _, v in pairs), arm != "grades")
    for (i, j, seed, _), guesses in zip(pairs, results, strict=True):
        target = "same" if i == j else labels[i] + "_to_" + labels[j]
        ix = keys.index(target)
        ok = guesses == ix
        row = dict(
            arm=arm,
            task=task,
            access=method,
            source=source,
            left=a,
            right=b,
            first=labels[i],
            second=labels[j],
            seed=seed,
            truth=target,
            prediction=predict.name(keys, guesses[0]),
            correct=int(ok[0]),
            resampled=float(ok[1:].mean()),
        )
        detected = (guesses >= 0) & (guesses != len(keys) - 1)
        yield row, ok, detected


def suite_representation(z):
    """Center by subtracting each channel mean across all six suites."""
    v = z.reshape(len(z), 2, 6)
    return (v - v.mean(axis=-1, keepdims=True)).reshape(z.shape)


def grade_results(names, get):
    def value(s, role, cap=0):
        return get((names.index(d.model(s, role)), cap))

    def obs(s, role, method):
        v = value(s, role)
        if method == "center":
            return suite_representation(v)
        if method == "two_caps":
            return v - value(s, role, 1)
        return v

    def anchor(method, s, endpoint, seed):
        if method == "initial":
            return value(s, "base")
        if method == "companion":
            return value(s, "s_manneal")
        if method in UNSTABLE:
            k = endpoint if method == "switch_up" else 1 - endpoint
            return value(s, (limits.UNIT, limits.ADAPT)[k][(seed + 1) % 3])
        return 0.0

    for a, b in combinations(d.SIZES, 2):
        (source,) = set(d.SIZES) - {a, b}
        for task, classes in d.PANEL.items():
            groups = list(classes.values())
            seeds = len(groups[0])
            for method in BASIC + (UNSTABLE if task == "weight" else ()):
                centers = [np.mean([obs(source, r, method) for r in cls], axis=0) for cls in groups]
                pairs = []
                for i, j, seed in product(range(len(groups)), range(len(groups)), range(seeds)):
                    left = obs(a, groups[i][seed], method) - anchor(method, a, 0, seed)
                    right = obs(b, groups[j][seed], method) - anchor(method, b, 1, seed)
                    pairs.append((i, j, 42 + seed, right - left))
                yield from evaluate(
                    "grades", task, method, source, a, b, list(classes), centers, pairs
                )


def text_results(blocks):
    rng = np.random.default_rng(d.SEED + 2)
    h = np.column_stack([rng.multinomial(12, np.full(12, 1 / 12), d.BOOT) for _ in range(4)])
    weights = np.vstack([np.ones(48), h]) / 48
    projects = {"wu": ("q4", "q8"), "smol": ("sm",), "li": ("d2", "d4", "d9")}
    for arm in ("sum", "mean"):
        for method in ("raw", "center", "initial"):
            x = {}
            for g in d.PAIRS["merge"][1]:
                roles = ["student", "average" if g.startswith("d") and arm == "mean" else "merge"]
                for k, r in enumerate(roles):
                    v = blocks[g, r]
                    y = v[:, :, 2:4]
                    if method == "initial":
                        y = y - v[:, :, :2]
                    if method == "center":
                        y = y - y.mean(axis=1, keepdims=True)
                    x[g, k] = weights @ y.reshape(48, -1)
            for a, b in combinations(projects, 2):
                (train,) = set(projects) - {a, b}
                proto = [np.mean([x[g, k] for g in projects[train]], axis=0) for k in range(2)]
                for g, k in product(projects[a], projects[b]):
                    pairs = [(i, j, "", x[k, j] - x[g, i]) for i, j in product(range(2), repeat=2)]
                    yield from evaluate(
                        arm, "text", method, train, g, k, ["student", "merge"], proto, pairs
                    )


def run(names, grades, lengths, blocks):
    rows = []
    scores = defaultdict(lambda: defaultdict(list))
    for batch in (
        grade_results(names, limits.observations(names, grades, lengths)),
        text_results(blocks),
    ):
        for row, ok, any_switch in batch:
            rows.append(row)
            key = row["arm"], row["task"], row["access"]
            v = scores[key]
            if row["truth"] == "same":
                v["same"].append(ok)
            else:
                v["changed"].append(ok)
                v["any"].append(any_switch)
    summary = []
    for (arm, task, method), groups in scores.items():
        recalls = {k: np.mean(v, axis=0) for k, v in groups.items()}
        z = 50 * (recalls["same"] + recalls["changed"])
        baseline = scores[arm, task, "raw"]
        raw = sum(50 * np.mean(baseline[k], axis=0) for k in ("same", "changed"))
        gain = interval(z - raw)
        summary.append(
            dict(
                arm=arm,
                task=task,
                access=method,
                same=len(groups["same"]),
                no_alarm=int(np.sum(groups["same"], axis=0)[0]),
                switched=len(groups["changed"]),
                correct_direction=int(np.sum(groups["changed"], axis=0)[0]),
                any_switch=int(np.sum(groups["any"], axis=0)[0]),
                **interval(z),
                delta=gain["estimate"],
                delta_low=gain["low"],
                delta_high=gain["high"],
            )
        )
    return rows, summary
