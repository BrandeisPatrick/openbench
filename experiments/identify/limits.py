"""Distinguish a change in feedback from extra output tokens on the same weights.

Sequence order in each quartet: unit low/high, adaptive low/high.
Only accuracy differences and log ratios of mean lengths enter prediction.
"""

import itertools
from collections import defaultdict

import numpy as np

from . import design as d
from .predict import TOL, classify, squared
from .specificity import ADAPT, FIXED, UNIT, interval

STATES = ((0, -1), (0, 1), (1, -1), (1, 1))
DIRECTIONS = tuple(itertools.product((-1, 0, 1), repeat=2))
NULL = (0, 0)
MORE = (0, 1)
ADAPTIVE = (1, 0)
BOTH = (1, 1)
OFFSET = (1, -1)
UNRESOLVED = -1
MEASURES = ("accuracy", "length", "combined")


def direction(i, j):
    return (STATES[j][0] - STATES[i][0], (STATES[j][1] - STATES[i][1]) // 2)


def token_means(scores, boot=d.BOOT, seed=d.SEED):
    """Use the exact same problem index draws as predict.suite_means."""
    rng = np.random.default_rng(seed)
    nmodels = scores[next(iter(d.SUITES))].shape[-1]
    out = np.empty((boot + 1, nmodels, 2, len(d.SUITES)))
    for j, (s, (n, draws)) in enumerate(d.SUITES.items()):
        x = scores[s]
        if x.shape != (n, 2, nmodels) or x.min() <= 0:
            raise ValueError("Invalid lengths")
        y = x.transpose(0, 2, 1).reshape(n, -1)
        out[0, :, :, j] = y.mean(axis=0).reshape(nmodels, 2) / draws
        for start in range(1, boot + 1, 250):
            block = out[start : start + 250, :, :, j]
            hist = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
            block[:] = (hist @ y).reshape(block.shape) / (draws * n)
    return out


def quartet(names, size, seed):
    ids = [names.index(d.model(size, role)) for role in (UNIT[seed], ADAPT[seed])]
    return [(idx, c) for idx in ids for c in (1, 0)]


def observations(names, grades, lengths):
    if grades.shape[:3] != lengths.shape[:3] or grades.shape[-1] != lengths.shape[-1]:
        raise ValueError("Unpaired grade and length data")
    if tuple(d.CAPS) != (16384, 8192) or len(names) != grades.shape[1]:
        raise ValueError("Wrong size or cap order")

    def get(pt):
        i, c = pt
        return np.concatenate([grades[:, i, c, 0], np.log(lengths[:, i, c])], axis=1)

    return get


def prototypes(names, get, size):
    """All four states have the same six training blocks. Average before differencing."""
    if size not in d.SIZES:
        raise ValueError("Unknown size")
    return fit(names, get, [s for s in d.SIZES if s != size])


def fit(names, get, sizes):
    if not sizes or len(set(sizes)) != len(sizes) or not set(sizes) < set(d.SIZES):
        raise ValueError("Use a nonempty, proper subset of sizes")
    states = []
    for s in sizes:
        for seed in range(3):
            states.append(np.stack([get(pt) for pt in quartet(names, s, seed)], axis=1))
    means = np.mean(states, axis=0)
    pairs = list(itertools.permutations(range(4), 2))
    template = np.stack([means[:, j] - means[:, i] for i, j in pairs], axis=1)
    labels = [direction(i, j) for i, j in pairs]
    return template, labels


def scale(template, measure):
    """RMS norm per channel learned strictly from the twelve nonzero training templates."""
    if measure == "accuracy":
        return np.array([[1.0] * 6 + [0.0] * 6])
    if measure == "length":
        return np.array([[0.0] * 6 + [1.0] * 6])
    if measure != "combined":
        raise ValueError("Unknown measurement")
    den = np.sqrt(np.square(template).reshape(len(template), 12, 2, 6).sum(axis=3).mean(axis=1))
    if np.any(den <= TOL):
        raise ValueError("Zero training scale")
    return np.repeat(1 / den, 6, axis=1)


def full_predict(x, t, labels):
    """Resolve ties only if all minimizers imply the same two changes."""
    cost = squared(x[:, None], t)
    best = cost.argmin(axis=1)
    codes = np.array([DIRECTIONS.index(k) for k in labels])
    assigned = codes[best]
    tied = cost <= cost.min(axis=1, keepdims=True) + TOL
    different = (codes[None, :] != assigned[:, None]) & tied
    return np.where(different.any(axis=1), UNRESOLVED, assigned)


def test_pairs(names, size):
    """Yield one copy of each unordered pair, orienting changes as in the recorded plan."""

    def pid(role):
        return names.index(d.model(size, role))

    kinds = {ADAPTIVE: "reweight", MORE: "limit", BOTH: "both_up", OFFSET: "opposed"}
    for seed in range(3):
        q = quartet(names, size, seed)
        for i, j in itertools.combinations(range(4), 2):
            key = direction(i, j)
            yield "core", kinds[key], q[i], q[j], key
    for name in names:
        if name.startswith(d.model(size, "")) and name not in {
            d.model(size, role) for role in (*UNIT, *ADAPT)
        }:
            idx = names.index(name)
            yield "check", "other_limit", (idx, 1), (idx, 0), MORE
    for fixed in FIXED:
        yield "check", "fixed", (pid(UNIT[0]), 0), (pid(fixed), 0), NULL
    for roles in (UNIT, ADAPT):
        for a, b in itertools.combinations(roles, 2):
            yield "check", "reseed", (pid(a), 0), (pid(b), 0), NULL
        yield "check", "longer", (pid(roles[0]), 0), (pid(roles[0] + "160"), 0), NULL
    yield "check", "rerun", (pid(UNIT[0]), 0), (pid("ctl_observe_s42"), 0), NULL


def binary_prototypes(t, labels):
    """For the restricted test, only the high-cap reweighting and two cap increases."""
    pairs = list(itertools.permutations(range(4), 2))
    a = t[:, pairs.index((1, 3))]
    b = t[:, [i for i, k in enumerate(labels) if k == MORE]].mean(axis=1)
    return np.stack([a, b], axis=1)


def describe(code):
    if int(code) == UNRESOLVED:
        return "unresolved", "unresolved"
    w, c = DIRECTIONS[int(code)]
    return {1: "adaptive", 0: "same", -1: "unit"}[w], {1: "up", 0: "same", -1: "down"}[c]


def run(names, grades, lengths):
    """Score all identity-masked vectors, then evaluate against held-out interventions."""
    get = observations(names, grades, lengths)
    hits = defaultdict(list)
    rows = []
    for size in d.SIZES:
        raw, labels = prototypes(names, get, size)
        all_labels = [*labels, NULL]
        for mode in MEASURES:
            weights = scale(raw, mode)
            t = raw * weights[:, None, :]
            all_templates = np.concatenate([t, np.zeros_like(t[:, :1])], axis=1)
            restricted = binary_prototypes(t, labels)
            for arm, group, left, right, truth in test_pairs(names, size):
                change = get(right) - get(left)
                test = change * weights
                pred = full_predict(test, all_templates, all_labels)
                real = DIRECTIONS.index(truth)
                correct = pred == real
                # An unresolved prediction earns no credit, including for a null.
                w_ok = (pred >= 0) & (pred // 3 == real // 3)
                c_ok = (pred >= 0) & (pred % 3 == real % 3)
                for layer in [group, "all"] if arm == "core" else [group]:
                    for label, flag in [("joint", correct), ("training", w_ok), ("budget", c_ok)]:
                        hits[mode, "full", layer, label].append(flag)
                if group in {"reweight", "limit"}:
                    hits[
                        mode,
                        "full",
                        group + ("_long" if left[1] == 0 else "_short")
                        if group == "reweight"
                        else group
                        + (
                            "_adaptive"
                            if names[left[0]] in {d.model(size, t0) for t0 in ADAPT}
                            else "_unit"
                        ),
                        "joint",
                    ].append(correct)
                if group == "limit" or (group == "reweight" and left[1] == 0):
                    pair_label = int(group == "limit")
                    ix, _ = classify(test, restricted)
                    hits[mode, "two", group, "joint"].append(ix == pair_label)
                    if mode == "length":
                        positive = change[:, 6:].mean(axis=1) > 0
                        hits["sign", "two", group, "joint"].append(positive == bool(pair_label))
                wp, cp = describe(pred[0])
                we, ce = describe(real)
                rows.append(
                    dict(
                        view=mode,
                        arm=arm,
                        group=group,
                        size=size,
                        start=names[left[0]],
                        end=names[right[0]],
                        before=d.CAPS[left[1]],
                        after=d.CAPS[right[1]],
                        weighting=we,
                        predicted_weighting=wp,
                        limit=ce,
                        predicted_limit=cp,
                        correct=int(correct[0]),
                        bootstrap_correct=float(np.mean(correct[1:])),
                        average_gain=float(change[0, :6].mean()),
                        log_length_ratio=float(change[0, 6:].mean()),
                    )
                )
    summary = []
    for (mode, menu, group, quantity), batch in hits.items():
        total = np.sum(batch, axis=0)
        summary.append(
            dict(
                view=mode,
                menu=menu,
                group=group,
                quantity=quantity,
                n=len(batch),
                **interval(total),
            )
        )
    return rows, summary
