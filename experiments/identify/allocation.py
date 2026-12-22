"""Two different allocations of 860 calls per observed endpoint."""

import itertools

import numpy as np

from . import companions as comp
from . import design as d
from . import predict
from .specificity import ADAPT, UNIT

PLAN = "5ee7aac85a1e1b9d83c98e71cf334d9a2dce93c1"
PLAN_HASH = "f3e8830799b4fc0b40b5196d16824b5b8c6694301c30369c20d3a22b2f91f2d3"


def subset(rng, b):
    picks = np.argpartition(rng.random((b, 150)), 109, axis=1)[:, :110]
    reps = np.full((b, 150), 5)
    np.put_along_axis(reps, picks, 6, axis=1)
    return reps.reshape(b, 6, 25)


def measurements(names, raw, tokens, trials):
    roles = (*UNIT, *ADAPT, "base", comp.PRIMARY)
    models = [d.model(s, k) for s in d.SIZES for k in roles]
    cols = [names.index(m) for m in models]
    rng = np.random.default_rng(d.SEED + 5)
    many = np.empty((trials, len(cols), 6, 2))
    few = np.empty((trials, len(cols), 6, 3))
    for z in range(0, trials, 50):
        b = min(50, trials - z)
        repeated = subset(rng, b)
        for j, (s, (n, draws)) in enumerate(d.SUITES.items()):
            chosen = np.argsort(rng.random((b, n)), axis=1)[:, :25]
            k = repeated[:, j, :, None]
            for channel in range(2):
                counts = raw[s][:, 0, channel][:, cols].astype(int)[chosen]
                sampled = rng.hypergeometric(counts, draws - counts, k)
                many[z : z + b, :, j, channel] = 100 * (sampled / k).mean(axis=1)
                few[z : z + b, :, j, channel] = (100 / draws) * counts[:, :5].mean(axis=1)
            length = tokens[s][:, 0][:, cols][chosen[:, :5]].mean(axis=1) / draws
            few[z : z + b, :, j, 2] = np.log(length)
    return models, many, few


def score(names, raw, tokens, grades, lengths, trials=d.BOOT):
    models, many, few = measurements(names, raw, tokens, trials)

    def vectors(m, design, view):
        ix, idx = names.index(m), models.index(m)
        estimates = few if design == "concentrated" else many
        if view == "length":
            return np.log(lengths[0, ix, 0]), few[:, idx, :, 2]
        if view == "combined":
            return np.stack([grades[0, ix, 0, 0], np.log(lengths[0, ix, 0])]), np.take(
                few[:, idx], [0, 2], axis=2
            ).transpose(0, 2, 1)
        channel = int(view == "caps")
        return grades[0, ix, 0, channel], estimates[:, idx, :, channel]

    for design in ("broad", "concentrated"):
        choices = ["accuracy", "caps"]
        if design == "concentrated":
            choices.extend(["length", "combined"])
        for view in choices:
            outcomes = {m: vectors(m, design, view) for m in models}
            for anchor in ("none", "base", comp.PRIMARY):
                same = []
                switch = []
                for a, b in itertools.combinations(d.SIZES, 2):
                    (train,) = set(d.SIZES) - {a, b}
                    t = np.mean(
                        [
                            outcomes[d.model(train, y)][0] - outcomes[d.model(train, x)][0]
                            for x, y in zip(UNIT, ADAPT, strict=True)
                        ],
                        axis=0,
                    )
                    w = t.reshape(-1, 6)
                    norm = np.linalg.norm(w, axis=1, keepdims=True)
                    if (norm == 0).any():
                        raise ValueError("Empty contrast")
                    p = (w / norm).ravel()
                    proto = np.stack([-p, np.zeros_like(p), p])
                    baseline = (
                        0.0
                        if anchor == "none"
                        else (outcomes[d.model(b, anchor)][1] - outcomes[d.model(a, anchor)][1])
                    )
                    for i, j, k in itertools.product(range(2), range(2), range(3)):
                        y = outcomes[d.model(b, (UNIT, ADAPT)[j][k])][1]
                        x = outcomes[d.model(a, (UNIT, ADAPT)[i][k])][1]
                        obs = (y - x - baseline).reshape(trials, -1, 6) / norm
                        labels, _ = predict.classify(obs.reshape(trials, -1), proto)
                        (same if i == j else switch).append(labels - 1 == j - i)
                rates = 100 * np.mean(same + switch, axis=0)
                lo, hi = np.quantile(rates, [0.025, 0.975], method="inverted_cdf")
                yield dict(
                    design=design,
                    view=view,
                    reference=anchor,
                    items=150 if design == "broad" else 30,
                    calls=860,
                    repeats=trials,
                    no_alarm=100 * float(np.mean(same)),
                    directions=100 * float(np.mean(switch)),
                    average=float(rates.mean()),
                    low=float(lo),
                    high=float(hi),
                )


def volume(names, lengths):
    keep = [names.index(d.model(s, t)) for s in d.SIZES for t in (*UNIT, *ADAPT, comp.PRIMARY)]
    actual = lengths[0, keep, 0, :]
    for design, counts in [
        ("broad", np.full(6, 860 / 6)),
        ("concentrated", np.array([5 * r for _, r in d.SUITES.values()])),
    ]:
        by_model = actual @ counts
        yield dict(
            design=design,
            models=len(keep),
            calls=round(counts.sum()),
            math_calls=float(sum(counts[:2])),
            output_tokens=float(by_model.mean()),
            min_output=float(by_model.min()),
            max_output=float(by_model.max()),
        )
