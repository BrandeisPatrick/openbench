"""Post hoc identification checks. No target size contributes to its references."""

from itertools import combinations

import numpy as np

from experiments.shift import measure

from . import data as db

RIVALS = tuple(combinations(range(3), 2))
LABELS = (*db.TYPES, *(db.TYPES[i] + "_minus_" + db.TYPES[j] for i, j in RIVALS))
COLUMNS = (
    "family",
    "target",
    "change",
    "first",
    "masked_first",
    "cosine_first",
    "screen",
    *(name + "_" + key for name in LABELS for key in ("mean", "low", "high")),
    *("masked_" + k for k in db.TYPES),
    *("cosine_" + k for k in db.TYPES),
)


def first(values):
    i = values.argmax()
    return db.TYPES[i] if (values == values[i]).sum() == 1 else "tie"


def decide(scores, w, targets=1):
    """Adjust the three scores and gaps across the specified targets."""
    gaps = [scores[:, i] - scores[:, j] for i, j in RIVALS]
    table = np.column_stack([scores, *gaps])
    report = measure.bootstrap(table, w, len(LABELS) * targets)
    return choose(report), report


def choose(report):
    keep = report[:3, 1] > 0
    for (i, j), (_, low, high) in zip(RIVALS, report[3:], strict=True):
        keep[i] &= low > 0
        keep[j] &= high < 0
    return db.TYPES[keep.argmax()] if keep.any() else "abstain"


def row(family, target, change, table, w):
    scores, t2, r2, masked = np.moveaxis(table, -1, 0)
    decision, result = decide(scores, w)
    denom = np.sqrt(t2.mean(0) * r2.mean(0))
    if (denom <= 0).any():
        raise ValueError("Zero length vector in cosine check")
    cosine = scores.mean(0) / denom
    return (
        family,
        target,
        change,
        first(scores.mean(0)),
        first(masked.mean(0)),
        first(cosine),
        decision,
        *(f"{v:.8f}" for v in np.r_[result.ravel(), masked.mean(0), cosine]),
    )


def all_targets(open_cases, opus_scores):
    for i, size in enumerate(db.SIZES):
        for j, name in enumerate(db.TARGETS):
            yield "Qwen", size, name, open_cases[:, i, j]
    raw = sum(opus_scores[k] for k in db.SIZES) / 3
    table = np.stack(
        [raw, opus_scores["energy_opus"], opus_scores["energy_open"], opus_scores["masked"]],
        axis=-1,
    )
    for j, edge in enumerate(db.EDGES):
        yield "Opus", edge, "unknown", table[:, :, j]


def screening(open_cases, opus_scores, w):
    for target in all_targets(open_cases, opus_scores):
        yield row(*target, w)


def joint(open_cases, w):
    """Sensitivity to adjusting jointly over nine changes with six contrasts each, without nulls."""
    for i, size in enumerate(db.SIZES):
        for j, name in enumerate(db.TYPES):
            scores = open_cases[:, i, j, :, 0]
            label, report = decide(scores, w, len(db.SIZES) * len(db.TYPES))
            for comparison, values in zip(LABELS, report, strict=True):
                yield (size, name, label, comparison, *(f"{v:.8f}" for v in values))


def normalized(table, w):
    """Recompute both norms in each resample before differencing the cosines."""

    def contrasts(cells):
        denom = np.sqrt(cells[..., 1] * cells[..., 2])
        if (denom <= 0).any():
            raise ValueError("Zero length vector in resample")
        values = cells[..., 0] / denom
        return np.column_stack([values, *(values[:, i] - values[:, j] for i, j in RIVALS)])

    mean = contrasts(table.mean(axis=0, keepdims=True))[0]
    draws = (w @ table.reshape(len(table), -1)).reshape(len(w), *table.shape[1:])
    alpha = 0.025 / len(LABELS)
    lo, hi = np.quantile(contrasts(draws), [alpha, 1 - alpha], axis=0)
    report = np.column_stack([mean, lo, hi])
    return choose(report), report


def alternative_rules(open_cases, opus_scores, w):
    """Keep the adjustment per target while changing how we measure similarity."""
    for family, key, change, table in all_targets(open_cases, opus_scores):
        for mode, (label, stats) in (
            ("cosine", normalized(table, w)),
            ("masked", decide(table[..., 3], w)),
        ):
            for comparison, values in zip(LABELS, stats, strict=True):
                yield (mode, family, key, change, label, comparison, *(f"{v:.8f}" for v in values))
