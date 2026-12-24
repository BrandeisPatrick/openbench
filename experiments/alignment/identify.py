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


def decide(scores, w):
    """Require positive score and positive gaps to both rivals, adjusted per target."""
    gaps = [scores[:, i] - scores[:, j] for i, j in RIVALS]
    table = np.column_stack([scores, *gaps])
    report = measure.bootstrap(table, w, len(LABELS))
    keep = report[:3, 1] > 0
    for (i, j), (_, low, high) in zip(RIVALS, report[3:], strict=True):
        keep[i] &= low > 0
        keep[j] &= high < 0
    label = db.TYPES[keep.argmax()] if keep.any() else "abstain"
    return label, report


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


def screening(open_cases, opus_scores, w):
    for i, size in enumerate(db.SIZES):
        for j, name in enumerate(db.TARGETS):
            yield row("Qwen", size, name, open_cases[:, i, j], w)
    raw = sum(opus_scores[k] for k in db.SIZES) / 3
    table = np.stack(
        [raw, opus_scores["energy_opus"], opus_scores["energy_open"], opus_scores["masked"]],
        axis=-1,
    )
    for j, edge in enumerate(db.EDGES):
        yield row("Opus", edge, "unknown", table[:, :, j], w)
