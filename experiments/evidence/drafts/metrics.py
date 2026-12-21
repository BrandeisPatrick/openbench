"""Prespecified follow-up on a common bank of calculations, with fixed scoring rules."""

import numpy as np

from .. import rule
from .design import WRITERS

CHECKS = ("all", "pos0", "pos1", "pos2", "seed0", "seed1", "relaxed")
# The original response to advice was smaller for MOPD. Subtract student from mixed RL.
PAIRS = tuple((b, a) for a, b in (*rule.TARGETS, *rule.SHAMS) if b.endswith("_mix"))
STEPS = tuple(
    (f"{g}_{current}", f"{g}_{prior}")
    for g in ("tu", "ol")
    for current, prior in (("dpo", "sft"), ("rlvr", "dpo"))
)


def choice(q, category):
    if q.missing or category not in (0, 1, 2, 3):
        raise ValueError("Require a complete prompt and a known response category")
    return int(category != q.high) if category < 2 else category


def rates(panel, subset="all"):
    """Counts per template, answer rotation and draw block. Higher tracking is better."""
    if subset not in CHECKS or panel.shape != (24, 3, 2, 11):
        raise ValueError("Unexpected reader panel")
    if np.any(panel < 0) or any(
        np.any(panel[..., start : start + 4].sum(axis=-1) != 8) for start in (0, 4)
    ):
        raise ValueError("Incomplete choice counts")
    if np.any(panel[..., 8] > np.minimum(panel[..., 3], panel[..., 7])):
        raise ValueError("Capped choice recorded as valid")
    if subset.startswith("pos"):
        j = int(subset[-1])
        panel = panel[:, j : j + 1]
    if subset.startswith("seed"):
        j = int(subset[-1])
        panel = panel[:, :, j : j + 1]
    idx = 4 if subset == "relaxed" else 0
    counts = panel.sum(axis=(1, 2), dtype=np.int64)
    right, rival, unknown, invalid = counts[:, idx : idx + 4].T / (
        8 * panel.shape[1] * panel.shape[2]
    )
    return {
        "tracking": right - rival,
        "right": right,
        "rival": rival,
        "unknown": unknown,
        "invalid": invalid,
    }


def influence(data, reader, subset="all", writer=None):
    """Half of matched minus swapped tracking. Keep both versions of every draft."""
    pool = WRITERS[reader[:2]] if writer is None else (writer,)
    pairs = [[rates(data[reader, w, k], subset) for k in ("matched", "swapped")] for w in pool]
    gap = np.mean([(m["tracking"] - x["tracking"]) / 2 for m, x in pairs], axis=0)
    radius = np.mean([(m["invalid"] + x["invalid"]) / 2 for m, x in pairs], axis=0)
    return gap, radius


def contrast(data, first, second):
    """Both readers face precisely the same calculations, including their own."""
    if (first, second) not in PAIRS:
        raise ValueError("Unspecified reader comparison")
    x, ux = influence(data, first)
    y, uy = influence(data, second)
    gap = x - y
    worst = (gap - ux - uy).mean()
    best = (gap + ux + uy).mean()
    conditions = {
        s: (influence(data, first, s)[0] - influence(data, second, s)[0]).mean() for s in CHECKS[1:]
    }
    for w in WRITERS[first[:2]]:
        a = influence(data, first, writer=w)[0]
        b = influence(data, second, writer=w)[0]
        conditions[w.split("_")[1] + "_drafts"] = (a - b).mean()
    passed = bool(rule.paired(gap)[1] > rule.MARGIN and worst > 0 and min(conditions.values()) > 0)
    return gap, dict(**conditions, invalid_min=worst, invalid_max=best, passed=passed)


def decompose(matrix, a, b):
    """Return self, writer, reader effects. Indices run reader first, writer second."""
    aa, ab, ba, bb = (matrix[key] for key in ((a, a), (a, b), (b, a), (b, b)))
    writing = (aa - ab + ba - bb) / 2
    reading = (aa - ba + ab - bb) / 2
    if not np.allclose(writing + reading, aa - bb, atol=1e-12, rtol=0):
        raise ValueError("Decomposition does not recover total difference")
    return dict(own=aa - bb, writing=writing, reading=reading)
