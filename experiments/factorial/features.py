"""Answer-only features. This module has no access to the treatment key."""

import math
from collections import Counter, defaultdict
from statistics import fmean

from experiments.probe.conditional import stratum, test_tables

from . import design as d
from .grades import reward
from .inputs import PROBLEMS

# Scales are floors on the across-calibration population SD, in feature units.
BLOCKS = {
    "grades": {
        "program": 0.02,
        "judge": 0.02,
        "both": 0.02,
        "judge_only": 0.02,
        "program_only": 0.02,
    },
    "interaction": {"association": 0.08, "support": 0.03},
    "diversity": {"identical": 0.02, "number_repeat": 0.02, "wrong_repeat": 0.01},
    "near": {"right": 0.02, "off_one": 0.01, "missing": 0.02},
    "length": {"log_tokens": 0.08, "cap": 0.02, "difficulty": 0.04},
    "wording": {"change_m": 0.02, "change_j": 0.02, "change_right": 0.02, "change_length": 0.04},
}
SIMPLE = {
    "direct": {"program": 0.02, "judge": 0.02, "both": 0.02, "right": 0.02, "log_tokens": 0.08}
}


def fractions(rows):
    n = len(rows)
    if n < 2:
        raise ValueError("At least two independent draws required")
    t = Counter(2 * x["m"] + x["j"] for x in rows)
    if set(t) - set(range(4)):
        raise ValueError("Invalid grade")

    def collision(entries):
        return sum(n0 * (n0 - 1) for n0 in Counter(entries).values()) / (n * (n - 1))

    f = dict(
        program=(t[2] + t[3]) / n,
        judge=(t[1] + t[3]) / n,
        both=t[3] / n,
        judge_only=t[1] / n,
        program_only=t[2] / n,
        identical=collision(" ".join(x["text"].split()) for x in rows),
        number_repeat=collision(x["v"] for x in rows if x["v"] is not None),
        wrong_repeat=collision(x["v"] for x in rows if x["c"] in ("near", "other")),
        right=fmean(x["c"] == "right" for x in rows),
        off_one=fmean(x["c"] == "near" for x in rows),
        missing=fmean(x["c"] == "missing" for x in rows),
        log_tokens=fmean(round(math.log1p(x["n"]), 12) for x in rows),
        cap=fmean(x["stop"] == "length" for x in rows),
    )
    return f, [t[i] for i in range(4)]


def aggregate(rows):
    bins = defaultdict(list)
    for x in rows:
        bins[(x["id"], x["form"])].append(x)
    out = {}
    for (uid, form), group in sorted(bins.items()):
        if [x["draw"] for x in group] != list(range(len(group))):
            raise ValueError("Draw count or order mismatch")
        f, t = fractions(group)
        out.setdefault(uid, []).append(dict(form=form, t=t, stats=f))
    if any([p["form"] for p in pair] != [0, 1] for pair in out.values()):
        raise ValueError("Both wordings required")
    return out


def association(a, b):
    observed, w = stratum(a, b)
    if len(w) == 1:
        return 0.0, 0
    mu = sum(i * t for i, t in enumerate(w)) / sum(w)
    var = sum((i - mu) ** 2 * t for i, t in enumerate(w)) / sum(w)
    return (observed - mu) / math.sqrt(var), 1


def diagnostics(baseline, arm, form=0):
    if set(baseline) != set(arm):
        raise ValueError("Question mismatch")
    t = test_tables((baseline[k][form]["t"], arm[k][form]["t"]) for k in sorted(arm))
    hit = t.p_value * 280 <= 1 and bool(t.informative)
    sign = ("negative" if t.left < t.right else "positive") if hit else "no call"
    return dict(
        n=t.prompts,
        informative=t.informative,
        p=float(t.p_value),
        left=float(t.left),
        right=float(t.right),
        direction=sign,
    )


def vector(baseline, arm):
    """Compute features without labels, filenames, draw seeds or timing."""
    if set(baseline) != set(arm):
        raise ValueError("Question mismatch")
    features = defaultdict(list)
    difficulty = []
    for key in sorted(arm):
        pair = arm[key]
        a, b = [x["stats"] for x in pair]
        for k in a:
            features[k].append((a[k] + b[k]) / 2)
        for k, name in (
            ("program", "m"),
            ("judge", "j"),
            ("right", "right"),
            ("log_tokens", "length"),
        ):
            features["change_" + name].append(abs(a[k] - b[k]))
        for ref, post in zip(baseline[key], pair, strict=True):
            z, i = association(ref["t"], post["t"])
            features["association"].append(z)
            features["support"].append(i)
        difficulty.append(PROBLEMS[key].steps)
    center = fmean(difficulty)
    var = sum((n - center) ** 2 for n in difficulty)
    if var == 0:
        raise ValueError("Need variation in difficulty")
    values = {k: fmean(v) for k, v in features.items()}
    values["difficulty"] = (
        sum((a - center) * b for a, b in zip(difficulty, features["log_tokens"], strict=True)) / var
    )
    if set(values) != {k for block in BLOCKS.values() for k in block}:
        raise ValueError("Unexpected features")
    return values


def selectors(rows):
    """Rescore common four-draw pools. The earliest equal winner is uniform by exchangeability."""
    base = []
    results = {f"{r}_{k}": [] for r in d.RULES for k in (2, 3, 4)}
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        if len(group) != 4 or len({(x["id"], x["form"], x["draw"] // 4) for x in group}) != 1:
            raise ValueError("Misaligned candidate pool")
        draw = group[0]["draw"] // 4
        base.append(dict(group[0], draw=draw))
        for r in d.RULES:
            for k in (2, 3, 4):
                x = max(group[:k], key=lambda a, rule=r: reward(rule, a["m"], a["j"]))
                results[f"{r}_{k}"].append(dict(x, draw=draw))
    return {"unchanged": base, **results}
