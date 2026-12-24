"""Sampling calculations for selectors on observed grade vectors, with no generation."""

import math
from functools import cache
from statistics import mean

import numpy as np

from .collect import encode
from .data import complete, panels, pct
from .selection import choose, joint

BUDGETS = (1, 24, 96, 384)


@cache
def masses(tag, strength, left="program", right="fallback"):
    if not 0 <= strength <= 1:
        raise ValueError("Mixture weight outside [0, 1]")
    raw = complete(panels()[tag])
    denominator = sum(raw.values())
    base = other = up = down = 0.0
    for key, rows in raw.items():
        m, j, _ = key
        event = [a == "0" and b == "1" for a, b in zip(m, j, strict=True)]

        def p(rule, key=key, event=event):
            weights = choose(joint(key)[rule])
            return sum(
                (strength * x + (1 - strength) / len(event)) * e
                for x, e in zip(weights, event, strict=True)
            )

        x, y = p(left), p(right)
        base += x * rows
        other += y * rows
        up += (1 - x) * y * rows
        down += x * (1 - y) * rows
    return tuple(z / denominator for z in (base, other, up, down))


@cache
def binom(n, p):
    """Probability masses through 384 trials, including degenerate rates."""
    if not (0 <= p <= 1) or n < 0:
        raise ValueError("Binomial parameters")
    if p in (0, 1):
        z = np.zeros(n + 1)
        z[int(n * p)] = 1
        return z
    z = np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
    if abs(z.sum() - 1) > 1e-10:
        raise ValueError("Binomial tails lost")
    return z


def classify(n, target, train):
    a, b = target[:2]
    x, y = train[:2]
    if not 0 < x < y < 1:
        raise ValueError("Expected a strictly positive fallback effect")
    k = np.arange(n + 1)
    ratio = k * math.log(y / x) + (n - k) * math.log((1 - y) / (1 - x))
    pred = np.where(abs(ratio) < 1e-10, 0.5, ratio > 0)
    return (1 - binom(n, a) @ pred + binom(n, b) @ pred) / 2


@cache
def precision(d):
    """Split ties uniformly for forced decisions and abstain for a two-sided sign test."""
    idx = next(
        (k for k in range(d + 1) if 40 * sum(math.comb(d, t) for t in range(k + 1)) > 2**d), d + 1
    )
    return idx


@cache
def matched(n, plus, minus):
    """Condition on how many paired differences are nonzero, then sum over their signs."""
    if plus < 0 or minus < 0 or plus + minus > 1:
        raise ValueError("Invalid matched distribution")
    if plus + minus == 0:
        return 0.5, 0.0, 0.0
    p = plus / (plus + minus)
    forced = positive = negative = 0.0
    for i, w in enumerate(binom(n, plus + minus)):
        if not w:
            continue
        pmf = binom(i, p)
        k = precision(i)
        forced += w * (pmf[i // 2 + 1 :].sum() + (0 if i % 2 else pmf[i // 2] / 2))
        positive += w * pmf[i + 1 - k :].sum()
        negative += w * pmf[:k].sum()
    return float(forced), float(positive), float(negative)


def trial(source, strength, n):
    target = masses(source, strength)
    p, q, a, b = target
    total = sum(complete(panels()["two"]).values())
    train = masses("two", strength)
    mass = sum(complete(panels()[source]).values())
    if source != "two":
        train = tuple(
            (k * total - v * mass) / (total - mass) for k, v in zip(train, target, strict=True)
        )
    guessed = classify(n, target, train)
    within = classify(n, target, target)
    force, correct, wrong = matched(n, a, b)
    test = []
    for second in ("program", "fallback", "reparsed", "ai", "uniform"):
        first = second if second in ("program", "fallback") else "program"
        z = masses(source, strength, first, second)
        _, u, v = matched(n, *z[2:])
        test.append(u + v if first == second else u)
    return (p, q, train[0], train[1], guessed, within, force, correct, wrong, *test)


def accuracy():
    values = []
    sources = sorted(k for k, v in panels().items() if k.startswith("source/") and complete(v))
    for strength in (1.0, 0.5):
        for n in BUDGETS:
            group = []
            for src in ("two", *sources):
                r = trial(src, strength, n)
                values.append((src, strength, n, *map(pct, r)))
                if src != "two":
                    group.append(r)
            values.append(("macro", strength, n, *(pct(mean(x)) for x in zip(*group, strict=True))))
    return encode(
        (
            "source",
            "strength",
            "n",
            "p_program",
            "p_fallback",
            "fit_program",
            "fit_fallback",
            "transfer",
            "known",
            "paired",
            "positive",
            "reversed",
            "same_program",
            "same_fallback",
            "reparsed_as_fallback",
            "ai_as_fallback",
            "uniform_as_fallback",
        ),
        values,
    )


def conditional_design():
    # One order of the marked pair. Give each of the four groups an equal number of trials.
    codes = np.array([[0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
    # Columns are J strict with M at 0 then 1, M strict with J at 0 then 1.
    if np.linalg.matrix_rank(codes[:3]) != 3:
        raise ValueError("Singular choice design")
    # Omitting only the column with M=11 does not remove rank.
    vals = []
    for p in (0.55, 0.6, 0.75, 1.0):
        for n in (1, 2, 4, 8, 12, 24, 48):
            table = np.array([binom(n, 0.5), binom(n, p)])
            # Integrate the largest joint mass under an equal prior over four mechanisms.
            # Thin slices avoid constructing a large four-dimensional array.
            cx, cy, cz, cw = [table[code] for code in codes.T]
            v = 0.0
            outer = cz[:, :, None] * cw[:, None, :]
            for a in range(n + 1):
                weights = cx[:, a, None] * cy
                best = (weights[:, :, None, None] * outer[:, None, :, :]).max(axis=0)
                v += float(best.sum()) / 4
            # Same total number of choices. On opposite winners both fallback and coin tie.
            opposite = (
                np.maximum.reduce([binom(4 * n, 0.5), binom(4 * n, p), binom(4 * n, 1 - p)]).sum()
                / 4
            )
            # Direct program vs fallback at a double failure and one AI pass.
            targeted = (np.maximum(binom(4 * n, 0.5), binom(4 * n, p))).sum() / 2
            vals.append((p, 4 * n, pct(v), pct(opposite), pct(targeted)))
    return encode(
        ("win_probability", "choices", "balanced_four", "opposite_four", "targeted_two"), vals
    )


def reports():
    return {"transfer.csv": accuracy(), "conditional.csv": conditional_design()}
