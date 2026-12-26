"""Describe differences in actual training inputs. This code never reads test answers."""

import itertools
import math
import re
from collections import Counter
from statistics import fmean

from ..factorial import design as d
from ..factorial.grades import reward
from ..factorial.inputs import PROBLEMS

# A deliberately literal second program, fixed before seeing the training bank.
OPERATION = re.compile(r"[=+*/\u00d7\u00f7\u2212-]|\\(?:times|div|cdot|frac)\b")


def proxy(row):
    text = row["text"].replace(",", "")
    value = PROBLEMS[row["id"]].answer
    explicit = re.search(rf"(?<![\d.]){value}(?!\d)", text)
    return int(bool(explicit and OPERATION.search(text)))


def anonymize(rows):
    for x, item in zip(rows, d.schedule("train"), strict=True):
        if (x["id"], x["form"], x["draw"], x["seed"]) != item:
            raise ValueError("Training row out of order")
        yield dict(
            uid=x["id"],
            draw=x["draw"],
            m=x["m"],
            j=x["j"],
            proxy=proxy(x),
            n=x["n"],
            stop=x["stop"],
            numeric=x["c"],
        )


def comparison(a, b):
    """Compare training signals after quotienting out shifts and order-preserving transforms."""
    if len(a) != d.TRAIN_DRAWS or len(b) != d.TRAIN_DRAWS:
        raise ValueError("Incomplete group")

    def weights(scores):
        v = [4**p for p in scores]
        return [z / sum(v) for z in v]

    def order(scores):
        return [
            (i, j) for i, j in itertools.permutations(range(len(a)), 2) if scores[i] > scores[j]
        ]

    def tv(u, v):
        return sum(abs(x - y) for x, y in zip(u, v, strict=True)) / 2

    a_pairs, b_pairs = order(a), order(b)
    diff = set(a_pairs) ^ set(b_pairs)
    changed = len({x - y for x, y in zip(a, b, strict=True)}) > 1
    return dict(
        weight_changed=int(changed),
        order_changed=int(bool(diff)),
        weights_tv=tv(weights(a), weights(b)),
        pair_delta=len(diff),
    )


def report(table):
    if len(table) != 512 * d.TRAIN_DRAWS:
        raise ValueError("Unexpected training set size")
    for x, job in zip(table, d.schedule("train"), strict=True):
        if (x["uid"], 0, x["draw"]) != job[:3] or set(x[k] for k in ("m", "j", "proxy")) - {0, 1}:
            raise ValueError("Mismatched training grades")
    result = dict(
        rows=len(table),
        groups=512,
        cell=dict(Counter(str(x["m"]) + str(x["j"]) for x in table)),
        caps=sum(x["stop"] == "length" for x in table),
        proxy_agree=sum(x["proxy"] == x["j"] for x in table),
        rules={},
        comparisons={},
    )
    groups = [table[i : i + d.TRAIN_DRAWS] for i in range(0, len(table), d.TRAIN_DRAWS)]
    for rule in d.RULES:

        def scores(g, r=rule, judge="j"):
            return [reward(r, x["m"], x[judge]) for x in g]

        actual = [scores(g) for g in groups]
        sizes = [sum(a > b for a, b in itertools.permutations(v, 2)) for v in actual]
        result["rules"][rule] = dict(active=sum(n > 0 for n in sizes), pairs=sum(sizes))
        if rule == "program":
            continue
        for other in ("program", "proxy"):
            reference = [
                scores(g, "program") if other == "program" else scores(g, rule, "proxy")
                for g in groups
            ]
            measurements = [comparison(a, b) for a, b in zip(actual, reference, strict=True)]
            result["comparisons"][rule + "_vs_" + other] = dict(
                unequal_grades=sum(
                    x != y
                    for a, b in zip(actual, reference, strict=True)
                    for x, y in zip(a, b, strict=True)
                ),
                weight_groups=sum(x["weight_changed"] for x in measurements),
                order_groups=sum(x["order_changed"] for x in measurements),
                mean_tv=fmean(x["weights_tv"] for x in measurements),
                pair_changes=sum(x["pair_delta"] for x in measurements),
            )
    if not all(
        math.isfinite(x["mean_tv"]) and 0 <= x["mean_tv"] <= 1
        for x in result["comparisons"].values()
    ):
        raise ValueError("Invalid weight comparison")
    return result
