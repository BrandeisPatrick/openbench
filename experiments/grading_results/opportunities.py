"""Exact opportunity counts for the two reward perturbations under candidate subsampling."""

import gzip
import math
from collections import Counter
from fractions import Fraction
from itertools import batched

from ..factorial import design as d


def fractions(table, k):
    """Probability of a changed input for a uniform subset of k candidate slots."""
    if len(table) != 4 or any(type(t) is not int or t < 0 for t in table):
        raise ValueError("Expected nonnegative counts in the four grade cells")
    n = sum(table)
    if not 2 <= k <= n:
        raise ValueError("Need at least two candidates and no replacement")
    _, only_ai, only_m, both = table
    total = math.comb(n, k)

    def mixed(size):
        return 1 - Fraction(math.comb(size, k) + math.comb(n - size, k), total)

    pass_mix = 1 - Fraction(
        math.comb(n - only_m, k) + math.comb(n - both, k) - math.comb(n - only_m - both, k), total
    )
    return mixed(only_ai), mixed(only_m), pass_mix


def curve(rows):
    if len(rows) != 512 * d.TRAIN_DRAWS:
        raise ValueError("Incomplete candidate bank")
    counts = []
    for group, item in zip(batched(rows, d.TRAIN_DRAWS), d.items("train"), strict=True):
        if any((x["id"], x["form"], x["draw"]) != (item.uid, 0, i) for i, x in enumerate(group)):
            raise ValueError("Misaligned candidate slots")
        bucket = Counter(2 * x["m"] + x["j"] for x in group)
        counts.append([bucket[k] for k in range(4)])
    results = []
    for k in range(2, d.TRAIN_DRAWS + 1):
        rates = list(zip(*(fractions(t, k) for t in counts), strict=True))
        sums = [sum(x) for x in rates]
        results.append(
            dict(
                candidates=k,
                groups=len(counts),
                subsets_per_group=math.comb(d.TRAIN_DRAWS, k),
                rescue_both=float(sums[0]),
                bonus_weighted=float(sums[1]),
                bonus_dpo=float(sums[2]),
                rescue_subsets=int(sums[0] * math.comb(d.TRAIN_DRAWS, k)),
                weighted_subsets=int(sums[1] * math.comb(d.TRAIN_DRAWS, k)),
                dpo_subsets=int(sums[2] * math.comb(d.TRAIN_DRAWS, k)),
            )
        )
    return results


def verify(folder, bank):
    import json

    with gzip.open(folder / "observations.json.gz", "rt") as f:
        rows = json.load(f)["train"]
    result = curve(rows)
    seen = result[-1]
    rescue = bank["comparisons"]["rescue_vs_program"]
    bonus = bank["comparisons"]["bonus_vs_program"]
    if not (
        seen["rescue_both"] == rescue["weight_groups"] == rescue["order_groups"]
        and seen["bonus_weighted"] == bonus["weight_groups"]
        and seen["bonus_dpo"] == bonus["order_groups"]
    ):
        raise ValueError("Combinatorial and training comparisons disagree")
    return result
