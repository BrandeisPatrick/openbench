"""Examine explicit selection laws only when the baseline pool is independently known."""

import csv
from collections import Counter
from fractions import Fraction

import numpy as np

from .conditional import ALPHA, CELLS, FIELDS, test_tables
from .pooling import BATCH, DRAW, cell_counts, conditional_calls, draws, null_weights
from .selectors import PRIMARY, policies

SEED = 26122602
REPLICATES = 1024
SCENARIOS = (*((k, 2) for k in PRIMARY), ("additive", 2), ("additive", 3))
GROUPS = ("rescue", "additive", "neutral", "bonus")
COLUMNS = ("prompt", *("pool" + k for k in CELLS), *FIELDS[1:])


def ratio(h, rule, candidates=2):
    if len(h) != 4 or min(h) < 1 or sum(h) > 8:
        raise ValueError("Expected known pool counts with full support and total 4 to 8")
    p, q = policies(h, rule, candidates)
    return (p[1] * p[2] * q[0] * q[3]) / (p[0] * p[3] * q[1] * q[2])


def candidates(pools):
    return {
        "rescue": [ratio(h, "rescue") for h in pools],
        "additive": [ratio(h, "additive") for h in pools],
        "neutral": [Fraction(1)] * len(pools),
        "bonus": [ratio(h, "bonus") for h in pools],
        "additive3": [ratio(h, "additive", 3) for h in pools],
    }


def retain(passed, expanded):
    return tuple(
        k for k in GROUPS if passed[k] or (k == "additive" and expanded and passed["additive3"])
    )


def read_pools(f, posts_only=False):
    rows = csv.reader(f, strict=True)
    fields = COLUMNS if not posts_only else COLUMNS[:5] + COLUMNS[-4:]
    if tuple(next(rows, ())) != fields:
        raise ValueError(f"Expected {','.join(fields)}")
    pools = []
    tables = []
    seen = set()
    for r in rows:
        if (
            len(r) != len(fields)
            or not r[0].strip()
            or r[0].strip() in seen
            or any(not v.isdecimal() or not v.isascii() for v in r[1:])
        ):
            raise ValueError("Expected a unique ID with the required complete integer counts")
        seen.add(r[0].strip())
        data = tuple(map(int, r[1:]))
        pools.append(data[:4])
        tables.append((None if posts_only else data[4:8], data[-4:]))
    if (
        not pools
        or any(min(h) < 1 or sum(h) > 8 for h in pools)
        or any((x is not None and sum(x) == 0) or sum(y) == 0 for x, y in tables)
    ):
        raise ValueError("Need all cells, 4 to 8 candidates and nonempty samples")
    return pools, tables


def score(f):
    pools, tables = read_pools(f)
    results = {k: test_tables(tables, v).p_value for k, v in candidates(pools).items()}
    passed = {k: p > ALPHA for k, p in results.items()}
    return {
        "prompts": len(pools),
        "conditional_p": {k: float(x) for k, x in results.items()},
        "surviving_groups_two_draws": retain(passed, False),
        "surviving_groups_allow_additive_three": retain(passed, True),
        "scope": "Selection under the specified known pool and tie rule only.",
    }


def simulation(pools, n=REPLICATES):
    ratios = candidates(pools)
    for i, (rule, m) in enumerate(SCENARIOS):
        rng = np.random.Generator(np.random.PCG64([SEED, i]))
        tally = {False: Counter(), True: Counter()}
        for start in range(0, n, BATCH):
            pre, post = draws(rng, pools, rule, min(BATCH, n - start), m)
            x, y = cell_counts(pre), cell_counts(post)
            base = null_weights(x, y)
            accepted = {
                name: conditional_calls(x, y, base, v, check=start == 0)[0] == 0
                for name, v in ratios.items()
            }
            for t in range(len(pre)):
                fit = {k: z[t] for k, z in accepted.items()}
                for expanded, hist in tally.items():
                    groups = retain(fit, expanded)
                    label = groups[0] if len(groups) == 1 else ("several" if groups else "none")
                    hist[label] += 1
                    truth = "neutral" if rule in ("unchanged", "program", "judge") else rule
                    if (m == 2 or expanded) and truth not in groups:
                        hist["excludes_true"] += 1
        for expanded, hist in tally.items():
            yield [
                "allow_three" if expanded else "two_only",
                rule,
                m,
                len(pools),
                2 * DRAW * len(pools),
                n,
                *(hist[k] for k in (*GROUPS, "several", "none")),
                hist["excludes_true"] if m == 2 or expanded else "",
            ]
