"""Test equal relative weight within program passes or failures on identical messages."""

import math
from collections import defaultdict
from itertools import pairwise, product

from experiments.confirm import design as second
from experiments.shift import design as first

from .collect import encode
from .opus import observations

N_TESTS = 92
READINGS = ("used_box", "numeric")
MODES = ("first", "last", "all", "uncapped")


def pairs():
    for panel, versions in (("initial", first.VERSIONS), ("matched", second.VERSIONS)):
        for a, b in pairwise(versions):
            yield panel, a, b, "adjacent"
        if panel == "initial":
            for k in ("48", "5"):
                yield panel, k, k + "d", "setting"
            yield panel, "48d", "5d", "disabled"
            versions = first.MODELS
        for a in versions:
            yield panel, a, a, "repeat"


def sign(u, v):
    """Exact two-sided tail. Discard ties and return one if no pair changes."""
    if min(u, v) < 0:
        raise ValueError("Negative count")
    n = u + v
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(u, v) + 1)) / 2**n)


def batch(panel, i):
    if panel == "initial":
        return "pilot" if first.layout()[i][3] else "rest"
    return "batch" + str(second.layout()[i][2])


def eligible(panel, a, b, grade):
    obs = observations()
    subset = range(96)
    if a in first.OFF or b in first.OFF:
        subset = first.selected("48d")
    for i in subset:
        pool = []
        complete = True
        for w, d in product(range(2), range(1 if a == b else 2)):
            x = obs[panel, a, i, w, d]
            y = obs[panel, b, i, w, 1 if a == b else d]
            complete = complete and not (x.unresolved or y.unresolved or x.cap or y.cap)
            if x.passed == y.passed == grade and not x.unresolved and not y.unresolved:
                pool.append((i, w, d, x, y))
        if pool:
            yield complete, pool


def select(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    for clean, rows in raw:
        if mode == "all":
            yield from rows
        elif mode != "uncapped" or clean:
            yield rows[-1 if mode == "last" else 0]


def counts(rows, feature):
    directions = [(getattr(x, feature), getattr(y, feature)) for _, _, _, x, y in rows]
    return (len(rows), *(directions.count(z) for z in ((0, 0), (1, 1), (1, 0), (0, 1))))


def f(p):
    return format(p, ".10g")


def reports():
    results = []
    batches = []
    for (panel, a, b, kind), grade in product(pairs(), (1, 0)):
        raw = list(eligible(panel, a, b, grade))
        for measure, mode in product(READINGS, MODES):
            key = (panel, a, b, kind, "pass" if grade else "fail", measure)
            rows = list(select(raw, mode))
            c = counts(rows, measure)
            p = sign(*c[-2:])
            results.append(
                (*key, mode, *c, f(p), f(min(1.0, p * N_TESTS)) if mode == "first" else "")
            )
            if mode != "first" or (a, b) != ("48", "5"):
                continue
            group = defaultdict(list)
            for i in range(96):
                group[batch(panel, i)]
            for row in rows:
                group[batch(panel, row[0])].append(row)
            u = v = 0
            for name, subset in sorted(group.items()):
                stats = counts(subset, measure)
                u += int(stats[-2] > stats[-1])
                v += int(stats[-2] < stats[-1])
                batches.append((*key, name, *stats, "", "", ""))
            batches.append((*key, "all", *c, u, v, f(sign(u, v))))
    if len(results) != N_TESTS * len(MODES):
        raise ValueError("Family changed")
    h = ("panel", "first", "second", "kind", "grade", "feature")
    cols = ("eligible", "neither", "both", "first_only", "second_only")
    return {
        "invariance.csv": encode((*h, "match", *cols, "nominal_p", "bonferroni"), results),
        "batches.csv": encode(
            (*h, "batch", *cols, "first_majorities", "second_majorities", "sign_p"), batches
        ),
    }
