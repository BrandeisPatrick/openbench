"""Support, order and missing-grade checks. Use existing numerical inputs only."""

import csv
from collections import Counter
from dataclasses import replace
from itertools import combinations, product

from ..graders.data import archive
from ..graders.design import file_hash
from ..graders.opus import observations
from .conditional import counts, test_tables
from .index import FILES, HEADER, ROOT, flags, full

INDEX_HASH = "5891760b22f6c7993093843a224a692478b173fd6f329d15f5ff3c813b6fb4ec"


def addresses():
    """Verify grade patterns and multiplicities. Rebuilding offsets needs ordered source rows."""
    data = ROOT / "addresses.csv"
    if file_hash(data) != INDEX_HASH:
        raise ValueError("Changed row index")
    expected = Counter()
    for shard, src, _, _, k, m, j, r, weight in archive():
        mask = flags(m, j, r)
        if any(mask):
            expected[shard, src, k, m, j, r, *mask] += weight
    actual = Counter()
    prior = (-1, -1)
    with data.open(newline="") as f:
        it = csv.reader(f)
        if tuple(next(it)) != HEADER:
            raise ValueError("Index header")
        for sh, row, src, k, m, j, r, *mask in it:
            i = int(sh)
            here = (i, int(row))
            if not (prior < here and 0 <= i < len(FILES) and 0 <= int(row) < FILES[i]["rows"]):
                raise ValueError("Bad row address")
            prior = here
            actual[i, src, int(k), m, j, r, *map(int, mask)] += 1
    if actual != expected:
        raise ValueError("Unmatched grade vectors")


def coverage():
    tallies = {t: Counter() for t in ("all", "4plus", *range(1, 9))}
    for _, _, _, _, k, m, j, r, weight in archive():
        a, b, c = flags(m, j, r)
        for bucket in ("all", "4plus", k) if k >= 4 else ("all", k):
            v = tallies[bucket]
            v["rows"] += weight
            v["complete"] += weight * ("x" not in m + j + r)
            v["original"] += weight * a
            v["reparsed"] += weight * b
            v["both"] += weight * a * b
            v["stable"] += weight * c
    return [
        (name, *(v[s] for s in ("rows", "complete", "original", "reparsed", "both", "stable")))
        for name, v in tallies.items()
    ]


def support(reparsed=False):
    for _, _, _, _, k, m, j, r, weight in archive():
        if "x" not in m + j + r:
            yield k, r if reparsed else m, j, weight


def halves(reparsed=False):
    v = Counter()
    for k, m, j, w in support(reparsed):
        if k == 8:
            v[full(m[:4], j[:4]), full(m[4:], j[4:])] += w
    return (v.total(), v[True, False], v[False, True], v[True, True], v[False, False])


def order(reparsed=False):
    """Degenerate rows contribute constant likelihood. Include them in the denominator."""
    total = 0
    eligible = []
    for k, m, j, w in support(reparsed):
        if k < 2:
            continue
        total += w
        if k >= 4 and full(m, j):
            h = k // 2
            eligible.extend([(counts(m[:h], j[:h]), counts(m[h:], j[h:]))] * w)
    return replace(test_tables(eligible), prompts=total)


def stable_pools():
    return [
        counts(m, j)
        for _, _, _, _, _, m, j, r, n in archive()
        if flags(m, j, r)[2]
        for _ in range(n)
    ]


def opportunity(a, b):
    """Resolved and potentially usable. None denotes an unknown program grade."""
    resolved = None not in a + b
    possible = all(x[0] is None or x[1] is None or x[0] != x[1] for x in (a, b))
    return resolved, possible


def opus():
    records = observations()
    for panel in ("initial", "matched"):
        versions = (
            ("45", "46", "47", "48", "5", "55") if panel == "initial" else ("47", "48", "5", "55")
        )
        for pre, post in combinations(versions, 2):
            tally = Counter()
            for item, wording in product(range(96), range(2)):
                groups = []
                for model in (pre, post):
                    pair = [records[panel, model, item, wording, d] for d in range(2)]
                    groups.append(tuple(None if x.unresolved else x.passed for x in pair))
                tally[opportunity(*groups)] += 1
            yield (
                panel,
                pre,
                post,
                tally.total(),
                tally[True, True] + tally[True, False],
                tally[True, True],
                tally[False, True] + tally[False, False],
                tally[True, True] + tally[False, True],
            )
