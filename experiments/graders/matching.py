"""Sharp descriptive extremes when choosing one observed pair per qualifying problem."""

from itertools import pairwise, product

from .collect import encode
from .invariance import first, observations, second


def extremes(panel, a, b, cross):
    obs = observations()
    sets = []
    for i in range(96):
        values = set()
        for w, s, t in product(range(2), repeat=3):
            if not cross and s != t:
                continue
            u = obs[panel, a, i, w, s]
            v = obs[panel, b, i, w, t]
            if u.passed and v.passed:
                values.add(u.used_box - v.used_box)
        if values:
            sets.append(values)
    lo = list(map(min, sets))
    hi = list(map(max, sets))
    return (len(sets), lo.count(1), lo.count(-1), sum(lo), hi.count(1), hi.count(-1), sum(hi))


def counterexample():
    # 0 and 2 pass originally. Candidate 1 is eligible for rescue.
    out = []
    for rescue in (False, True):
        best = []
        for a, b in product(range(3), repeat=2):
            choice = min((a, b), key=lambda x: (x == 1 and not rescue, x))
            best.append(choice)
        out.append(tuple(best.count(j) for j in range(3)))
    return tuple(out)


def reports():
    if counterexample() != ((5, 1, 3), (5, 3, 1)):
        raise ValueError("Length-dependent tie break changed")
    rows = []
    for panel, versions in (("initial", first.VERSIONS), ("matched", second.VERSIONS)):
        for a, b in pairwise(versions):
            for cross, mode in enumerate(("paired", "either")):
                rows.append((panel, a, b, mode, *extremes(panel, a, b, bool(cross))))
    return {
        "matching.csv": encode(
            (
                "panel",
                "first",
                "second",
                "draw",
                "eligible",
                "min_first_only",
                "min_second_only",
                "minimum",
                "max_first_only",
                "max_second_only",
                "maximum",
            ),
            rows,
        )
    }
