"""Which program and AI comparisons identify a specified odds change?

Pair availability is observed. The rest of this module concerns mathematical
predictions, with no inference about the training of any named model.
"""

import csv
from fractions import Fraction
from itertools import combinations

from experiments.graders.switches import RULES, contrast
from experiments.paths.data import ROOT

FILE = ROOT.parent / "graders" / "results" / "rewards.csv"
TYPES = {
    "F": "program_fails",
    "P": "program_passes",
    "O": "program_wins",
    "A": "agree",
}


def scenarios():
    with FILE.open() as f:
        data = list(csv.DictReader(f))
    archive = {}
    for key, name in TYPES.items():
        sources = [r for r in data if r["stratum"] == name]
        (r,) = (r for r in sources if r["panel"] == "two")
        raw = contrast(r["first"], r["second"])
        if raw != tuple(int(r[k]) for k in RULES) or abs(raw[1]) != 1:
            raise ValueError("Unknown grading pattern")
        # Orient each pair toward the AI-preferred reply.
        a, b = (r["first"], r["second"]) if raw[1] > 0 else (r["second"], r["first"])
        delta = contrast(a, b)
        if delta[1] != 1 or delta[3] - delta[0] != int(a[0]):
            raise ValueError("Reward identity failed")
        archive[key] = delta
        for cell in sources:
            if (cell["first"], cell["second"]) != (r["first"], r["second"]):
                raise ValueError("Inconsistent orientation")
            yield cell["panel"], key, a, b, int(cell["pairs"]), *delta
    if len(set(archive.values())) != 4:
        raise ValueError("Missing pair types")


def closest(a, b):
    """Smallest worst-case error giving a shared observation, in units of b_min.

    For slopes s,t at least one, subtract the best common offset. This halves
    the range of s*a-t*b. Allowing error on both observations halves it again.
    By homogeneity it suffices to fix one slope at one and try all breakpoints.
    """
    if not len(a) == len(b) or not a:
        raise ValueError("Nonempty, matched vectors required")
    options = []
    for left, right, reverse in ((a, b, False), (b, a, True)):
        slopes = {Fraction(1)}
        for i, j in combinations(range(len(a)), 2):
            if right[i] != right[j]:
                slopes.add(Fraction(left[i] - left[j], right[i] - right[j]))
        for t in slopes:
            if t < 1:
                continue
            u, v = (t, Fraction(1)) if reverse else (Fraction(1), t)
            diff = [u * x - v * y for x, y in zip(a, b, strict=True)]
            center = (max(diff) + min(diff)) / 2
            options.append(((max(diff) - min(diff)) / 4, u, v, center))
    return min(options)


def designs(rows):
    full = {r[1]: r[5:] for r in rows if r[0] == "two"}
    for n in range(1, len(TYPES) + 1):
        for selection in combinations(TYPES, n):
            records = []
            for i, j in combinations(range(len(RULES)), 2):
                x = [full[k][i] for k in selection]
                y = [full[k][j] for k in selection]
                radius, s, t, offset = closest(x, y)
                if (
                    max(abs(s * a - (t * b + offset)) for a, b in zip(x, y, strict=True))
                    != 2 * radius
                ):
                    raise ValueError("Mismatched certificate")
                records.append((radius, i, j, s, t, offset))
            radius, i, j, s, t, offset = min(records)
            yield (
                "".join(selection),
                n,
                RULES[i],
                RULES[j],
                s,
                t,
                offset,
                radius,
                *(record[0] for record in records),
            )
