"""Exact conditional test for a change in association, stratifying by exact prompt."""

import csv
import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

CELLS = ("00", "01", "10", "11")
FIELDS = ("prompt", *(s + c for s in ("pre", "post") for c in CELLS))
ALPHA = Fraction(1, 20)


def counts(machine, judge):
    """Aligned, resolved grade vectors in draw order. No silently dropped replies."""
    table = [0] * 4
    if not machine or set(machine + judge) - {"0", "1"}:
        raise ValueError("Need binary grades for every reply")
    for m, j in zip(machine, judge, strict=True):
        table[2 * int(m) + int(j)] += 1
    return tuple(table)


def stratum(pre, post):
    """Return the observed k minus its minimum and integer null weights, low to high."""
    if (
        len(pre) != 4
        or len(post) != 4
        or any(type(v) is not int or v < 0 for v in chain(pre, post))
    ):
        raise ValueError("Expected two tables of four nonnegative integer counts each")
    if not sum(pre) or not sum(post):
        raise ValueError("Both policies must have replies")
    n = tuple(i + j for i, j in zip(pre, post, strict=True))
    u = post[2] + post[3]
    v = post[1] + post[3]
    w = sum(post) - u - v
    # The updated table must equal (w + k, v - k, u - k, k).
    lo = max(0, -w, v - n[1], u - n[2])
    hi = min(n[3], n[0] - w, u, v)
    if lo == hi:
        return 0, (1,)
    weights = []
    for k in range(lo, hi + 1):
        z = (w + k, v - k, u - k, k)
        weights.append(math.prod(math.comb(t, c) for t, c in zip(n, z, strict=True)))
    d = math.gcd(*weights)
    return post[3] - lo, tuple(x // d for x in weights)


def convolve(x, y):
    if len(y) > len(x):
        x, y = y, x
    result = [0] * (len(x) + len(y) - 1)
    for j, b in enumerate(y):
        for i, a in enumerate(x):
            result[i + j] += a * b
    return result


@dataclass(frozen=True)
class Result:
    prompts: int
    informative: int
    observed: int
    width: int
    left: Fraction
    right: Fraction

    @property
    def p_value(self):
        return min(Fraction(1), 2 * min(self.left, self.right))

    @property
    def direction(self):
        if self.p_value > ALPHA or not self.informative:
            return "inconclusive"
        return "negative" if self.left < self.right else "positive"

    def values(self):
        return {
            "prompts": self.prompts,
            "informative": self.informative,
            "observed_above_min": self.observed,
            "max_above_min": self.width,
            "lower_tail": f"{float(self.left):.10g}",
            "upper_tail": f"{float(self.right):.10g}",
            "two_sided": f"{float(self.p_value):.10g}",
            "interaction": self.direction,
        }


def test_tables(tables, ratios=None):
    """Each entry is (pre, post) for one independent prompt. Return no recipe labels."""
    prompts = informative = score = 0
    weights = [1]
    items = ((x, None) for x in tables) if ratios is None else zip(tables, ratios, strict=True)
    for (pre, post), k in items:
        prompts += 1
        t, w = stratum(pre, post)
        if k is not None:
            if not isinstance(k, Fraction) or k <= 0:
                raise ValueError("A proposed ratio must be a positive Fraction")
            w = tuple(
                z * k.numerator**i * k.denominator ** (len(w) - i - 1) for i, z in enumerate(w)
            )
        if len(w) == 1:
            continue
        informative += 1
        score += t
        weights = convolve(weights, w)
    if not prompts:
        raise ValueError("No comparisons supplied")
    total = sum(weights)
    return Result(
        prompts,
        informative,
        score,
        len(weights) - 1,
        Fraction(sum(weights[: score + 1]), total),
        Fraction(sum(weights[score:]), total),
    )


def read_counts(stream):
    """One row per exact prompt. Keep wordings separate and verify IDs."""
    rows = csv.reader(stream, strict=True)
    if tuple(next(rows, ())) != FIELDS:
        raise ValueError(f"Expected {','.join(FIELDS)}")
    seen = set()
    for i, row in enumerate(rows, start=2):
        if len(row) != len(FIELDS) or not row[0].strip() or row[0].strip() in seen:
            raise ValueError(f"Missing, duplicate or malformed prompt row {i}")
        seen.add(row[0].strip())
        if any(not v.isascii() or not v.isdecimal() for v in row[1:]):
            raise ValueError(f"Missing or invalid grade counts at row {i}")
        x = tuple(map(int, row[1:]))
        yield x[:4], x[4:]
