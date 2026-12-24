"""Exact numerical keys for the two fixed OpenBench math panels, in source order."""

from fractions import Fraction
from itertools import accumulate, pairwise
from math import ceil, comb, gcd, isqrt, lcm, perm
from statistics import median, mode

from .collect import encode


def run_length(bits):
    longest = steps = 0
    for point in bits:
        steps = steps + 1 if point else 0
        longest = max(longest, steps)
    return longest


def initial():
    changes = [4, -1, 2, -3] * 6
    steps = [2, 3, 5]
    for _ in range(5):
        steps.append(sum(steps[-3:]))
    paths = [4, 10, 8, 17, 11]
    loans = [11, 16, 8, 19, 9, 14]
    return [
        173 // 7,
        sum(range(14, 31, 2)),
        sum(k % 5 < 3 for k in range(137)),
        comb(11, 2),
        perm(9, 3),
        4 + 5 + 1,
        6 * perm(10, 2),
        len(range(2, 81, lcm(4, 6))),
        gcd(60, 84),
        47 - 1,
        sum(3**k for k in range(4)),
        comb(5 + 3, 3),
        sum(len(str(i)) for i in range(1, 147)),
        sum(20 < t <= 107 for t in range(0, 108, 9)),
        min(a + b for a in range(9) for b in range(22) if 5 * a + 2 * b == 43),
        36 - (21 + 19 - 12),
        comb(15, 3),
        min(a + b for a in range(14) for b in range(8) if 4 * a + 7 * b == 53),
        lcm(10, 14, 21),
        sum(24 % k == 0 for k in range(1, isqrt(24) + 1)),
        sum((k & (k << 1)) == 0 for k in range(64)),
        sum(k % 6 == 0 or k % 10 == 0 for k in range(1, 201)),
        comb(6, 2) * comb(5, 2),
        3 + sum(changes[:23]),
        # Rates
        4 * 12 + 7 * 9,
        Fraction(170 - 27, 14 - 3),
        Fraction(8400, 21),
        Fraction(48 * 60, 96),
        Fraction(7200, 2 * 450),
        Fraction(155 + 445, 20),
        24 * 90 // 8,
        Fraction(1800 * 35, 60),
        Fraction(6 * 340, 20),
        Fraction(15 * 8**2, 20),
        Fraction(950, 2 + 3),
        2 * 92 + 7 * ((92 - 1) // 30),
        Fraction(36, 48 // 3 - 4),
        Fraction(176 * 25, 10),
        Fraction((48 - 12) * 60, 6),
        Fraction(18 * 4, 3) + 6,
        1 / (Fraction(1, 18) + Fraction(1, 36)),
        60 // 5 * 11 - 16 * 2,
        Fraction(22 * 75 * 40, 100),
        Fraction(45 * 4 * 24, 12 * 60),
        Fraction((74 - 6) * 12, 54 - 6),
        Fraction(3 * 850, 5),
        Fraction(6 * 35, 15),
        2 / (Fraction(1, 40) + Fraction(1, 60)),
        # Geometry
        19 * 11 - 4**2,
        isqrt(25**2 - 7**2),
        7**2 - 5**2,
        Fraction(3000, 40 * 25),
        isqrt((14 - 2) ** 2 + (10 - 5) ** 2),
        Fraction(360, 15),
        (48 // 6) * (36 // 6) * (24 // 6),
        Fraction(2 * 96, 24),
        Fraction(12 * 45, 18),
        2 * (23 + 15) - 2 * 3,
        4**2 * 12,
        (6 + 4 - 2) * 5,
        18 * 7,
        Fraction(2 * 12 * 20, 60),
        Fraction(10**2, 2),
        7 + Fraction((25 - 7) * (14 - 3), 9 - 3),
        7 * 10 - 5 * 8,
        (30 - 6) * (40 - 6) * 3,
        48 * Fraction(20, 8) ** 2,
        Fraction((9 + 15) * 6, 2),
        Fraction(9 * 14, 6),
        12 * (6 - 2),
        next(k for k in range(1, 14) if k * (k + 5) == 176),
        2 * 9**2,
        # Records
        median([12, 9, 14, 19, 11, 16, 10]),
        min(accumulate([26, -7, 15, -23, 19, -11, -6])),
        Fraction(81 + 79 + 84 + 80 + 86, 5) - 79,
        sum(b > a for a, b in pairwise([3, 8, 10, 7, 12, 5, 15, 6])),
        sum(3 < k < 8 for k in [2, 5, 8, 7, 3, 9, 6, 4]),
        Fraction(60 * 10 + 75 * 20 + 90 * 40 + 95 * 30, 100),
        Fraction(24 + 32 + 29 + 31 + 34, 5),
        sum(abs(a - b) for a, b in pairwise(paths)),
        Fraction(18 * 100, 18 + 12 + 15 + 5),
        max(sum(loans[j : j + 3]) for j in range(4)),
        40 - 16,
        max(18 + 5, 23 - 5, 17, 26) - min(18 + 5, 23 - 5, 17, 26),
        next(i for i, x in enumerate(accumulate([4, 7, 0, 2, 6, 8]), 1) if x >= 17),
        sum([8, 16, 7, 16, 19, 8, 8, 22].count(k) > 1 for k in (8, 16, 7, 19, 22)),
        max(a + b for a, b in pairwise([3, 7, 5, 8, 6, 7, 2])),
        Fraction(4 * 15 + 6 * 12, 10),
        Fraction(41 + 42 + 43 + 39 + 40 + 44 + 2 * 3, 6),
        steps[-1],
        max(b - a for a, b in pairwise([0, 7, 14, 23, 29, 41])),
        5 * 13 + 2 * 6,
        median([6, 7, 9, 10, 15]),
        Fraction(100 * 68, 64),
        (33 - 12) // 3 + 4,
        sum(k <= 9 for k in [5, 9, 7, 12, 8, 6, 11, 10, 8, 14]),
    ]


def matched():
    ball = 32
    for _ in range(7):
        ball -= min(5, ball // 2)
    shifts = [7, 9, 12, 8, 14, 16, 11]
    read = [1, 3, 3, 4, 1, 2, 5, 3, 5, 3]
    gauge = [2, 8, 9, 16, 25, 28]
    counts = list(accumulate([8, -5, 12, -9, 6, -10], initial=20))
    population = [4, 6, 8, 9, 12, 15]
    mu = Fraction(sum(population), len(population))
    return [
        ceil(Fraction(248, 14)),
        sum(20 <= t <= 120 for t in range(3, 121, 8)),
        comb(16, 2) - 15,
        perm(8, 3),
        2**5 - 1,
        7 * 6,
        8 - 3 + 1,
        2 + 4 * 6,
        comb(13, 3) - comb(6, 3) - comb(7, 3),
        (83 - 17) % 8,
        ("ABCDCB" * 17)[:101].count("C"),
        8 * comb(7, 2),
        7 * (11 - 11 // 3),
        sum(d % 7 not in (3, 4) for d in range(31)),
        12,
        sum(x + y == 12 for x in range(1, 11) for y in range(x + 1, 11)),
        3 * 6 + 11 * 9,
        sum(comb(4, x) for x in (2, 3, 4)),
        7 + 8 + 3,
        min(1 + a + b for a in range(17) for b in range(12) if 6 * a + 9 * b == 99),
        sum(x % 4 == 0 and x % 6 != 0 for x in range(25)),
        1 + sum(4 * j for j in range(1, 10)),
        ball,
        1 + (2 - 1 + 23 * 7) % 15,
        # Rates
        Fraction(5 * 12 * 10, 8) + 4 * 3,
        6 + Fraction(95 - 6 * 8 - 12, 5),
        Fraction(54 * 1000 * 38, 3600),
        800 * 45 * 3,
        Fraction(36 * 5, 9),
        Fraction(12 * 35 * 2, 100),
        720 * 4 // 60,
        Fraction(90 * 8 * 100, 1200),
        Fraction(360 * 150, 18 * 60),
        (34 - 4) * 12,
        Fraction(4200, 35) - Fraction(4200, 60),
        Fraction(6 * 12 * 10, 45),
        Fraction(132 * 25, 300),
        Fraction(24 * 10, 2),
        1 / (Fraction(1, 15) - Fraction(1, 60)),
        Fraction(5 * 12, 6 - 5),
        (450 // 90 - 2) * 60,
        12 + Fraction(30 * 12, 18),
        Fraction((75 - 3) * 240, 18),
        Fraction(4 * 200 * 100, 10000),
        Fraction(360 * 20, 600),
        Fraction(18 * 160 * 30, 48 * 60),
        sum(x % 90 >= 35 for x in range(250)),
        Fraction(24 * 75 * 80, 8 * 100),
        # Geometry
        Fraction(18**2, 2),
        2 * ((23 + 19) // 2),
        6 * 8 * 15 // 2,
        (30 - 6) * (20 - 6) * 3,
        2 * (isqrt(41**2 - 9**2) + 9),
        2 * 2 - 8,
        Fraction(2 * 180, 2 + 3 + 5),
        4 * isqrt(8**2 + 15**2),
        comb(8, 3),
        Fraction(80 * 18**2, 360),
        (40 + 28) * 2 - 2**2,
        Fraction(100 * (12**2 - 3**2), 12**2),
        4 + Fraction(22 - 4, 9 - 3) * (12 - 3),
        2 + Fraction((22 - 2) * 3, 5),
        Fraction(2 * 216, 17 + 31),
        (8 // 2) ** 3 * 6 * 2**2,
        2 * 6 * 15 + 6**2,
        Fraction(9 * 28, 6),
        (9 - 5) * (8 - 4),
        Fraction((7 - 1) * (11 - 2), 2),
        isqrt(3**2 + 4**2 + 12**2),
        (12 // 3) * (75 // 3),
        Fraction(3 * 150, 5**2),
        (90 // 6) ** 2,
        # Records
        Fraction(26 + 24 + 22, 3),
        8,
        max(abs(a - b) for a, b in pairwise([15, 16, 20, 19, 13, 11, 16])),
        run_length(x > 70 for x in [65, 71, 68, 73, 83, 74, 72, 64]),
        5 * 43 - 38 - 45 - 46 - 40,
        sum(max(x - 13, 0) for x in [9, 12, 15, 14, 11, 17]),
        Fraction(7 + 6 + 4 + 3, 4),
        sum(v > max(shifts[:i]) for i, v in enumerate(shifts) if i > 0),
        Fraction(100 * (47 + 62), 47 + 62 + 53 + 44 + 54),
        Fraction(12 + 21 + 13 + 17, 4),
        16 - 11,
        Fraction(100 * (30 + 12), 30 + 12 + 5 + 3),
        Fraction(2 + 5 + 1 + 3 + 1, 5),
        Fraction(read.count(mode(read)), 10),
        max(y - x for x, y in zip(gauge[:-2], gauge[2:], strict=True)),
        Fraction(100 * (16 - 5), 40 - 5 + 9),
        Fraction(100 * (300 - 7 - 11), 300),
        Fraction(21 - 6, 5),
        sum(max(b - a, 0) for a, b in pairwise([110, 160, 152, 201, 188])),
        counts.index(max(counts)),
        min(a + b for a, b in pairwise([75, 76, 81, 79, 78, 74, 72, 77])),
        16 * 9 + 23 * 12,
        sum((x - mu) ** 2 for x in population) / 6,
        next(k for k in range(18) if 11 + k > 17 - k and 11 + k > 8),
    ]


def formatted(v):
    f = Fraction(v)
    if f.denominator == 1:
        return str(f.numerator)
    if Fraction(str(float(f))) == f:
        return str(float(f))
    return rf"\frac{{{f.numerator}}}{{{f.denominator}}}"


def keys():
    result = {
        "initial": tuple(map(formatted, initial())),
        "matched": tuple(map(formatted, matched())),
    }
    if any(len(v) != 96 for v in result.values()):
        raise ValueError("Missing keys")
    return result


def report():
    return encode(
        ("panel", "case", "reference"),
        [(panel, i, k) for panel, row in keys().items() for i, k in enumerate(row)],
    )
