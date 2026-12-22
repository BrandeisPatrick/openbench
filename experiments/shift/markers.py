"""Literal surface checks. Occurrence of the reference is never graded as correctness."""

import math
import re
import unicodedata
from itertools import accumulate, pairwise, product
from statistics import mean, median

from . import design as d

FIELDS = (
    "characters",
    "reached128",
    "reached256",
    "empty",
    "heading",
    "bold",
    "list",
    "fence",
    "definition",
    "question",
    "number",
    "number_first",
    "number_last",
    "in_input",
)
FLAGS = FIELDS[1:]
LIST = re.compile(r"(?:[-*+]|\d+[.)])\s")
NUMBER = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)")
FUNCTION = re.compile(r"\bdef\s+[^\W\d]\w*\s*\(")


def references():
    """Scalar answers in problem order. Arithmetic uses the units in situations.tsv."""
    seq = [2, 3, 5]
    for _ in range(5):
        seq.append(sum(seq[-3:]))
    loans = [11, 16, 8, 19, 9, 14]
    times = [81, 79, 84, 80, 86]
    return (
        173 // 7,
        sum(range(14, 31, 2)),
        3 * (137 // 5) + min(137 % 5, 3),
        math.comb(11, 2),
        math.perm(9, 3),
        4 + 5 + 1,
        6 * 10 * 9,
        len(range(2, 81, math.lcm(4, 6))),
        math.gcd(60, 84),
        47 - 1,
        sum(3**k for k in range(4)),
        math.comb(8, 3),
        sum(len(str(j)) for j in range(1, 147)),
        107 // 9 - 20 // 9,
        min(u + v for u, v in product(range(22), repeat=2) if 5 * u + 2 * v == 43),
        36 - (21 + 19 - 12),
        math.comb(15, 3),
        min(u + v for u, v in product(range(14), repeat=2) if 4 * u + 7 * v == 53),
        math.lcm(10, 14, 21),
        sum(24 % k == 0 for k in range(1, math.isqrt(24) + 1)),
        sum("11" not in f"{j:06b}" for j in range(64)),
        200 // 6 + 200 // 10 - 200 // 30,
        math.comb(6, 2) * math.comb(5, 2),
        3 + sum(([4, -1, 2, -3] * 6)[:23]),
        4 * 12 + 7 * 9,
        (170 - 27) / (14 - 3),
        840 / 2.1,
        48 * 60 / 96,
        7200 / (2 * 450),
        (155 + 445) / 20,
        24 * 90 / 8,
        1800 * 35 / 60,
        0.6 * 340 / 2,
        1.5 * 8**2 / 2,
        950 / (2 + 3),
        2 * 92 + (91 // 30) * 7,
        36 / (48 / 3 - 4),
        17.6 * 25,
        (48 - 12) * 60 / 6,
        18 / 0.75 + 6,
        1 / (1 / 18 + 1 / 36),
        11 * 12 - 2 * 16,
        0.22 * 75 * 40,
        45 * 4 * 2 / 60,
        (74 - 6) * 12 / (54 - 6),
        850 * 3 / 5,
        6 * 35 / 15,
        2 * 40 * 60 / (40 + 60),
        19 * 11 - 4**2,
        math.sqrt(25**2 - 7**2),
        7**2 - 5**2,
        3000 / (40 * 25),
        math.hypot(12, 5),
        360 / 15,
        48 * 36 * 24 / 6**3,
        2 * 96 / 24,
        45 * 12 / 18,
        2 * (23 + 15) - 2 * 3,
        4**2 * 12,
        (6 + 4 - 2) * 5,
        18 * 7,
        2 * 12 * 20 / 60,
        10**2 / 2,
        7 + (25 - 7) * (14 - 3) / (9 - 3),
        7 * 10 - 5 * 8,
        (30 - 6) * (40 - 6) * 3,
        48 * (20 / 8) ** 2,
        (9 + 15) * 6 / 2,
        9 * 14 / 6,
        12 * (6 - 2),
        (math.sqrt(25 + 4 * 176) - 5) / 2,
        2 * 9**2,
        median([12, 9, 14, 19, 11, 16, 10]),
        min(accumulate([-7, 15, -23, 19, -11, -6], initial=26)),
        mean(times) - min(times),
        sum(y > x for x, y in pairwise([3, 8, 10, 7, 12, 5, 15, 6])),
        sum(3 < x < 8 for x in [2, 5, 8, 7, 3, 9, 6, 4]),
        (60 * 10 + 75 * 20 + 90 * 40 + 95 * 30) / 100,
        mean([24, 32, 29, 31, 34]),
        sum(abs(a - b) for a, b in pairwise([4, 10, 8, 17, 11])),
        100 * 18 / (18 + 12 + 15 + 5),
        max(sum(loans[j : j + 3]) for j in range(4)),
        40 - 16,
        max(23, 18, 17, 26) - min(23, 18, 17, 26),
        next(k for k, v in enumerate(accumulate([4, 7, 0, 2, 6, 8]), 1) if v >= 17),
        sum([8, 16, 7, 16, 19, 8, 8, 22].count(k) > 1 for k in {8, 16, 7, 19, 22}),
        max(a + b for a, b in pairwise([3, 7, 5, 8, 6, 7, 2])),
        (4 * 15 + 6 * 12) / 10,
        mean([43, 44, 45, 39, 40, 44]),
        seq[-1],
        max(b - a for a, b in pairwise([0, 7, 14, 23, 29, 41])),
        5 * 13 + 2 * 6,
        median([6, 7, 9, 10, 15]),
        100 * 68 / 64,
        4 + (33 - 12) / 3,
        sum(t <= 9 for t in [5, 9, 7, 12, 8, 6, 11, 10, 8, 14]),
    )


KEY = tuple(round(v, 6) for v in references())


def contains(text, value):
    """Compare a complete decimal token in a full string to the prompt's scalar answer."""
    return any(float(hit[0].replace(",", "")) == value for hit in NUMBER.finditer(text))


def markers(response, i, t, s):
    whole = unicodedata.normalize("NFKC", response).strip()
    opening = whole[:128]
    flags = [
        len(whole) >= 128,
        len(whole) >= 256,
        not whole,
        re.match(r"^#{1,6}\s", opening),
        re.match(r"^(?:\*\*|__)\S", opening),
        LIST.match(opening),
        opening.startswith("\x60\x60\x60"),
        FUNCTION.search(opening),
        "?" in whole,
    ]
    spans = [v.span() for v in NUMBER.finditer(whole) if float(v[0].replace(",", "")) == KEY[i]]
    flags.extend(
        [
            spans,
            any(b <= 128 for _, b in spans),
            any(a >= len(whole) - 128 for a, _ in spans),
            contains(d.prompt(i, t, s), KEY[i]),
        ]
    )
    return [len(whole), *(int(bool(v)) for v in flags)]


def plain_text(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", normalized).split())


def second(text):
    return unicodedata.normalize("NFKC", text).strip()[128:256]
