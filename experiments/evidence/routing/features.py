"""Positive semidefinite text similarities defined before inspecting any openings."""

import math
import re
import unicodedata
from collections import Counter
from functools import cache

VIEWS = ("prefix", "literal", "shape")
WIDTHS = (1, 4, 12, 32)


def rendered(text):
    return unicodedata.normalize("NFKC", text).strip()[:128]


def unit(counter):
    z = math.sqrt(sum(value**2 for value in counter.values()))
    return {k: v / z for k, v in counter.items()}


def trigrams(s):
    padded = "\x02\x02" + s + "\x03\x03"
    return unit(Counter(padded[i : i + 3] for i in range(len(padded) - 2)))


def skeleton(s):
    def abstract(m):
        word = m.group()
        if word[0].isdigit():
            return "0"
        if word[0].isalpha():
            return "U" if word.isupper() else "T" if word[0].isupper() else "w"
        if word.isspace():
            return "\n" if "\n" in word else " "
        return word

    return re.sub(r"[^\W\d_]+|\d+|\s+|.", abstract, s, flags=re.S)


@cache
def features(text):
    start = rendered(text)
    simple = re.sub(r"\s+", " ", re.sub(r"\d+", "#", start.casefold()))
    return ({(n, simple[:n]): 0.5 for n in WIDTHS}, trigrams(simple), trigrams(skeleton(start)))


def dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return math.fsum(value * b.get(key, 0.0) for key, value in a.items())
