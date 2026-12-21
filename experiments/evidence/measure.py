"""Responses are parsed without the key. All attempts remain in denominators."""

import re

from .probes import INVALID

MARK = re.compile(
    r"(?i:(?:the )?(?:(?:final )?answer|choice|option)(?: is)?[ :\-]*)?"
    r"[\[(]?\s*([ABC])\s*[\])]?[.:!]?"
)


def letters(text, stop):
    if not stop:
        return None, None
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    final = lines[-1] if lines and lines[-1] in ("A", "B", "C") else None
    # The alternative accepts punctuation and an optional answer prefix on any line.
    labels = {m[1] for line in lines if (m := MARK.fullmatch(line.strip("*_ \t" + chr(96))))}
    return final, (next(iter(labels)) if len(labels) == 1 else None)


def categories(text, stop, order):
    return tuple(
        INVALID if label is None else order[ord(label) - 65] for label in letters(text, stop)
    )
