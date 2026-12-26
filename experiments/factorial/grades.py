"""Frozen machine grade, independent numeric diagnostic and reward rules."""

import re

from .design import RULES

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.0+)?"
BOX = re.compile(r"\\boxed\s*\{\s*(" + NUMBER + r")\s*\}")
TRAILER = r"[\s.$*\x60!]*(?:\\[\])]\s*)?[\s.$*\x60!]*\Z"
FINISH = re.compile(TRAILER)
END_VALUE = re.compile(r"(?<![\w.,/\-+])(" + NUMBER + r")(?=" + TRAILER + r")")


def integer(v):
    return int(v.split(".")[0].replace(",", ""))


def parse(text):
    """Only a complete final numeric box can pass. Missing values stay unresolved for C."""
    boxes = list(BOX.finditer(text))
    if boxes and FINISH.fullmatch(text[boxes[-1].end() :]):
        return True, integer(boxes[-1].group(1))
    match = END_VALUE.search(text)
    if not match:
        return False, None
    before = text[: match.start()].rstrip()
    if before.endswith(("/", "\\frac", "^", "-", "+")):
        return False, None
    return False, integer(match.group(1))


def classify(text, gold):
    boxed, value = parse(text)
    code = (
        "missing"
        if value is None
        else ("right" if value == gold else "near" if abs(value - gold) == 1 else "other")
    )
    return int(boxed and value == gold), code, value


def reward(rule, m, j):
    if m not in (0, 1) or j not in (0, 1):
        raise ValueError("All training grades must be complete")
    if rule == RULES[0]:
        return float(m)
    if rule == RULES[1]:
        return float(max(m, j))
    if rule == RULES[2]:
        return m * (1 + j) / 2
    raise ValueError("Unknown rule")
