"""Turning raw model text into actions and answers.

Plain-protocol heuristic (no tags to read): a reply is an `ask` when its text, after
stripping <think> blocks and trailing markdown, ends with "?" and contains no final-answer
marker (\\boxed{, "final answer", "answer is", "ANSWER:"). Any other non-empty reply is an
`answer`; an empty reply is `other`. The question is the last sentence of the last line.
"""

import re
from dataclasses import dataclass
from typing import Any, Literal

ActionKind = Literal["ask", "answer", "other"]
AnswerParse = Literal["tag", "fallback", "none"]

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TAG_LINE = re.compile(
    r"^[ \t>*_#-]*(ANSWER|ASK)[*_]*[ \t]*:[*_]*[ \t]*(.*?)[ \t*_]*$", re.MULTILINE
)
_FINAL_MARKER = re.compile(r"\\boxed\{|final answer|answer is|ANSWER:", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Stripped:
    text: str
    think_chars: int


def strip_think(raw: str) -> Stripped:
    """Remove <think> blocks. Handles a missing opening tag (some chat templates put it in
    the prompt) and an unterminated block (output cut off while thinking)."""
    think = 0

    def drop(match: re.Match[str]) -> str:
        nonlocal think
        think += len(match.group(1))
        return ""

    text = _THINK_BLOCK.sub(drop, raw)
    if "</think>" in text:
        head, _, text = text.rpartition("</think>")
        think += len(head.replace("<think>", ""))
    elif "<think>" in text:
        text, _, rest = text.partition("<think>")
        think += len(rest)
    return Stripped(text.strip(), think)


@dataclass(frozen=True)
class Tag:
    kind: Literal["ANSWER", "ASK"]
    text: str


def last_tag(text: str) -> Tag | None:
    matches = _TAG_LINE.findall(text)
    if not matches:
        return None
    kind, body = matches[-1]
    return Tag(kind, body.strip())


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    source: Literal["tag", "heuristic"]
    question: str | None


def classify(text: str, protocol: str) -> Action:
    if protocol == "tagged":
        tag = last_tag(text)
        if tag is None:
            return Action("other", "tag", None)
        if tag.kind == "ASK":
            return Action("ask", "tag", tag.text)
        return Action("answer", "tag", None)
    body = text.strip().rstrip("*_` \n")
    if not body:
        return Action("other", "heuristic", None)
    if body.endswith("?") and not _FINAL_MARKER.search(body):
        last_line = body.splitlines()[-1].strip()
        return Action("ask", "heuristic", _SENTENCE_SPLIT.split(last_line)[-1])
    return Action("answer", "heuristic", None)


def keyword_hit(question: str | None, keywords: list[str]) -> bool:
    if not question:
        return False
    lowered = question.lower()
    return any(k.lower() in lowered for k in keywords)


# ---------------------------------------------------------------- numbers

_SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_NUMBER_RE = re.compile(
    rf"(?<![\w.^])(?P<sign>[-+])?(?P<mant>{_NUM})"  # "^" keeps unit exponents (m/s^2) out
    rf"(?:\s*[eE](?P<e1>[-+]?\d+)"
    rf"|\s*[×xX*]\s*10\s*\^\s*\{{?\s*(?P<e2>[-+]?\d+)\s*\}}?"
    rf"|\s*[×xX*]\s*10(?P<e3>[⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))?"
    rf"(?:\s*/\s*(?P<den>{_NUM}))?"
    rf"(?P<pct>\s*%)?"
)


@dataclass(frozen=True)
class ParsedNumber:
    value: float
    unit: str | None


def _normalize(text: str) -> str:
    t = re.sub(r"\\boxed\{([^{}]*)\}", r" \1 ", text)
    t = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", t)
    for latex, plain in (
        ("\\(", " "), ("\\)", " "), ("\\[", " "), ("\\]", " "), ("$", " "),
        ("\\times", "×"), ("\\cdot", "×"), ("·", "×"), ("\\approx", " "), ("\\%", "%"),
        ("\\,", ""), ("\u2009", ""), ("\u202f", ""), ("−", "-"), ("≈", " "), ("~", " "),
    ):
        t = t.replace(latex, plain)
    return t


def find_numbers(text: str) -> list[ParsedNumber]:
    found: list[ParsedNumber] = []
    for m in _NUMBER_RE.finditer(_normalize(text)):
        value = float(m["mant"].replace(",", ""))
        exponent = m["e1"] or m["e2"] or (m["e3"] and m["e3"].translate(_SUPERSCRIPT))
        if exponent:
            value *= 10.0 ** int(exponent)
        if m["den"]:
            den = float(m["den"].replace(",", ""))
            if den == 0:
                continue
            value /= den
        if m["sign"] == "-":
            value = -value
        found.append(ParsedNumber(value, "%" if m["pct"] else None))
    return found


def parse_number(text: str, pick: Literal["first", "last"] = "last") -> ParsedNumber | None:
    numbers = find_numbers(text)
    if not numbers:
        return None
    return numbers[0] if pick == "first" else numbers[-1]


# ---------------------------------------------------------------- choices

_CHOICE_STRICT = re.compile(r"^\s*\(?([A-Z])\)?(?:[.):]|\s|$)")
_CHOICE_BOXED = re.compile(r"\\boxed\{\s*\(?([A-Z])\)?\s*\}")
_CHOICE_PHRASE = re.compile(
    r"\b(?:answer|option|choice)\s*(?:is\s*)?[:\s]\s*\(?((?-i:[A-Z]))\)?(?![A-Za-z])",
    re.IGNORECASE,
)


def parse_choice(text: str, n_options: int, *, allow_leading: bool = True) -> str | None:
    """`allow_leading` accepts a bare leading letter ("B. text"); off for arbitrary reply
    lines, where "A cart starts..." would otherwise read as option A."""
    valid = {chr(ord("A") + i) for i in range(n_options)}
    for pattern in (_CHOICE_BOXED, _CHOICE_PHRASE):
        hits = [h for h in pattern.findall(text) if h in valid]
        if hits:
            return hits[-1]
    m = _CHOICE_STRICT.match(text) if allow_leading else None
    if m and m[1] in valid:
        return m[1]
    return None


# ---------------------------------------------------------------- final answers


@dataclass(frozen=True)
class FinalAnswer:
    text: str | None  # the span the answer was read from
    value: float | str | None
    parse: AnswerParse


def _parse_value(text: str, spec: dict[str, Any], *, from_tag: bool) -> float | str | None:
    if spec["type"] == "choice":
        short = len(text.strip()) <= 4
        return parse_choice(text, len(spec["options"]), allow_leading=from_tag or short)
    if from_tag:
        # "v = 4 + 2*3 = 13 m/s (about 47 km/h)": the value after the last "=", first number.
        parsed = parse_number(text.rpartition("=")[2], pick="first")
    else:
        parsed = parse_number(text, pick="last")
    return parsed.value if parsed else None


def extract_final(text: str, protocol: str, spec: dict[str, Any]) -> FinalAnswer:
    """Tagged: the text after the last ANSWER:. Otherwise (plain, or no tag): the last line
    that holds a parseable answer, read as a fallback."""
    if protocol == "tagged":
        tag = last_tag(text)
        if tag is not None and tag.kind == "ANSWER":
            return FinalAnswer(tag.text, _parse_value(tag.text, spec, from_tag=True), "tag")
    for line in reversed(text.splitlines()):
        if line.strip():
            value = _parse_value(line, spec, from_tag=False)
            if value is not None:
                return FinalAnswer(line.strip(), value, "fallback")
    return FinalAnswer(None, None, "none")
