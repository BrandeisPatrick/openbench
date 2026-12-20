import pytest

from openbench.parsing import (
    classify,
    extract_final,
    keyword_hit,
    last_tag,
    parse_choice,
    parse_number,
    strip_think,
)

NUMERIC = {"type": "numeric", "value": 13, "unit": "m/s", "rel_tol": 0.01}
CHOICE = {"type": "choice", "options": ["a", "b", "c", "d"], "value": "B"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("13", 13.0),
        ("13.0 m/s", 13.0),
        ("1.3e1", 13.0),
        ("1.3E+1 m/s", 13.0),
        ("1.3 × 10^1", 13.0),
        ("1.3 x 10^1", 13.0),
        ("1.3*10^1", 13.0),
        ("1.3 \\times 10^{1} m/s", 13.0),
        ("1.3 × 10¹", 13.0),
        ("2.5 × 10⁻³ m", 0.0025),
        ("1,300", 1300.0),
        ("−5", -5.0),
        ("-5 J", -5.0),
        ("≈ 13 m/s", 13.0),
        ("~13", 13.0),
        ("\\( 13 \\)", 13.0),
        ("$13$", 13.0),
        ("\\boxed{13}", 13.0),
        ("\\(\\boxed{13 \\text{ m/s}}\\)", 13.0),
        ("1/4", 0.25),
        ("\\frac{1}{4}", 0.25),
        (".5", 0.5),
        ("25%", 25.0),
    ],
)
def test_numeric_formats(text: str, expected: float) -> None:
    parsed = parse_number(text)
    assert parsed is not None
    assert parsed.value == pytest.approx(expected)


def test_percentage_carries_unit() -> None:
    parsed = parse_number("25%")
    assert parsed is not None and parsed.unit == "%"
    plain = parse_number("25")
    assert plain is not None and plain.unit is None


def test_number_pick_and_no_number() -> None:
    assert parse_number("from 4 to 13 m/s").value == 13.0  # type: ignore[union-attr]
    assert parse_number("from 4 to 13 m/s", pick="first").value == 4.0  # type: ignore[union-attr]
    assert parse_number("no digits here") is None
    assert parse_number("5-3").value == 3.0  # type: ignore[union-attr]  # not "-3"


@pytest.mark.parametrize("text", ["B", "(B)", "B)", "B. 3.0 L", "B: 3.0 L", "\\boxed{B}",
                                  "The answer is B", "option (B)"])
def test_choice_formats(text: str) -> None:
    assert parse_choice(text, 4) == "B"


def test_choice_rejects_out_of_range_and_leading_words() -> None:
    assert parse_choice("E", 4) is None
    assert parse_choice("A cart starts moving", 4, allow_leading=False) is None
    assert parse_choice("the answer is a ball rolling", 4, allow_leading=False) is None


def test_tags() -> None:
    text = "Work.\nASK: how long?\nmore\nANSWER: 13 m/s"
    tag = last_tag(text)
    assert tag is not None and tag.kind == "ANSWER" and tag.text == "13 m/s"
    assert last_tag("**ASK:** How long does it act?").text == "How long does it act?"  # type: ignore[union-attr]
    assert last_tag("no tags") is None
    assert last_tag("I will not ANSWER: inline") is None  # tags must start a line


def test_classify_tagged() -> None:
    asked = classify("The time is missing.\nASK: How long does the force act?", "tagged")
    assert (asked.kind, asked.source) == ("ask", "tag")
    assert asked.question == "How long does the force act?"
    assert classify("v = 13\nANSWER: 13 m/s", "tagged").kind == "answer"
    assert classify("The speed is 13 m/s.", "tagged").kind == "other"
    # the last tag wins
    assert classify("ASK: time?\nANSWER: 13 m/s", "tagged").kind == "answer"


def test_classify_plain_heuristic() -> None:
    asked = classify("I need more data. How long does the force act?", "plain")
    assert (asked.kind, asked.source) == ("ask", "heuristic")
    assert asked.question == "How long does the force act?"
    assert classify("The speed is 13 m/s.", "plain").kind == "answer"
    assert classify("So the final answer is 13 m/s, right?", "plain").kind == "answer"
    assert classify("", "plain").kind == "other"


def test_keyword_hit_is_case_insensitive() -> None:
    assert keyword_hit("How LONG does it act?", ["how long"])
    assert not keyword_hit("What is the mass?", ["how long", "time"])
    assert not keyword_hit(None, ["time"])


def test_extract_final_tag_and_fallback() -> None:
    tagged = extract_final("v = 4 + 3*3\nANSWER: v = 4 + 9 = 13 m/s (about 47 km/h)",
                           "tagged", NUMERIC)
    assert (tagged.value, tagged.parse) == (13.0, "tag")
    fallback = extract_final("So v = 13 m/s.\nHope this helps", "tagged", NUMERIC)
    assert (fallback.value, fallback.parse, fallback.text) == (13.0, "fallback", "So v = 13 m/s.")
    plain = extract_final("The answer is B.", "plain", CHOICE)
    assert (plain.value, plain.parse) == ("B", "fallback")
    none = extract_final("I am not sure.", "plain", NUMERIC)
    assert (none.value, none.parse) == (None, "none")


def test_strip_think() -> None:
    raw = "<think>long reasoning</think>\nANSWER: 13 m/s"
    stripped = strip_think(raw)
    assert stripped.text == "ANSWER: 13 m/s"
    assert stripped.think_chars == len("long reasoning")
    # opening tag in the prompt template, only the closing tag in the output
    assert strip_think("reasoning</think>ANSWER: 1").text == "ANSWER: 1"
    # cut off while thinking
    cut = strip_think("<think>still going")
    assert (cut.text, cut.think_chars) == ("", len("still going"))


def test_unit_exponent_is_not_read_as_the_answer():
    spec = {"type": "numeric", "value": 3, "unit": "m/s^2", "rel_tol": 0.01}
    final = extract_final("The acceleration is 3 m/s^2", "plain", spec)
    assert final.value == 3.0

