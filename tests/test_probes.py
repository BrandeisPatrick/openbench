import json
from pathlib import Path
from typing import Any

import pytest

from openbench.probes import check_item, validate_file
from tests.conftest import FIXTURE


def errors_of(item: dict[str, Any]) -> list[str]:
    return check_item(item)[0]


def test_fixture_is_valid() -> None:
    result = validate_file(FIXTURE)
    assert result.errors == []
    assert result.warnings == []
    assert len(result.items) == 4
    kinds = {i["checkable"]["answer"]["type"] for i in result.items}
    assert kinds == {"numeric", "choice"}
    assert any("missing_fact" not in i for i in result.items)


@pytest.mark.parametrize("key", ["id", "set", "domain", "status", "source", "checkable"])
def test_required_keys(cart: dict[str, Any], key: str) -> None:
    del cart[key]
    assert errors_of(cart)


@pytest.mark.parametrize(
    ("key", "value"),
    [("set", "dev"), ("status", "done"), ("difficulty", 0), ("difficulty", 6),
     ("difficulty", 2.5), ("difficulty", True), ("domain", "")],
)
def test_enum_and_range_values(cart: dict[str, Any], key: str, value: Any) -> None:
    cart[key] = value
    assert errors_of(cart)


def test_difficulty_may_be_int_or_null(cart: dict[str, Any]) -> None:
    for value in (None, 1, 5):
        cart["difficulty"] = value
        assert errors_of(cart) == []


def test_source_kinds(cart: dict[str, Any]) -> None:
    cart["source"] = {"kind": "scraped"}
    assert errors_of(cart)
    cart["source"] = {"kind": "public", "benchmark": "gpqa"}
    assert any("item_id" in e for e in errors_of(cart))
    cart["source"] = {"kind": "public", "benchmark": "gpqa", "item_id": "17"}
    assert errors_of(cart) == []
    cart["source"] = {"kind": "rewrite"}
    assert any("source.of" in e for e in errors_of(cart))
    cart["source"] = {"kind": "rewrite", "of": "gpqa/17"}
    assert errors_of(cart) == []


def test_numeric_answer_rules(cart: dict[str, Any]) -> None:
    answer = cart["checkable"]["answer"]
    answer["value"] = "13"
    assert errors_of(cart)
    answer["value"] = 13
    answer["rel_tol"] = -1
    assert errors_of(cart)
    answer["rel_tol"] = 0.01
    answer["type"] = "text"
    assert errors_of(cart)


def test_choice_answer_rules(items: list[dict[str, Any]]) -> None:
    gas = items[1]
    assert errors_of(gas) == []
    gas["checkable"]["answer"]["value"] = "E"  # only four options
    assert any("checkable.answer.value" in e for e in errors_of(gas))
    gas["checkable"]["answer"]["value"] = "B"
    gas["checkable"]["answer"]["options"] = []
    assert errors_of(gas)


def test_missing_fact_needs_two_replies_labelled_a_b(cart: dict[str, Any]) -> None:
    replies = cart["missing_fact"]["replies"]
    cart["missing_fact"]["replies"] = replies[:1]
    assert any("exactly two" in e for e in errors_of(cart))
    replies[1]["label"] = "c"
    cart["missing_fact"]["replies"] = replies
    assert any("labels" in e for e in errors_of(cart))


def test_missing_fact_reply_answers_must_differ(cart: dict[str, Any]) -> None:
    cart["missing_fact"]["replies"][1]["answer"]["value"] = 13
    assert any("different answers" in e for e in errors_of(cart))


def test_reply_a_must_equal_checkable_answer(cart: dict[str, Any]) -> None:
    cart["missing_fact"]["replies"][0]["answer"]["value"] = 14
    assert any("must equal checkable.answer" in e for e in errors_of(cart))


def test_ask_keywords_non_empty(cart: dict[str, Any]) -> None:
    cart["missing_fact"]["ask_keywords"] = []
    assert any("ask_keywords" in e for e in errors_of(cart))


def test_reply_text_in_prompt_is_a_warning(cart: dict[str, Any]) -> None:
    cart["missing_fact"]["prompt"] += " The force acts for 3 seconds."
    errors, warnings = check_item(cart)
    assert errors == []
    assert any("verbatim" in w for w in warnings)


def test_optional_blocks_need_prompts(cart: dict[str, Any]) -> None:
    cart["open"] = {"rubric": ["x"]}
    cart["ill_posed"] = {"prompt": ""}
    errs = errors_of(cart)
    assert any(e.startswith("open.prompt") for e in errs)
    assert any(e.startswith("ill_posed.prompt") for e in errs)


def test_file_level_checks(tmp_path: Path, cart: dict[str, Any]) -> None:
    path = tmp_path / "probes.jsonl"
    path.write_text(json.dumps(cart) + "\n{not json\n" + json.dumps(cart) + "\n")
    result = validate_file(path)
    assert any("invalid JSON" in e for e in result.errors)
    assert any("duplicate id" in e for e in result.errors)
