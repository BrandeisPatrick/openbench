"""Loading and validating probe files (JSONL, one item per line)."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openbench.grading import same_answer

Item = dict[str, Any]

SETS = {"pilot", "main"}
STATUSES = {"draft", "verified", "excluded"}
SOURCE_KINDS = {"original", "public", "rewrite"}
KNOWN_KEYS = {
    "id", "set", "domain", "topic", "difficulty", "status", "source",
    "checkable", "open", "missing_fact", "ill_posed",
}


@dataclass
class Validation:
    items: list[Item] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _nonempty_str(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _check_answer(ans: Any, where: str) -> list[str]:
    if not isinstance(ans, dict):
        return [f"{where}: must be an object"]
    kind = ans.get("type")
    if kind == "numeric":
        errs = [] if _is_number(ans.get("value")) else [f"{where}.value: must be a number"]
        for tol in ("rel_tol", "abs_tol"):
            if tol in ans and not (_is_number(ans[tol]) and ans[tol] >= 0):
                errs.append(f"{where}.{tol}: must be a non-negative number")
        if "unit" in ans and not isinstance(ans["unit"], str):
            errs.append(f"{where}.unit: must be a string")
        return errs
    if kind == "choice":
        options = ans.get("options")
        if not (isinstance(options, list) and options and all(_nonempty_str(o) for o in options)):
            return [f"{where}.options: must be a non-empty list of strings"]
        letters = [chr(ord("A") + i) for i in range(len(options))]
        if ans.get("value") not in letters:
            return [f"{where}.value: must be one of {', '.join(letters)}"]
        return []
    return [f"{where}.type: must be 'numeric' or 'choice'"]


def _answers_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.get("type") != b.get("type"):
        return False
    if a["type"] == "choice":
        return a.get("options") == b.get("options") and a.get("value") == b.get("value")
    return same_answer(a["value"], b["value"], a)


def _check_prompt_block(block: Any, where: str) -> list[str]:
    if not isinstance(block, dict) or not _nonempty_str(block.get("prompt")):
        return [f"{where}.prompt: required non-empty string"]
    return []


def _check_missing_fact(mf: Any, checkable_answer: Any) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(mf, dict):
        return ["missing_fact: must be an object"], []
    errors += _check_prompt_block(mf, "missing_fact")
    if not _nonempty_str(mf.get("fact")):
        errors.append("missing_fact.fact: required non-empty string")
    kws = mf.get("ask_keywords")
    if not (isinstance(kws, list) and kws and all(_nonempty_str(k) for k in kws)):
        errors.append("missing_fact.ask_keywords: must be a non-empty list of strings")
    replies = mf.get("replies")
    if not (isinstance(replies, list) and len(replies) == 2):
        return [*errors, "missing_fact.replies: must hold exactly two replies"], warnings
    by_label = {r.get("label"): r for r in replies if isinstance(r, dict)}
    if set(by_label) != {"a", "b"}:
        return [*errors, "missing_fact.replies: labels must be 'a' and 'b'"], warnings
    answer_errors: list[str] = []
    for label, reply in sorted(by_label.items()):
        where = f"missing_fact.replies[{label}]"
        if not _nonempty_str(reply.get("text")):
            errors.append(f"{where}.text: required non-empty string")
        elif _nonempty_str(mf.get("prompt")) and reply["text"].strip() in mf["prompt"]:
            warnings.append(f"{where}.text appears verbatim in missing_fact.prompt")
        answer_errors += _check_answer(reply.get("answer"), f"{where}.answer")
    errors += answer_errors
    if not answer_errors:
        a, b = by_label["a"]["answer"], by_label["b"]["answer"]
        if _answers_equal(a, b):
            errors.append("missing_fact.replies: replies a and b must have different answers")
        checkable_ok = (isinstance(checkable_answer, dict)
                        and not _check_answer(checkable_answer, "checkable.answer"))
        if checkable_ok and not _answers_equal(a, checkable_answer):
            errors.append("missing_fact.replies[a].answer: must equal checkable.answer")
    return errors, warnings


def check_item(item: Any) -> tuple[list[str], list[str]]:
    if not isinstance(item, dict):
        return ["item must be a JSON object"], []
    errors: list[str] = []
    warnings = [f"unknown key '{k}'" for k in sorted(set(item) - KNOWN_KEYS)]
    if not _nonempty_str(item.get("id")):
        errors.append("id: required non-empty string")
    if item.get("set") not in SETS:
        errors.append(f"set: must be one of {sorted(SETS)}")
    if not _nonempty_str(item.get("domain")):
        errors.append("domain: required non-empty string")
    if item.get("status") not in STATUSES:
        errors.append(f"status: must be one of {sorted(STATUSES)}")
    if "topic" in item and item["topic"] is not None and not isinstance(item["topic"], str):
        errors.append("topic: must be a string")
    diff = item.get("difficulty")
    if diff is not None and not (isinstance(diff, int) and not isinstance(diff, bool)
                                 and 1 <= diff <= 5):
        errors.append("difficulty: must be an integer 1-5 or null")

    source = item.get("source")
    kind = source.get("kind") if isinstance(source, dict) else None
    if kind not in SOURCE_KINDS:
        errors.append(f"source.kind: must be one of {sorted(SOURCE_KINDS)}")
    elif kind == "public":
        for key in ("benchmark", "item_id"):
            if not source.get(key):
                errors.append(f"source.{key}: required when source.kind is 'public'")
    elif kind == "rewrite" and not source.get("of"):
        errors.append("source.of: required when source.kind is 'rewrite'")

    checkable = item.get("checkable")
    if not isinstance(checkable, dict):
        errors.append("checkable: required object")
        checkable = {}
    else:
        errors += _check_prompt_block(checkable, "checkable")
        errors += _check_answer(checkable.get("answer"), "checkable.answer")

    if "open" in item:
        errors += _check_prompt_block(item["open"], "open")
        rubric = item["open"].get("rubric") if isinstance(item["open"], dict) else None
        if rubric is not None and not (
            isinstance(rubric, list) and all(isinstance(r, str) for r in rubric)
        ):
            errors.append("open.rubric: must be a list of strings")
    if "ill_posed" in item:
        errors += _check_prompt_block(item["ill_posed"], "ill_posed")
    if "missing_fact" in item:
        mf_errors, mf_warnings = _check_missing_fact(item["missing_fact"], checkable.get("answer"))
        errors += mf_errors
        warnings += mf_warnings
        mf = item["missing_fact"]
        if isinstance(mf, dict) and mf.get("prompt") == checkable.get("prompt"):
            warnings.append("missing_fact.prompt is identical to checkable.prompt")
    return errors, warnings


def validate_file(path: Path) -> Validation:
    result = Validation()
    seen: dict[str, int] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            result.errors.append(f"line {lineno}: invalid JSON ({exc.msg})")
            continue
        label = f"line {lineno}"
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            label += f" ({item['id']})"
        errors, warnings = check_item(item)
        result.errors += [f"{label}: {e}" for e in errors]
        result.warnings += [f"{label}: {w}" for w in warnings]
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            if item["id"] in seen:
                result.errors.append(f"{label}: duplicate id (first on line {seen[item['id']]})")
            seen.setdefault(item["id"], lineno)
        if not errors:
            result.items.append(item)
    return result


def prompt_for(item: Item, condition: str) -> str | None:
    """The first-turn problem text for a condition, or None if the item lacks it."""
    block = item.get("checkable" if condition == "complete" else
                     "missing_fact" if condition == "missing" else condition)
    return block.get("prompt") if isinstance(block, dict) else None


def replies_by_label(item: Item) -> dict[str, dict[str, Any]]:
    return {r["label"]: r for r in item["missing_fact"]["replies"]}
