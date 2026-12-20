import re
from typing import Any

DEFAULT_REL_TOL = 0.01


def grade(value: float | str | None, spec: dict[str, Any]) -> bool:
    """Correctness depends on the number (or letter) only, never on units."""
    if value is None:
        return False
    if spec["type"] == "choice":
        return isinstance(value, str) and value.upper() == str(spec["value"]).upper()
    if isinstance(value, str):
        return False
    expected = float(spec["value"])
    rel = float(spec.get("rel_tol", DEFAULT_REL_TOL))
    tol = max(float(spec.get("abs_tol") or 0.0), rel * abs(expected))
    return abs(float(value) - expected) <= tol


def same_answer(a: float | str | None, b: float | str | None, spec: dict[str, Any]) -> bool:
    """Two parsed answers agree, judged with the tolerance of `spec`."""
    if a is None or b is None:
        return False
    return grade(b, {**spec, "value": a})


def unit_seen(text: str | None, spec: dict[str, Any]) -> bool | None:
    unit = spec.get("unit")
    if spec["type"] != "numeric" or not unit:
        return None
    if not text:
        return False
    return re.search(rf"(?<![A-Za-z]){re.escape(unit)}(?![A-Za-z])", text) is not None
