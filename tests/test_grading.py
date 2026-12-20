from openbench.grading import grade, same_answer, unit_seen

NUMERIC = {"type": "numeric", "value": 13, "unit": "m/s", "rel_tol": 0.01}


def test_rel_tol() -> None:
    assert grade(13.12, NUMERIC)
    assert grade(12.88, NUMERIC)
    assert not grade(13.2, NUMERIC)


def test_default_rel_tol_is_one_percent() -> None:
    spec = {"type": "numeric", "value": 100}
    assert grade(100.9, spec)
    assert not grade(101.1, spec)


def test_abs_tol_and_zero_value() -> None:
    zero = {"type": "numeric", "value": 0, "rel_tol": 0.01}
    assert grade(0.0, zero)
    assert not grade(0.001, zero)
    assert grade(0.001, {**zero, "abs_tol": 0.005})
    # the looser of the two tolerances applies
    assert grade(13.4, {**NUMERIC, "abs_tol": 0.5})


def test_unparsed_and_wrong_types() -> None:
    assert not grade(None, NUMERIC)
    assert not grade("B", NUMERIC)


def test_choice() -> None:
    spec = {"type": "choice", "options": ["x", "y"], "value": "B"}
    assert grade("B", spec)
    assert grade("b", spec)
    assert not grade("A", spec)


def test_unit_seen_is_separate_from_correctness() -> None:
    assert unit_seen("13 m/s", NUMERIC) is True
    assert unit_seen("13", NUMERIC) is False
    assert unit_seen("13 mm/s2", {**NUMERIC, "unit": "m/s"}) is False
    assert unit_seen("75 %", {"type": "numeric", "value": 75, "unit": "%"}) is True
    assert unit_seen("13", {"type": "numeric", "value": 13}) is None
    assert grade(13.0, NUMERIC)  # correct without the unit


def test_same_answer() -> None:
    assert same_answer(13.0, 13.05, NUMERIC)
    assert not same_answer(13.0, 19.0, NUMERIC)
    assert not same_answer(None, None, NUMERIC)
