"""Code extraction is syntax-only and the two panels stay disjoint."""

import pytest
from experiments.delivery import assess, design, parse
from experiments.replication import design as bank


def check(text, stop="end_turn"):
    return dict(zip(parse.MEASURES, parse.flags(text, stop), strict=True))


def test_parsing_a_candidate_does_not_execute_code():
    example = "raise RuntimeError()\ndef charge(n):\n    return n/2"
    s = check("```python\n" + example + "\n```")
    assert s["closed_function"] and s["function"] and s["fence_pair"]
    assert check("Try this.\n" + example + "\nExplanation follows.")["function"]
    s = check("```python\n" + example, "max_tokens")
    assert s["function"] and not s["closed_function"] and s["cap"]
    assert not check("def solve(n):\n    return n +")["function"]
    assert not check("def solve(n):\n    return")["function"]
    assert not check("def answer(): return 42")["function"]
    assert not check('def solve(n):\n    "return 42"')["function"]
    assert not check("", "refusal")["function"]
    assert check("async def g(\n   z,\n) -> int:\n    if z:\n        return 2")["function"]
    assert not parse.parseable("def outer(n):\n    def inner(k): return 1")
    assert check("~~~python\ndef foo(*args): return None\n~~~")["closed_function"]


def test_factorial_plan():
    assert len(design.cells()) == len({design.key(x) for x in design.order()}) == 1536
    assert design.reserve() == pytest.approx(20.13696)
    assert design.reserve() < design.LIMIT
    assert (
        design.plan()["sha256"]
        == "913b8ff269c8ff4c10d84f442968c0479eab0c8e1da654eaf2388db25d5d2945"
    )
    assert {x for _, x in design.original.cases("test")}.isdisjoint(bank.situations())
    for i in range(48):
        for w in range(2):
            x = design.prompt(i, w, "standard")
            assert design.prompt(i, w, "first").replace(" " + design.INSTRUCTION, "") == x
    for row in design.cells()[:25]:
        assert design.request(row)["params"]["max_tokens"] == row[3]
    assert len(list(assess.observations("discovery"))) == 2496


def test_reduction_requires_replication():
    def simulated(replicates):
        cells = {}
        for key, _ in assess.observations("heldout"):
            m, i, _s, _b, n, p = key
            reject = m == "5" and n == 512 and p == "standard" and i % 3 == 0 and replicates
            record = {k: 0 for k in assess.FIELDS}
            record.update(
                {"function": int(not reject), "terminated": 1, "input": 88, "output": 123}
            )
            cells[key] = record
        return assess.analysis("heldout", cells)[-1]

    positive = simulated(True)
    assert positive["repeated"] and positive["first_recovery"] and positive["limit_recovery"]
    assert positive["function"]["initial"][0] == pytest.approx(100 / 3)
    negative = simulated(False)
    assert not (negative["repeated"] or negative["first_recovery"] or negative["limit_recovery"])


def test_direction_of_change():
    import numpy as np
    from experiments.delivery import timing

    a = np.array([1.0, 5.0, 9.0])
    b = np.zeros(3)
    c = np.array([4.0, 3.0, 2.0])
    z = timing.operations({"47_48": a, "48_5": b, "5_55": c}, "function")
    assert np.array_equal(z["earlier_minus_target"], a)
    assert np.array_equal(z["target_minus_later"], -c)
    assert np.array_equal(z["target_minus_flanks"], -(a + c) / 2)


def test_suffix_check():
    from experiments.delivery.inspection import potential_cut

    assert potential_cut("def solve(radius):\n    return radi") == (True, True)
    assert potential_cut("def solve(radius):\n    return radius") == (True, False)
    assert potential_cut("def solve(n):\n    return n\nText ends in n") == (False, False)
    assert potential_cut("def solve(n):\n    return 2 * n +") == (False, False)
    assert potential_cut("def solve(n):\n    return 1") == (False, False)


def test_lengths_do_not_peek_past_window():
    import numpy as np
    from experiments.shift.windows import measure

    x = np.full((4, 3, 2, 2), "x" * 32 + "tail", dtype=object)
    x[2:, 1] = "x" * 32 + " a different opening"
    assert measure(x, 32)[3] == pytest.approx(0)
    assert measure(x, 64)[3] > 0
    assert measure(x, 128)[3] == pytest.approx(measure(x, 64)[3])
    with pytest.raises(ValueError):
        measure(x, 31)


def test_synthetic_extraction_examples():
    import json

    from experiments.delivery import inspection

    records = json.loads((design.ROOT / "examples.json").read_text())
    assert len(records) == 8
    for row in records:
        yes, strict = parse.flags(row["reply"], "max_tokens")[:2]
        assert (yes, strict) == (row["extract"], row["closed"]), row["name"]
        assert inspection.potential_cut(row["reply"])[1] == row["suffix"]
