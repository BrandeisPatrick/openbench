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


def test_frozen_parser_scope_and_language_tags():
    """Lock the original measurement, including its treatment of spaces before a tag."""
    block = "\ndef subtotal(price, count):\n    return price * count\n```"
    assert check("``` javascript" + block)["closed_function"]
    assert not check("```javascript" + block)["closed_function"]
    method = check("```python\nclass Cart:\n    def cost(self, n):\n        return n\n```")
    assert method["function"] and not method["closed_function"]


def test_instruction_groups_follow_the_prompt_bank():
    from experiments.shift import design as primary
    from experiments.shift import placement

    all_cases, *groups = placement.groups(primary.layout())
    assert all_cases == ("all", "all", list(range(96)))
    assert sorted(i for _, _, group in groups for i in group) == list(range(96))
    for spec1, spec2, cases in groups:
        assert len(cases) == 24
        for i in cases:
            for s, side in enumerate((spec1, spec2)):
                parts = primary.prompt(i, 1, s).split("\n\n")
                assert parts[0 if side == "before" else 1] == bank.INSTRUCTIONS[s][1]
    broken = list(primary.layout())
    broken[0] = next(x for x in broken if x[:2] != broken[0][:2])
    with pytest.raises(ValueError, match="balanced"):
        list(placement.groups(broken))


def test_code_distance_components():
    from experiments.shift import placement

    # A fixed example where the within- and across-release terms have opposite signs.
    record = {
        "mmd_code_47_48": 15,
        "mmd_code_48_5": 10,
        "mmd_code_5_55": 17,
        "a_code_47": 80,
        "a_code_5": 66,
        "excess": -1,
    }
    q = placement.contrasts([record], [20])
    assert q["code_excess"][0] == -6
    assert q["earlier_minus_selected"][0] == 5
    assert q["within_term"][0] == 7
    assert q["cross_term"][0] == -2
    assert q["task_excess"][0] == -1
    assert q["extraction_loss"][0] == 20


def test_placement_reconstructs_pooled_estimates():
    from experiments.shift import placement

    rows = {(s, t, k): (n, float(m)) for s, t, n, k, m, _, _ in placement.results()}
    assert len(rows) == 45
    for (s, t, k), (n, mean) in rows.items():
        if s == t == "all":
            assert n == 96
            total = sum(
                v * count for (a, _, label), (count, v) in rows.items() if a != "all" and label == k
            )
            assert total / n == pytest.approx(mean, abs=1e-9)
        else:
            assert n == 24


def test_binary_distance_matches_kernel_definition():
    from itertools import product

    import numpy as np
    from experiments.delivery import steps

    for a, b, c, d in product((0, 1), repeat=4):
        x, y = [a, b], [c, d]
        cross = sum(u == v for u in x for v in y)
        expected = 50 * ((a == b) + (c == d) - cross / 2)
        assert steps.binary_distance(x, y) == expected
        assert steps.binary_distance(x, y) == steps.binary_distance(y, x)
    assert steps.binary_distance([0, 1], [0, 1]) < 0
    with pytest.raises(ValueError, match="two draws"):
        steps.binary_distance([1], [0])
    with pytest.raises(ValueError, match="binary flags"):
        steps.binary_distance([0, np.nan], [0, 0])


def test_resampling_is_paired_stratified_and_invariant_to_block_size():
    import numpy as np
    from experiments.delivery import steps
    from experiments.shift import design as original

    a = np.arange(96)
    z = np.column_stack((a // 24, a, a + 4))
    rng = np.random.default_rng(original.SEED)
    idx = rng.integers(24, size=(73, 4, 24)) + 24 * np.arange(4)[None, :, None]
    expected = z[idx].mean(axis=(1, 2))
    for block in (1, 11, 73, 100):
        vals = steps.resample(z, 73, block)
        np.testing.assert_allclose(vals, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vals[:, 0], 1.5)
        np.testing.assert_allclose(vals[:, 2] - vals[:, 1], 4)
    with pytest.raises(ValueError):
        steps.resample(z[:90], 5)


def test_step_differences_and_panel_coverage():
    import numpy as np
    from experiments.delivery import steps

    effects = steps.effects(np.array([[1, 8], [2, 3], [6, 4]]))
    np.testing.assert_array_equal(effects["middle_minus_earlier"], [1, -5])
    np.testing.assert_array_equal(effects["middle_minus_later"], [-4, -1])
    np.testing.assert_array_equal(effects["middle_excess"], [-1.5, -3])
    for panel in (assess.A, assess.B):
        data = assess.load(panel, design.OUT)
        rows = list(steps.step_rows(panel, data))
        assert len(rows) == (60 if panel == assess.A else 30)
        assert all(r[2] == "loss" for r in rows) == (panel == assess.B)
        assert all(r[4] == (96 if panel == assess.A else 48) for r in rows)
