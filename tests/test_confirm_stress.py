import numpy as np
from experiments.confirm import stress as s


def test_decisions_separate_different_gaps_from_opposite_signs():
    table = [
        ["opposite", k, 96, 0, low, high, 3]
        for k, (low, high) in zip(s.LABELS, [(1, 2), (-2, 0), (1, 3)], strict=True)
    ]
    out = s.decisions(table)
    assert out["H_positive"] and not out["last_negative"] and not out["all_three"]
    table[1][5] = -0.25
    assert s.decisions(table)["all_three"]
    table[2][4] = 0
    assert not s.decisions(table)["H_positive"] and not s.decisions(table)["all_three"]


def test_opposite_and_standard_sampling_use_common_case_ids():
    assert len(s.CONTROLS) == 24 and tuple(s.original.selected("5d")) == s.CONTROLS
    assert len(s.expected_strict()) == 1536
    data = {}
    for name in ("opposite", "assigned", "disabled", "adaptive", *s.ARMS.values()):
        for model in s.MODELS:
            for i in range(96):
                for spec in range(2):
                    for draw in range(2):
                        data[name, model, i, spec, draw] = (
                            int(model == "48"),
                            int(model == "5"),
                            2,
                        )
    counts, rows = s.report(data)
    assert len(counts) == 16 and len(rows) == 45
    assert s.decisions(rows)["all_three"]
    assert sum(row[6] == 3 for row in rows) == 3
    for key, stat, n, m, low, high, _ in rows:
        expected = 0 if "_minus_" in key else {"first_gap": 100, "last_gap": -100, "H": 200}[stat]
        np.testing.assert_allclose([float(m), float(low), float(high)], expected)
        assert n in (24, 48, 96)
