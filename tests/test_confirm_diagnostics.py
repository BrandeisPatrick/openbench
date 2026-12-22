import numpy as np
from experiments.confirm import diagnostics as s


def test_public_sensitivity_preserves_ties_and_uses_four_draws():
    z = np.zeros(96)
    stats = {
        k: z
        for k in (
            "D",
            "L",
            "P",
            "E",
            "loss_selected",
            "loss_later",
            "strict_selected",
            "strict_later",
        )
    }
    stats.update(
        {
            f"binary_{key}_{i}": z
            for key in ("function", "closed_function", "def128")
            for i in range(3)
        }
    )
    assert s.distribution(stats)[4] == [0, 0, 96]
    data = {("5", i, 1, 0, 0, 0): {"refused": 1, "chars": 0} for i in range(96)}
    data.update({("5", i, 1, 0, 0, 1): {"refused": 1, "chars": 0} for i in range(96)})
    table = {name: float(val) for name, val, *_ in s.comparisons(data, stats)}
    assert table["L_credit_refusals"] == table["loss_credit_refusals"] == -25
    assert table["middle_minus_later_function"] == 0
    cases = dict((name, n) for name, n, *_ in s.slices(data, stats))
    assert cases["assigned"] == 96
    assert "full_code" not in cases
    assert "full_all" not in cases
    assert all(cases["topic_" + str(i)] == 24 for i in range(4))
    assert np.array_equal(stats["L"], z)
