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


def test_instruction_splits_recover_balanced_placements():
    data, vectors, _ = s.observations.read()
    scores = s.analysis.assemble(data, vectors)[0]
    result = s.detail(data, vectors, scores)
    assert len(result) == 49
    m = {(spec, pos, key): float(value) for spec, pos, key, value, *_ in result}
    for key in ("D", "L", "P", "loss_selected", "strict_selected"):
        assert np.isclose(m[0, "interaction", key], -2 * scores["order_difference"][key].mean())
        assert np.isclose(
            sum(m[spec, pos, key] for spec in (1, 2) for pos in ("before", "after")) / 4,
            scores["all_positions"][key].mean(),
        )
    for v in s.d.VERSIONS:
        summary = [row[2:] for row in s.stops(data) if row[0] == v]
        assert np.sum(summary, axis=0)[0] == 384
        assert all(0 <= n_strict + close <= primary <= n for n, primary, n_strict, close in summary)


def test_between_panel_intervals_use_independent_draws_and_fixed_topics():
    x = np.arange(96, dtype=float)
    first = np.stack((x // 24, x), axis=1)
    second = first + np.array([3.0, -5.0])
    expected = s.difference(first, second, draws=1000)
    np.testing.assert_allclose(expected, s.difference(first, second, draws=1000, chunk=13))
    np.testing.assert_allclose(expected[0], [1.5, 4.5, 3, 3, 3])
    assert expected[1, 2] == -5 and expected[1, 3] < -5 < expected[1, 4]
