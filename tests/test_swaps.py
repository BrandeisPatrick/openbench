import numpy as np
import pytest
from experiments.evidence.routing import aggregate as ag
from experiments.evidence.routing import routing_stats as stats
from experiments.evidence.routing import swaps as s


def test_offsets_cover_every_other_situation_once_and_preserve_topic():
    for i in range(48):
        others = {s.destination(i, k) for k in range(1, 12)}
        assert len(others) == 11 and i not in others
        assert {j // 12 for j in others} == {i // 12}
        assert s.destination(s.destination(i, 6), 6) == i
        assert s.destination(i, 6) != i
    for i, k in [(-1, 1), (48, 1), (0, -1), (0, 12)]:
        with pytest.raises(ValueError):
            s.destination(i, k)


def test_dyads_align_within_topic():
    a = np.arange(48)
    assert np.array_equal(
        s.pairs(a), np.concatenate([np.arange(b, b + 6) + 3 for b in range(0, 48, 12)])
    )


def test_task_style_alone_cancels_in_subtraction():
    delta = np.full((48, 12, 3, 3), 0.7)
    z = s.describe(delta)
    assert z["matched"] == pytest.approx(0.7)
    assert z["swapped"] == pytest.approx(0.7)
    assert z["added"] == z["added_low"] == z["added_high"] == 0
    assert z["added_all"] == pytest.approx(0)


def test_exact_matching_appears_once():
    x = np.zeros((48, 12, 3, 3))
    x[:, 0, 0, 1] = 1
    z = s.describe(x)
    assert z["matched"] == z["added"] == z["added_all"] == pytest.approx(1 / 9)
    assert z["smallest"] == z["largest"] == 0
    assert z["math"] == z["literal"] == pytest.approx(1 / 3)
    assert z["code"] == z["if"] == z["prefix"] == z["shape"] == 0


def test_draw_means_reproduce_all_cross_products():
    rng = np.random.default_rng(9285)
    words = ["Head", "Aa", "title", "31!", "T", "B", "First term", "*", "p"]
    values = rng.choice(words, size=(4, 48, 3, 2, 4))
    candidate = s.means(values[0])
    specialists = s.specialists([s.means(v) for v in values[1:]])
    shifts = s.shifted(candidate, specialists)
    for i in (0, 5, 11, 12, 31, 46):
        for offset in (0, 1, 6, 11):
            j = (i // 12) * 12 + ((i + offset) % 12)
            z = ag.against(values[0, i : i + 1], [v[j : j + 1] for v in values[1:]])
            exact = stats.contrasts(ag.collapse("A", z)[0])[0, 0]
            assert np.allclose(shifts[i, offset], exact, atol=1e-12, rtol=0)
