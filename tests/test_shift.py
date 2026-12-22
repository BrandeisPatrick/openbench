"""Algebraic, design and null checks for the release comparison."""

from collections import Counter
from itertools import product

import numpy as np
import pytest
from experiments.evidence.routing import features as f
from experiments.shift import calibrate as cal
from experiments.shift import design as d
from experiments.shift import measure as m


def test_exact_design_and_queue():
    pilot, rest = d.schedule("pilot"), d.schedule("rest")
    assert (len(pilot), len(rest)) == (384, 7104)
    assert len(set(pilot + rest)) == len({d.key(*r) for r in pilot + rest}) == 7488
    assert sorted(pilot + rest) == sorted(d.schedule("all"))
    assert d.ceiling(pilot + rest) == pytest.approx(53.70624)
    assert d.ceiling(pilot + rest, 250) == pytest.approx(50.98464)
    assert d.half_micros("55", 100, 1000) == 20400
    assert d.ceiling(pilot + rest) < d.BUDGET
    for version in d.MODELS:
        assert len(d.selected(version, "pilot")) == 4
        indices = d.selected(version)
        assert len(indices) == (24 if version in d.OFF else 96)
        assert Counter(i // 24 for i in indices) == {k: len(indices) // 4 for k in range(4)}
        assert set(Counter(d.layout()[i][:2] for i in indices).values()) == {len(indices) // 4}
    for t in range(4):
        assert set(Counter(k[:2] for k in d.layout()[t * 24 : t * 24 + 24]).values()) == {6}
    assert set(d.selected("5d")) == set(d.selected("48d"))
    assert len({d.prompt(i, t, s) for i, t, s in product(range(96), range(3), range(2))}) == 576
    assert d.plan()["sha256"] == {
        "pilot": "76965773161acef469d12b8164adc7786868c1fb361857634b97dcda92b7d4d6",
        "rest": "d998110dfc10342299c78ac756cd499a9624a26fd41c08c797aa0d8bfed5fa26",
    }


def test_matched_mode():
    i = d.selected("5d")[0]
    for model in d.MODELS:
        req = d.params(model, i, 2, 0)
        assert req["messages"] == [{"role": "user", "content": d.prompt(i, 2, 0)}]
        mode = "disabled" if model in ("45", "48d", "5d") else "adaptive"
        assert req["thinking"] == {"type": mode}
        assert req["output_config"] == {"effort": "low"}
        assert req["max_tokens"] == 512
        assert "temperature" not in req
    with pytest.raises(ValueError):
        d.params("48d", next(k for k in range(96) if k not in d.selected("48d")), 0, 0)


def test_switch_with_no_change_in_repeatability():
    a = np.full((3, 2, 4), "Same.")
    b = a.copy()
    b[2] = "New!"
    q = dict(zip(cal.SCORES, cal.one(a, b), strict=True))
    assert q["switch_excess"] > 0
    assert q["alternating_excess"] == pytest.approx(0)
    assert q["switch_b"] == pytest.approx(0)
    assert q["switch_left"] == q["switch_right"] == 0
    assert q["from_c"] == pytest.approx(0)
    assert q["to_c"] == pytest.approx(0)
    assert q["switch_persistence"] == q["switch_excess"]
    assert q["switch_e_spec1"] == pytest.approx(q["switch_excess"])
    assert q["switch_e_spec2"] == pytest.approx(q["switch_excess"])
    assert sum(q["switch_e_part_" + t] for t in d.TASKS) == pytest.approx(q["switch_excess"])
    # An equal transformation of every task drops out.
    b[:] = "New!"
    assert cal.one(a, b)[cal.SCORES.index("switch_excess")] == pytest.approx(0)
    b[2, 1] = "B"
    assert cal.one(a, b)[cal.SCORES.index("switch_excess")] == pytest.approx(0)


def test_match_sparse_kernel_by_explicit_task_pairs():
    x = np.array(
        [f"Text {i} " + chr(65 + i % 8) * ((i * 17) % 5) for i in range(48)], dtype=object
    ).reshape(4, 3, 2, 2)
    x[0, 0, 1, 0] = ""
    z = m.Situation(x)

    def kernel(i, j):
        return sum(f.dot(a, b) for a, b in zip(f.features(x[i]), f.features(x[j]), strict=True)) / 3

    def direct(a, b):
        total = 0
        for t, u, v, w, i, j in product(range(3), range(3), (a, b), (a, b), range(2), range(2)):
            k = kernel((v, t, 0, i), (w, u, 1, j))
            total += k * ((t == u) - 1 / 3) * ((v == w) * 2 - 1) / 4
        return total * 50 / 3

    for a in range(4):
        for b in range(a + 1, 4):
            assert z.edge(a, b)[0] == pytest.approx(direct(a, b), abs=1e-12)
            assert z.edge(a, b)[0] == z.edge(b, a)[0]
    assert z.alignment(0, 1, 0, 1) == pytest.approx(z.edge(0, 1)[0])
    assert z.alignment(0, 1, 1, 0) == pytest.approx(-z.edge(0, 1)[0])
    assert z.alignment(0, 1, 2, 3) == pytest.approx(z.alignment(2, 3, 0, 1))
    assert z.level(0)[0] == pytest.approx(
        50 * sum(kernel((0, 0, k, 0), (0, 0, k, 1)) for k in range(2))
    )
    with pytest.raises(ValueError):
        m.Situation(x[0])
    with pytest.raises(ValueError):
        m.Situation(np.zeros_like(x))


def test_stratified_bootstrap():
    w = m.weights(24)
    assert w.shape == (20_000, 24)
    assert np.allclose(w.reshape(-1, 4, 6).sum(axis=2), 0.25)
    assert np.allclose(m.bootstrap(np.ones((24, 1)), w), 1)
    score = np.arange(24)[:, None]
    assert np.allclose(m.omitted(score).ravel(), [14.5, 12.5, 10.5, 8.5])
    y = m.bootstrap(score, w, 4)
    p = m.bootstrap(score, w)
    assert y[0, 1] <= p[0, 1] < p[0, 2] <= y[0, 2]
    with pytest.raises(ValueError):
        m.weights(21)


def test_data_is_teacher_free():
    before, after = cal.sources()
    assert len(before) == 20 and len(after) == 21
    assert not any(k.endswith(("_if", "_math", "_code")) for k in before + after)
    assert len(set(cal.pairs())) == 51
