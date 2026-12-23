"""Tests for the documented cross-size and cross-domain tasks."""

from itertools import product

import numpy as np
import pytest
from experiments.objectives import breadth, changes, design, diagnosis, measurement, scale, transfer
from experiments.objectives.__main__ import run


def test_cross_fit_excludes_every_value_of_the_held_out_size():
    x = np.arange(27.0).reshape(3, 3, 3)
    for i in range(3):
        old = design.held_out(x)[i]
        rem = x.copy()
        rem[i] += 1000
        np.testing.assert_array_equal(design.held_out(rem)[i], old)
        np.testing.assert_array_equal(old, np.delete(x, i, axis=0).mean(axis=0))
    with pytest.raises(ValueError):
        design.held_out(x[:2])


def test_component_identity_uses_paired_question_alignment():
    rng = np.random.default_rng(30)
    x, y = rng.normal(size=(2, 7, 3, 3))
    w = measurement.weights(7, 5, rng)
    parts = measurement.components(x, y, w)
    np.testing.assert_allclose(parts[0] + parts[1], parts[2])
    centered = measurement.pair_scores(parts[0])
    for size in range(3):
        for j, (a, b) in enumerate(design.PAIRS):
            c = x[:, size, a] - x[:, size, b]
            t = y[:, size, a] - y[:, size, b]
            for r, weights in enumerate(w):
                cov = np.average((c - weights @ c) * (t - weights @ t), weights=weights)
                assert centered[r, size, j] == pytest.approx(cov)
    order = np.arange(7)[None, :]
    np.testing.assert_allclose(measurement.shuffle(x, y, order)[0], centered[0])
    with pytest.raises(ValueError):
        measurement.components(x, y[:2], w)


def test_domain_mask_and_relabeling():
    z = np.repeat(np.arange(3)[:, None, None, None], 9, axis=1).reshape(3, 1, 3, 3)
    out = measurement.subset(z, "outside")
    assert out[0, 0].tolist() == [2, 1, 0]
    # Every student is identified by its own class under the identity.
    g = np.broadcast_to(np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1]]), (3, 3, 3))
    q = measurement.permuted_counts(g)
    assert q.shape == (216,) and q[0] == 9 and q.mean() == 4.5
    assert design.nearest(np.array([[2]]), np.array([[1], [3]])).item() == -1
    assert design.label(-1) == "unresolved"


def test_positive_only_threshold_and_alternative_convention():
    data = np.array([[[1, 2], [-2, -1], [1, 0], [1, 3]], [[0, -1], [-1, -2], [0, 0], [-1, -1]]])
    threshold, floor = changes.cutoffs(data)
    np.testing.assert_array_equal(threshold, [1, np.inf])
    np.testing.assert_array_equal(floor, [0, 0])
    assert breadth.best(np.array([[-2, -1], [0, -1], [4, 4], [5, 4]]))[0].tolist() == [
        -1,
        -1,
        -1,
        0,
    ]


def test_hypotheses_and_diagonal_labels():
    profiles = np.array([[[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]])
    cases = np.array([[[1, 0, -1], [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [0, 0, 0]]])
    fit = diagnosis.fit([cases], [profiles], 0, "all")
    assert fit["include_both"].tolist() == [[5, 6, 7, 8, 4]]
    assert fit["allow_same"][0, -1] == 4


def test_scales_ties_and_rounding():
    data = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0.5, 0]])
    assert scale.encode(data).tolist() == [0, -1, 3, -1]
    assert scale.midpoint(data[1]) == (0, 1)
    assert not scale.midpoint(data[-1])
    assert np.all(scale.classify(data, np.array([1, 0, 1]))["midpoint"] == -1)
    u, v = np.array([-4, 2]), np.array([3, 7])
    q = [
        (u + np.array(z[:2]) * 0.1) @ (v + np.array(z[2:]) * 0.01)
        for z in product((-1, 1), repeat=4)
    ]
    assert transfer.interval_product(u, v, 0.1, 0.01) == pytest.approx((min(q), max(q)))


def test_seven_domains_and_extra_sets():
    rows = list(scale.configurations())
    for group, n, h in (("mixture", 4, 4), ("extra", 10, 5)):
        selected = [x for x in rows if x["omitted"] == "none" and x["group"] == group]
        assert len(selected) == n and sum(x["truth"] == x["midpoint"] for x in selected) == h

    def decisions(omit):
        return [v["midpoint"] for v in rows if v["omitted"] == omit and v["group"] != "extra"]

    assert decisions("none") == decisions("duplicate")
    changeset = list(scale.edges())
    assert len(changeset) == 9 and all(t["raw"] == t["truth"] for t in changeset)
    assert sum(t["shares_calibration"] for t in changeset) == 6
    no = [t for t in changes.challenges() if t["case"] == "same_domain"]
    assert len(no) == 24 and sum(t["predicted"] != "unresolved" for t in no) == 20


def test_full_calibration_on_small_resample():
    rows = run(boot=9)
    assert len(rows) == 30
    assert not any(t["all_true_no_false"] for t in rows["edge_cuts"])
    assert all(t["raw_stable"] for t in rows["precision"] if t["omitted"] == "none")
    score = [
        v
        for v in rows["isolated_summary"]
        if v["fit"] == "expert" and v["test"] == "student" and v["rule"] == "gains"
    ]
    assert [t["hits"] for t in score] == [8, 9]
    assert rows["paired_summary"][0]["hits"] == 3
    assert (
        len(rows["serving"]) == 80 and sum(q["group"] == "selected" for q in rows["serving"]) == 39
    )
    for group, n, right in (("within", 20, 18), ("external", 40, 22)):
        ids = [v for v in rows["distinct"] if v["case"] == group]
        assert sum(v["n"] for v in ids) == n and sum(v["outside"] for v in ids) == right
