"""Method recovery is indexed by whole model groups, never by independent draws."""

import itertools

import numpy as np
import pytest
from experiments.identify import design as d
from experiments.identify import practical, predict, records, specificity, tuning
from experiments.identify.__main__ import encode


def test_ties_and_bad_centers():
    i, margin = predict.classify(np.array([[0, 1], [1, 1]]), np.array([[0, 1], [2, 1]]))
    assert list(i) == [0, -1] and list(margin) == [4, 0]
    assert predict.name(["x", "y"], i[1]) == "unresolved"
    with pytest.raises(ValueError):
        predict.classify(np.array([1]), np.array([[np.nan], [1]]))


def test_joint_choice_is_not_two_independent_calls():
    centers = np.array([[0.0], [10.0]])
    a, b = np.array([0.5]), np.array([1.0])
    assert [int(predict.classify(v, centers)[0]) for v in [a, b]] == [0, 0]
    assert predict.paired(a, b, centers)[0] == "correct"
    assert predict.paired(b, a, centers)[0] == "reversed"
    assert predict.paired(a, a, centers)[0] == "unresolved"


def test_never_uses_another_size_from_the_test_project():
    roles, groups = d.PAIRS["merge"]
    x = {(g, k): float(i) for i, g in enumerate(groups) for k in roles}
    before, sources = predict.project_centers(x, groups, roles, "q4")
    assert set(sources) == {"li", "smol"}
    x["q4", "student"] = 999
    x["q8", "merge"] = -999
    after, _ = predict.project_centers(x, groups, roles, "q4")
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(after, [3.0, 3.0])


def test_reference_can_be_removed():
    v = np.array([[0.0, 0.2, 0.2, 0.6, 0.11]] * 3)
    assert np.allclose(predict.representation(v, True)[:3], [0.2, 0.4, -0.01])
    assert np.allclose(predict.representation(v, False)[:2], [0.2, 0.6])
    a, b = map(predict.split_questions, ["early", "late"])
    assert not set(a) & set(b) and len(set(a) | set(b)) == 48
    assert (np.bincount(a // 12) == 6).all()


def test_different_draws_within_prompt():
    a = [[{i: 1.0}] * 3 for i in range(4)]
    assert records.pairs(a, a, True) == 0
    assert records.pairs(a, a, False) == 0.25
    assert records.metrics([a, a]) == (0, 0.25)


def test_leave_whole_size_and_match_centroids():
    panel = d.PANEL["weight"]
    rows = {
        (s, t): np.array([[i, j, k]])
        for i, s in enumerate(d.SIZES)
        for j, group in enumerate(panel.values())
        for k, t in enumerate(group)
    }
    c = predict.outside(rows, "2B", panel)
    np.testing.assert_allclose(c, [[[1.5, 0, 1], [1.5, 1, 1]]])
    for group in panel.values():
        for t in group:
            del rows["2B", t]
    np.testing.assert_array_equal(c, predict.outside(rows, "2B", panel))


def test_template_omits_initial_model():
    t = np.array([[2.0, 1.0]])
    assert specificity.scaled_jump(t * 2, t) == 2
    assert specificity.scaled_jump(t * 0, t) == 0
    with pytest.raises(ValueError):
        specificity.scaled_jump(t, t * 0)


def test_resampling_preserves_coupling():
    x = {}
    for s, (n, k) in d.SUITES.items():
        x[s] = np.zeros((n, 2, 2, 3))
        x[s][::2, 0, 0, :] = k
        x[s][:, 1, 0, :] = k
    v = predict.suite_means(x, boot=6)
    np.testing.assert_array_equal(v[:, 0], v[:, 1])
    np.testing.assert_allclose(v[:, :, 1, 0], 100)
    np.testing.assert_allclose(v[:, :, :, 1], 0)
    np.testing.assert_array_equal(v, predict.suite_means(x, boot=6))


def test_tuning_source_and_target_are_separate():
    x = {(s, t): np.zeros((1, 6)) for s, t in itertools.product(d.SIZES, d.MENU)}
    x["2B", d.MENU[2]][0, 0] = 1
    a = list(tuning.select(x, [0, 2, 4], [1, 3, 5]))
    x["9B", d.MENU[0]][0, 1] = 99
    b = list(tuning.select(x, [0, 2, 4], [1, 3, 5]))

    def only(rows):
        return [r["choice"] for r in rows if r["policy"] == "small"]

    assert only(a) == only(b)
    assert only(a)[0] == d.MENU[2]
    assert practical.best_value(np.array([[1, 1, 0]]), np.array([[3, 5, 99]]))[0] == 4


def test_prediction_budgets_and_source_hashes():
    ref = records.verify(d.RESULTS)
    assert ref["openings"]["unique_replies"] == 36864
    assert ref["grades"]["draws"] == 3095680
    names, x = records.read_grades(d.RESULTS / records.RAW)
    assert len(names) == 80 and sum(map(len, x.values())) == 1243
    rows = records.read_openings(d.RESULTS / records.OPEN)
    assert all(v.shape == (48, 3, 5) for v in rows.values())


def test_immutable_results_writer():
    with pytest.raises(ValueError):
        encode([])
    with pytest.raises(ValueError):
        encode([{"a": np.inf}])
