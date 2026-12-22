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


def test_limit_menu_preserves_change_directions():
    from experiments.identify import limits

    names, _ = records.read_grades(d.RESULTS / records.RAW)
    groups = list(itertools.chain.from_iterable(limits.test_pairs(names, s) for s in d.SIZES))
    assert len([g for g in groups if g[0] == "core"]) == 54
    decoys = [g for g in groups if g[1] == "other_limit"]
    assert len(decoys) == 62 and all(left[0] == right[0] for _, _, left, right, _ in decoys)
    assert len({left[0] for _, _, left, _, _ in decoys}) == 62
    assert set(limits.direction(i, j) for i in range(4) for j in range(4)) == set(limits.DIRECTIONS)
    assert limits.describe(-1) == ("unresolved", "unresolved")


def test_template_excludes_test_size_and_ignores_test_labels():
    from experiments.identify import limits

    names, _ = records.read_grades(d.RESULTS / records.RAW)

    def measure(pt):
        assert "4b" not in names[pt[0]]
        return np.array([[pt[0], pt[1]] * 6], dtype=float)

    t, labels = limits.prototypes(names, measure, "4B")
    assert t.shape == (1, 12, 12)
    assert len(labels) == 12
    w = limits.scale(t, "combined")
    power = (t * w[:, None, :]).reshape(1, 12, 2, 6) ** 2
    np.testing.assert_allclose(power.sum(axis=3).mean(axis=1), 1)
    np.testing.assert_allclose(t[:, 0], -t[:, 3])


def test_template_ties_are_resolved_only_at_the_change_level():
    from experiments.identify import limits

    obs = np.ones((1, 12))
    base = np.ones((1, 2, 12))
    assigned = limits.full_predict(obs, base, [(1, 0), (1, 0)])
    assert assigned.tolist() == [limits.DIRECTIONS.index((1, 0))]
    assert limits.full_predict(obs, base, [(0, 1), (1, 0)]).tolist() == [-1]


def test_recipient_comparisons_share_seeds_and_hold_out_both_sizes():
    from experiments.identify import lineage

    names, _ = records.read_grades(d.RESULTS / records.RAW)
    ordered = list(lineage.contrasts(names, "2B", "9B"))
    assert sum(x[0] == "within" for x in ordered) == 36
    assert sum(x[1] == "unchanged" for x in ordered) == 12
    across = [x for x in ordered if x[0] == "across"]
    assert len(across) == 24
    for _, _, left, right, key in across:
        assert left[1] == right[1]
        assert names[left[0]].startswith("q35_2b_") and names[right[0]].startswith("q35_9b_")
        assert (key[0] == 0) == (names[left[0]][7:] == names[right[0]][7:])
    with pytest.raises(ValueError):
        list(lineage.contrasts(names, "2B", "2B"))


def test_access_nearest_switch_respects_direction():
    from experiments.identify import access

    centers = [np.zeros((3, 6)), np.ones((3, 6))]
    pos = centers[1] - centers[0]
    keys = access.recode(["a", "b"])
    assert keys == ["a_to_b", "b_to_a", "same"]
    for i, label in zip(
        access.forecast(centers, [pos, -pos, pos * 0, pos * 0.5], True), [0, 1, 2, -1], strict=True
    ):
        assert list(i) == [label] * 3


def test_access_pairs_cannot_learn_from_either_target_size():
    from experiments.identify import access, limits

    names, x = records.read_grades(d.RESULTS / records.RAW)
    tok = records.read_tokens(d.RESULTS / records.TOKENS, names)
    raw = predict.suite_means(x, boot=2)
    lengths = limits.token_means(tok, boot=2)
    seen = set()
    for row, _, _ in access.grade_results(names, limits.observations(names, raw, lengths)):
        assert len({row["source"], row["left"], row["right"]}) == 3
        if row["task"] == "weight" and row["access"] == "raw":
            seen.add((row["first"], row["second"], row["seed"], row["source"]))
    assert len(seen) == 36


def test_companions_exclude_target_models_and_all_their_seeds():
    from experiments.identify import companions

    names, _ = records.read_grades(d.RESULTS / records.RAW)
    references = companions.eligible(names)
    assert len(references) == 18
    assert "base" in references
    assert not set(references).intersection(
        {"ctl_observe_s42", *companions.UNIT, *companions.ADAPT}
    )


def test_weight_contrast_equals_common_menu():
    from experiments.identify import access, companions

    r = np.random.default_rng(319)
    a, b = r.normal(size=(2, 41, 12))
    t = b - a
    changes = [t, a, b, t * 0, -t]
    nominal = list(access.forecast([a, b], changes, False))
    for ix, z in zip(nominal, changes, strict=True):
        np.testing.assert_array_equal(companions.decide(t, z, "full"), np.array([1, -1, 0])[ix])
    # Test data must use the opposite three suites.
    m = np.arange(12).reshape(1, -1)
    assert companions.reduce(m, "cross_forward", True).ravel().tolist() == [0, 2, 4, 6, 8, 10]
    assert companions.reduce(m, "cross_forward", False).ravel().tolist() == [1, 3, 5, 7, 9, 11]


def test_transfer_scalar_direction_and_null():
    from experiments.identify import transfer

    t = np.array([2.0, -1.0, 1.0, 1.0, 0.0])
    assert transfer.ordered(np.array([1.8, -1.0, 0.1, -1.04, 0.0]), t).tolist() == [1, 1, 0, -1, -2]


def test_math_bootstrap_uses_items_not_models():
    import csv

    from experiments.identify import transfer

    path = d.RESULTS / transfer.MATH
    scores = transfer.read(path, 4)
    assert scores.shape == (5, 12, 2)
    with path.open() as fp:
        cells = list(csv.DictReader(fp))
    for column, m in enumerate(transfer.MATH_KEYS):
        for j, c in enumerate(d.CAPS):
            actual = sum(int(r[m]) for r in cells if int(r["cap"]) == c) * 100 / (16 * 500)
            assert scores[0, column, j] == pytest.approx(actual)


def test_equal_call_design():
    from experiments.identify import allocation

    n = allocation.subset(np.random.default_rng(133), 13)
    assert n.shape == (13, 6, 25)
    assert set(n.ravel()) == {5, 6}
    assert np.all(n.sum(axis=(1, 2)) == 860)
    assert 5 * sum(k for _, k in d.SUITES.values()) == 860
    assert 5 * sum(d.SUITES[s][1] for s in ["aime25", "aime26"]) == 640


def test_allocation_separate_endpoint_columns():
    from experiments.identify import allocation

    names, x = records.read_grades(d.RESULTS / records.RAW)
    tok = records.read_tokens(d.RESULTS / records.TOKENS, names)
    for k in x:
        x[k][:, :, 0, :] = 0
        tok[k][:] = d.SUITES[k][1]
        x[k][:, :, 1, :] = d.SUITES[k][1]
    _, many, few = allocation.measurements(names, x, tok, 3)
    assert many.shape == (3, 24, 6, 2) and few.shape == (3, 24, 6, 3)
    assert (few[:, :, :, 0] == 0).all() and (many[:, :, :, 0] == 0).all()
    assert np.allclose(few[:, :, :, 1], 100) and np.allclose(many[:, :, :, 1], 100)
    assert np.allclose(few[:, :, :, 2], 0)


def test_stopping_is_not_the_same_as_correctness():
    from experiments.identify import science

    values = dict(science.science_inputs(boot=3))
    assert len(values) == 14
    for data in values.values():
        assert data.shape == (4, 40, 4)
        assert np.all(data[:, :, 0] <= data[:, :, 1])
        assert np.all(data[:, :, 3] + data[:, :, 0] <= 1 + 1e-10)
        assert np.all(data[:, :, 2] > 0)


def test_bootstrap_always_uses_paired_items_for_both_channels():
    from experiments.identify import limits

    names, x = records.read_grades(d.RESULTS / records.RAW)
    tok = {s: v[:, :, 0, :] + 1 for s, v in x.items()}
    y = predict.suite_means(x, 17)
    z = limits.token_means(tok, 17)
    assert len(names) == 80
    for k, (_, draws) in enumerate(d.SUITES.values()):
        np.testing.assert_allclose(z[:, :, :, k], y[:, :, :, 0, k] / 100 + 1 / draws)


def test_known_offset_constraints_and_ties():
    from experiments.identify import calibration as c

    lo, hi = c.valid_window([1.0, 1.75, 2.1, 2.9], [-1, 0, 0, 1])
    assert lo == pytest.approx(1.6)
    assert hi == pytest.approx(2.25)
    shifts = np.array([-0.5001, -0.5, -0.49, 0, 0.5, 0.5001])
    np.testing.assert_array_equal(c.classify(shifts), [-1, -2, 0, 0, -2, 1])


def test_two_forms_of_seed_check_match():
    from experiments.identify import access, calibration, limits

    names, x = records.read_grades(d.RESULTS / records.RAW)
    raw = predict.suite_means(x, boot=4)
    lengths = limits.token_means(records.read_tokens(d.RESULTS / records.TOKENS, names), boot=4)
    _, table, _ = calibration.run(names, raw, lengths)
    cross = list(access.grade_results(names, limits.observations(names, raw, lengths)))
    for case, key in [
        ("companion", "companion"),
        ("switch_up", "seed+1_01"),
        ("switch_down", "seed+1_10"),
    ]:
        (r,) = [v for v in table if v["case"] == key and v["cap"] == 16384]
        observations = [
            hit for row, hit, _ in cross if row["task"] == "weight" and row["access"] == case
        ]
        assert r["estimate"] == sum(v[0] for v in observations)


def test_offset_obeys_both_switch_boundaries():
    from experiments.identify import calibration as c

    y = np.array([-1, 0, 0, 1])
    for raw in [
        np.array([-0.63, 0.01, -0.10, 0.58]),
        np.array([2.8, 3.0, 3.12, 3.70]),
        np.array([-0.5, 0.1, -0.1, 0.5]),
    ]:
        lo, hi = c.valid_window(raw, y)
        for x in (lo, hi, (lo + hi) / 2, lo + 0.001, hi - 0.001):
            assert bool(np.all(c.classify(raw - x) == y)) == (lo < x < hi)


def test_reported_offsets_match_every_individual_decision():
    from experiments.identify import calibration as c
    from experiments.identify import companions, limits

    names, x = records.read_grades(d.RESULTS / records.RAW)
    grades = predict.suite_means(x, boot=2)
    lens = limits.token_means(records.read_tokens(d.RESULTS / records.TOKENS, names), boot=2)
    for cap in range(2):
        get = c.inputs(names, grades, lens, cap, "all", "combined")
        for a, b in itertools.combinations(d.SIZES, 2):
            window, _ = c.offsets(get, cap, a, b)
            (s,) = set(d.SIZES) - {a, b}
            t = np.mean([get(s, m) for m in c.ADAPT], axis=0)
            t = (t - np.mean([get(s, m) for m in c.UNIT], axis=0)).reshape(-1, 12)
            lo, hi = window["lower"], window["upper"]
            for z in (lo - 1e-5, lo + 1e-5, hi - 1e-5, hi + 1e-5):
                checks = []
                for i, j, k in itertools.product(range(2), range(2), range(3)):
                    left, right = (c.UNIT, c.ADAPT)[i][k], (c.UNIT, c.ADAPT)[j][k]
                    v = (get(b, right) - get(a, left)).reshape(-1, 12)
                    checks.append(companions.decide(t, v - t * z, "full")[0] == j - i)
                assert all(checks) == (lo < z < hi)
