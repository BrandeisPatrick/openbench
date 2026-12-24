"""Numerical checks independent of model availability and raw text."""

import csv
import io
import shutil

import numpy as np
import pytest
from experiments.alignment import data, extract
from experiments.alignment.__main__ import compute, variants
from experiments.evidence.routing import features
from experiments.shift import measure


def test_marker_operation_and_window():
    assert extract.masked(" \n\uff03\uff03 Title") == features.features("Title")
    assert extract.masked("#\t Task 17") == features.features("Task 17")
    for text in ["", "#Title", "####### Title", "##", "x\n# Title", "Plain"]:
        assert extract.masked(text) == features.features(text)
    full = "## " + "x" * 125
    assert extract.masked(full + "z") == features.features("x" * 125)
    assert extract.masked("## " + "x" * 124 + " z")[2] == features.trigrams("w ")


def test_cross_product_matches_polarization():
    rng = np.random.default_rng(421)
    toy = rng.choice(
        ["a", "text?", "2.0", "## Note", "## Task: 2", "word", "", "Word"], size=(36, 3, 2, 2)
    )
    q = measure.Situation(toy)
    scores, ctrl, counts = extract.reduced(toy)
    for k, (a, b) in enumerate(data.PAIRS):
        for j in range(5):
            for t in range(3):
                expected = np.mean(
                    [q.alignment(a + h, b + h, 30 + j, 31 + j) for h in (t * 5, 15 + t * 5)]
                )
                assert scores[k, j, t] == pytest.approx(expected, abs=1e-11)
    np.testing.assert_allclose(scores[..., :3].mean(-1), scores[..., 3:6].sum(-1), atol=1e-11)
    np.testing.assert_allclose(scores[..., :3].mean(-1), scores[..., 6:9].mean(-1), atol=1e-11)
    assert np.isfinite(ctrl).all() and len(ctrl) == len(data.CHECKS)
    assert len(counts) == 21
    # Swapping the two end releases must reverse the last directed contrast.
    toy[[34, 35]] = toy[[35, 34]]
    reverse = extract.reduced(toy)[0]
    np.testing.assert_allclose(reverse[:, 4, :14], -scores[:, 4, :14], atol=1e-11)


def test_public_recalculation_and_controls():
    v, partners, _, _ = data.load()
    assert partners.shape == (96, 3, 5, 6)
    mat = variants(v)
    np.testing.assert_allclose(mat["paired"], mat["masked"] - mat["original"])
    output = compute()

    def read(name):
        return list(csv.DictReader(io.StringIO(output[name + ".csv"].decode())))

    assert len(read("pairing")) == 15
    original = [r for r in read("intervals") if r["view"] == "original"]
    assert len(original) == 15
    assert sum(float(r["high"]) < 0 for r in original) == 5
    assert [(r["contrast"], r["edge"]) for r in original if float(r["low"]) > 0] == [
        ("distill", "5_55")
    ]
    assert all(float(r["low"]) <= 0 for r in read("intervals") if r["view"] == "masked")
    false = [r for r in read("controls") if r["comparison"].startswith("unchanged_")]
    assert len(false) == 5 and all(float(r["low"]) < 0 < float(r["high"]) for r in false)
    assert output == {file: (data.OUT / file).read_bytes() for file in output}


def test_reject_changed_input(tmp_path):
    for k in (*data.RECORDS, "inputs.json"):
        shutil.copyfile(data.OUT / k, tmp_path / k)
    (tmp_path / "headings.csv").write_text("invalid")
    with pytest.raises(ValueError, match="Changed numerical input"):
        data.load(tmp_path)


def test_direct_contrast_keeps_problem_pairing():
    from experiments.alignment.__main__ import gaps

    values, _, _, _ = data.load()
    w = measure.weights(96)
    rows = list(gaps(values, w))
    assert len(rows) == 45
    original = variants(values)["original"]
    for view, edge, left, right, a, b, delta, lo, hi in rows:
        assert float(a) - float(b) == pytest.approx(float(delta), abs=2e-8)
        if view == "original":
            i = data.EDGES.index(edge)
            paired = (
                original[:, data.TYPES.index(left), i] - original[:, data.TYPES.index(right), i]
            )
            expected = measure.bootstrap(paired[:, None], w, 15)[0]
            np.testing.assert_allclose(np.array([delta, lo, hi], float), expected, atol=1e-8)
        if edge == "5_55" and (left, right) == ("distill", "merge"):
            assert float(lo) < 0 < float(hi)


def test_size_exclusion_and_symmetry():
    rng = np.random.default_rng(4312)
    toy = rng.choice(["a", "hello", "42", "# Title", "Y", "", "9"], size=(30, 3, 2, 2))
    result = extract.heldout(toy)
    w = measure.Situation(toy)
    for target, change, reference in np.ndindex(3, 4, 3):

        def draws(size, intervention):
            if intervention == 3:
                return [(5 * size, 5 * size + 15)]
            a, b = data.PAIRS[intervention]
            return [(a + h, b + h) for h in (5 * size, 5 * size + 15)]

        direct = np.mean(
            [
                w.alignment(a, b, c, d)
                for a, b in draws(target, change)
                for other in range(3)
                if other != target
                for c, d in draws(other, reference)
            ]
        )
        assert result[target, change, reference, 0] == pytest.approx(direct, abs=1e-11)
    toy[:5] = toy[15:20] = ""
    new = extract.heldout(toy)
    # Replacing all of 2B cannot affect the reference for its own rows.
    np.testing.assert_allclose(new[0, ..., 2], result[0, ..., 2], atol=1e-11)
    np.testing.assert_allclose(new[0, ..., 0], 0, atol=1e-11)


def test_screen_positive_and_unique_or_abstain():
    from experiments.alignment.identify import decide, first

    w = measure.weights(4)
    for triplet, expected in [
        ((1.0, 2.0, 3.0), "merge"),
        ((3.0, 1.0, 2.0), "distill"),
        ((-2.0, 1.0, -3.0), "weight"),
        ((-1.0, -2.0, -3.0), "abstain"),
        ((2.0, 2.0, 1.0), "abstain"),
        ((0.0, -1.0, -3.0), "abstain"),
    ]:
        assert decide(np.tile(triplet, (4, 1)), w)[0] == expected
    assert first(np.array([2, 2, 1])) == "tie"


def test_identification_and_placement_results():
    files = compute()
    rows = list(csv.DictReader(io.StringIO(files["identification.csv"].decode())))
    changes = [r for r in rows if r["change"] in data.TYPES]
    assert len(changes) == 9 and len(rows) == 17
    assert [
        sum(r[k] == r["change"] for r in changes) for k in ("first", "masked_first", "cosine_first")
    ] == [5, 4, 5]
    assert [(r["target"], r["change"], r["screen"]) for r in rows if r["screen"] != "abstain"] == [
        ("q2", "distill", "merge")
    ]
    comparisons = list(csv.DictReader(io.StringIO(files["placement.csv"].decode())))
    assert len(comparisons) == 15
    assert sum(float(r["low"]) > 0 for r in comparisons) == 2
    assert sum(float(r["scaled_low"]) > 0 for r in comparisons) == 1
    opus = {r["target"]: r for r in rows if r["family"] == "Opus"}
    assert set(opus) == set(data.EDGES)
    for r in comparisons:
        assert r["mean"] == opus[r["edge"]][r["contrast"] + "_mean"]


def test_joint_sensitivity_preserves_estimates_and_widens_intervals():
    files = compute()

    def rows(name):
        return list(csv.DictReader(io.StringIO(files[name + ".csv"].decode())))

    targets = {(r["target"], r["change"]): r for r in rows("identification")}
    joint = rows("joint")
    assert len(joint) == 54
    assert {r["screen"] for r in joint} == {"abstain"}
    for r in joint:
        primary = targets[r["target"], r["change"]]
        name = r["comparison"]
        assert primary[name + "_mean"] == r["mean"]
        assert float(primary[name + "_low"]) >= float(r["low"])
        assert float(primary[name + "_high"]) <= float(r["high"])


def test_normalized_decisions_and_paired_gaps():
    from experiments.alignment import identify

    v, _, controls, _ = data.load()
    held = data.heldout(data.OUT, controls)
    w = measure.weights(96)
    # Check literal resampling of 96 rows, including the two norms in each draw.
    target = held[:, 0, 0]
    prediction, report = identify.normalized(target, w[:1000])
    boot = []
    for weights in w[:1000]:
        means = np.repeat(target, np.rint(weights * len(target)).astype(int), axis=0).mean(0)
        sims = means[:, 0] / np.sqrt(means[:, 1] * means[:, 2])
        boot.append(sims[0] - sims[2])
    np.testing.assert_allclose(
        report[4, 1:], np.quantile(boot, [0.025 / 6, 1 - 0.025 / 6]), atol=1e-10
    )
    assert prediction == "abstain"
    alternatives = list(identify.alternative_rules(held, v, w))
    assert len(alternatives) == 2 * 17 * 6
    assert {r[:5] for r in alternatives if r[4] != "abstain"} == {
        ("masked", "Qwen", "q2", "distill", "merge")
    }
