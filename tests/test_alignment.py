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
