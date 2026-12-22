"""Projection tests use artificial changes and no external models or records."""

import numpy as np
import pytest
from experiments.weighting import data as d
from experiments.weighting import projection as p


def test_exclusions_and_comparisons():
    x = np.arange(3 * len(d.DIFFS) * 13, dtype=float).reshape(3, len(d.DIFFS), 13)
    assert len(p.CASES) == 56
    for case in p.CASES:
        ref, target = p.pair(x, case)
        source = range(3) if case.reference == "other" else [d.SIZES.index(case.size)]
        z = [
            x[g, j]
            for g in source
            for j in range(3)
            if (case.reference == "same" or g != d.SIZES.index(case.size)) and j + 42 != case.seed
        ]
        assert len(z) == (2 if case.reference == "same" else 4)
        np.testing.assert_allclose(ref, np.mean(z, axis=0))
        if case.contrast == "dn_fixed":
            np.testing.assert_allclose(
                target, x[d.SIZES.index(case.size), 0] - x[d.SIZES.index(case.size), 4]
            )
        if case.contrast == "dn_frozen":
            np.testing.assert_allclose(
                target, x[d.SIZES.index(case.size), 0] - x[d.SIZES.index(case.size), 5]
            )


def test_centering_and_bootstrap_match_direct_question_resampling():
    n = 13
    z = np.random.default_rng(8).normal(size=(2, 4, n))
    w = p.sample_weights(np.random.default_rng(88), n, 20)
    indices = np.random.default_rng(88).integers(n, size=(20, n))
    c, v = p.moments(z[0], z[1], w)
    for k, idx in enumerate([np.arange(n), *indices]):
        x, y = z[:, :, idx]
        np.testing.assert_allclose(
            c[k], ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1)
        )
        np.testing.assert_allclose(v[k], np.var(x, axis=1))
    c2, v2 = p.moments(z[0] + 3.2, z[1] - 4.1, w)
    np.testing.assert_allclose(c, c2, atol=1e-12)
    np.testing.assert_allclose(v, v2, atol=1e-12)


def test_projection_scales_and_zero_reference():
    x = np.array([[-1.0, 1.0]])
    y = 7 + 3 * x
    w = np.array([[0.5, 0.5]])
    c, v = p.moments(x, y, w)
    assert p.project(c, v).item() == 3
    assert p.project(-c, v).item() == -3
    assert p.project(c * 10, v * 100).item() == 3
    with pytest.raises(ValueError):
        p.project(c, v * 0)
    # Average suite means before taking the ratio.
    assert p.project(np.array([1.0, 4.0]), np.array([2.0, 6.0])) == 1.25


def test_ranks_and_gates():
    row = np.r_[-4, np.arange(1, 20001)]
    assert p.score(row, True) == dict(
        estimate=-4, low=500, high=19500, adjusted_low=83, adjusted_high=19917
    )
    rows = {
        (r, c, g): dict(estimate=1, adjusted_low=1)
        for r in p.REFERENCES
        for c in p.CHANGES
        for g in (*d.SIZES, "pooled")
    }
    assert p.decisions(rows)["other"]["distinguishes_both_fixed"]
    rows["same", "dn44_label", "pooled"]["estimate"] = 0
    rows["other", "dn_fixed", "9B"]["estimate"] = -2
    test = p.decisions(rows)
    assert not test["same"]["comparisons"]["dn_label"]
    assert test["same"]["comparisons"]["dn_fixed"]
    assert test["other"]["comparisons"]["dn_label"]
    assert not test["other"]["distinguishes_both_fixed"]


def test_held_out_seed_repeats_and_fixed_weights_tie(monkeypatch):
    # The first three columns have the same centered effect. Fixed equals DN.
    rng = np.random.default_rng(99)
    data = {}
    for s, (n, _) in d.SUITES.items():
        base = rng.normal(size=(1, 1, n))
        x = np.broadcast_to(base, (3, len(d.DIFFS), n)).copy()
        x[:, d.DIFFS.index("rerun")] = 0
        x[:, d.DIFFS.index("frozen")] = -base
        data[16384, s] = x
    monkeypatch.setattr(p, "REPLICATES", 9)
    out = p.slopes(data, 16384)
    for k, case in enumerate(p.CASES):
        if case.contrast in ("dn_fixed", "rerun_label"):
            assert np.allclose(out["all"][:, k], 0, atol=1e-12)
        elif case.contrast == "dn_label":
            assert np.all(out["all"][:, k] > 0)


def test_row_identity_and_summary_validation():
    model = {"model_identity_sha256": "m"}
    header = dict(suite="aime25", problems=30, samples_per_problem=64, mean_pass1=0.5, **model)
    records = [dict(id=i, input_sha256=f"{i:064x}", n=64, correct="10" * 32) for i in range(30)]
    assert len(d.cell(records, header, model)) == 30
    with pytest.raises(ValueError):
        d.cell(records[:-1], header, model)
    with pytest.raises(ValueError):
        d.cell(records[:1] * 30, header, model)
    with pytest.raises(ValueError):
        d.cell(records, dict(header, mean_pass1=0), model)
