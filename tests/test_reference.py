import numpy as np
import pytest
from experiments.evidence.routing import reference as r


def test_shift_is_paired_and_uses_both_wordings():
    values = {m: np.zeros((48, 2)) for m in r.ag.WITH_TEACHERS}
    alt = {m: x.copy() for m, x in values.items() if not m.startswith("sm_")}
    values["q4_mopd"][:] = [0.25, 0.75]
    alt["q4_mopd"][:] = [-0.1, 0.5]
    rows = r.results(values, values, alt)
    assert len(rows) == 27
    assert all(row["change_mean"] == 0 for row in rows if row["reference"] == "external")
    assert all(
        not row["left"].startswith("sm_") for row in rows if row["reference"] == "other_size"
    )
    row = next(x for x in rows if x["left"] == "q4_mopd" and x["reference"] == "other_size")
    assert row["same_positive"] and not row["substitute_positive"]
    assert row["change_mean"] == row["change_low"] == row["change_high"] == 30


def test_nonconstant_terms_cancel_before_resampling():
    original = np.random.default_rng(311).normal(size=(48, 2))
    values = {m: original.copy() for m in r.ag.WITH_TEACHERS}
    alt = {m: x * 0.5 for m, x in values.items() if not m.startswith("sm_")}
    values["q8_mopd"] += 0.05
    result = r.results(values, values, alt)
    for row in result:
        if row["left"] == "q8_mopd" and row["reference"] == "other_size":
            assert row["same_first"] == row["same_last"] == 5
            assert row["change_mean"] == row["band_low"] == row["band_high"] == 5


def test_missing_wording_fails():
    with pytest.raises(ValueError):
        r.describe("same", np.ones((48, 1)))
    with pytest.raises(ValueError):
        r.describe("change", np.full((48, 2), np.nan))
