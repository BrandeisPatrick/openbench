import numpy as np
import pytest
from experiments.evidence.routing import proxies as p


def test_no_within_project_anchors():
    assert len(p.cross_groups()) == 41
    assert p.ROSTER["q4"] == p.ROSTER["q8"] == {"sm": 1}
    for m in p.ag.CANDIDATES:
        options = p.ROSTER[m[:2]]
        assert m[:2] not in options
        assert sum(options.values()) == 1
        assert all(v > 0 for v in options.values())
        if m[:2] not in ("q4", "q8"):
            assert options["q4"] == options["q8"]


def test_weighting_is_by_project_not_teacher_count():
    rows = {(m, s): float(s == "sm") for m, s in p.cross_groups()}
    final = p.merge(rows)
    assert all(
        final[m] == (1.0 if m[:2] in ("q4", "q8") else 0.0 if m[:2] == "sm" else 0.5)
        for m in p.ag.CANDIDATES
    )
    with pytest.raises(ValueError):
        p.merge({**rows, ("q8_mopd", "q4"): 0})


def test_no_differences_no_calls():
    store = {m: np.zeros((48, 2, 3, 3)) for m in p.ag.CANDIDATES}
    rows = p.results(store)
    assert len(rows) == 154
    assert all(row["mean"] == 0 for row in rows)
    assert all(row["positive"] == ("" if row["metric"] != "rewrite" else False) for row in rows)


def test_pooled_advantage_cannot_hide_wording_change():
    store = {m: np.zeros((48, 2, 3, 3)) for m in p.ag.CANDIDATES}
    for m in ("q4_mopd", "q8_mopd"):
        store[m][:, :, 2] = [-0.25, -0.25, 0.5]
    store["q4_mopd"][:, 0, 2] = [0.1, 0.1, -0.2]
    rows = {
        r["left"]: r
        for r in p.results(store)
        if r["metric"] == "rewrite" and r["right"].endswith("mix")
    }
    assert rows["q4_mopd"]["low"] == 15 and not rows["q4_mopd"]["positive"]
    assert rows["q8_mopd"]["mean"] == 50 and rows["q8_mopd"]["positive"]
