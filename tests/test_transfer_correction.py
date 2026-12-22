"""Guard the family size, order statistics and direction checks in the published correction."""

import csv

import numpy as np
import pytest
from experiments.replication import aggregate, analysis, transfer
from experiments.replication import transfer_correction as correction


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, (500, 19500)), (4, (125, 19875)), (6, (83, 19917)), (9, (55, 19945))],
)
def test_percentile_ranks(count, expected):
    low, high = correction.ranks(20000, count)
    assert (low, high) == expected
    assert low * 40 * count <= 20000 < (low + 1) * 40 * count


@pytest.mark.parametrize(("n", "k"), [(0, 1), (20000, 0), (100, 9)])
def test_invalid_schedules(n, k):
    with pytest.raises(ValueError):
        correction.ranks(n, k)


def test_nine_comparisons_can_reverse_a_six_comparison_flag():
    # Center a fixed gradient between the 55th and 83rd bootstrap order statistics.
    item = np.random.default_rng(104).uniform(-0.15, 0.15, size=48)
    draws = np.sort(analysis.weights(48) @ item)
    item -= (draws[54] + draws[82]) / 2
    grid = np.broadcast_to(item[:, None, None], (48, 2, 3))
    data = {m: grid if m.endswith("_label80") else np.zeros_like(grid) for m in transfer.TARGETS}
    rows = correction.compare(data)
    assert len(rows) == 9
    for r in rows[:3]:
        assert r["original_flag"] and not r["nine_flag"]
        assert r["nine_low"] < 0 < r["original_low"] < r["original_high"] < r["nine_high"]
    assert not any(r["original_flag"] or r["nine_flag"] for r in rows[3:])


def test_release_preserves_original_results():
    with (aggregate.OUT / transfer.OUTPUT).open() as f:
        original = list(csv.DictReader(f))
    rows = correction.compare(transfer.load(aggregate.OUT))
    for old, new in zip(original, rows, strict=True):
        for key in ("left", "right", "gap"):
            assert old[key] == str(new[key])
        assert new["nine_low"] <= float(old["adjusted_low"]) == new["original_low"]
        assert new["nine_high"] >= float(old["adjusted_high"]) == new["original_high"]
        assert not new["nine_flag"] and not new["original_flag"]
    correction.verify(aggregate.OUT)
