"""The supplementary comparison uses the same prompt and no teacher samples."""

from itertools import product

import numpy as np
import pytest
from experiments.evidence.routing.aggregate import similarity
from experiments.replication import aggregate, transfer


def test_score_is_mean_of_cross_model_draw_pairs():
    x = ["A", "", "hello A", "b"]
    y = ["A", "hello B", "example", "A"]
    z = ["x", "zz", "c" * 142, "SS"]

    def mean(a, b):
        return np.mean([similarity(i, j) for i, j in product(a, b)])

    observed = transfer.projection(*(aggregate.means(q)[0] for q in [x, y, z]))
    assert observed == pytest.approx(mean(x, y) - mean(x, z), abs=1e-12)
    assert transfer.projection(*(aggregate.means(q)[0] for q in [x, y, y])) == 0


def test_project_and_size_weights_and_flags():
    assert len(transfer.SOURCE_MODELS) == 6 and len(transfer.TARGETS) == 15
    assert not set(transfer.SOURCE_MODELS) & set(transfer.TARGETS)
    x = np.zeros((3, 48, 2, 3))
    x[:] = (0.4, 0.2, 0.1)
    assert transfer.summarize(x) == dict(
        gap=20,
        low=20,
        high=20,
        adjusted_low=20,
        adjusted_high=20,
        q2=20,
        q4=20,
        q9=20,
        first=20,
        last=20,
        qwen3=30,
        smol=10,
        flag=True,
    )
    # Positive pooled means alone are insufficient.
    x[0] = 0
    assert not transfer.summarize(x)["flag"]
    x[:] = 0.5
    x[:, :, 0] = -0.1
    assert not transfer.summarize(x)["flag"]
    x.fill(0)
    x[:, 0] = 0.1
    assert transfer.summarize(x)["adjusted_low"] == 0
    assert not transfer.summarize(x)["flag"]
    x.fill(np.nan)
    with pytest.raises(ValueError):
        transfer.summarize(x)


def test_all_nine_contrasts_and_false_alarms():
    z = np.ones((48, 2, 3))
    data = {k: z * (k.split("_")[1] in transfer.STUDENTS) for k in transfer.TARGETS}
    rows = transfer.compute(data)
    assert [r["flag"] for r in rows] == [True] * 6 + [False] * 3
    for g in ("q2", "q4", "q9"):
        data[g + "_sum"] = z
    rows = transfer.compute(data)
    assert [r["flag"] for r in rows] == [True, True, False] * 2 + [False, True, True]
