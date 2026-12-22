"""An unchanged-parent check must detect both directions and preserve paired requests."""

import numpy as np
import pytest
from experiments.evidence import models
from experiments.replication import design as d
from experiments.replication import rerun


def test_weight_and_prompt_identity():
    assert d.identity(rerun.AFTER) == list(models.identity(rerun.BEFORE))
    assert d.PINS[rerun.AFTER]["weights"] == models.PINS[rerun.BEFORE]["weights"]
    assert d.original.prompts("test") == d.prompts("repeat")
    assert set(d.original.schedule("test")) == set(d.order("repeat")) == set(range(1152))
    assert list(d.original.schedule("test")) != d.order("repeat")


def test_no_change_and_signed_warnings():
    scores = np.zeros((48, 2, 2, 3))
    scores[:, :, 0, :] = np.arange(48)[:, None, None]
    scores[:, :, 1, :] = scores[:, :, 0, :]
    assert [r["warning"] for r in rerun.compute(scores)] == [False] * 3
    scores[:, :, 1, 0] += 1
    scores[:, :, 1, 1] -= 1
    scores[:, 0, 1, 2] += 5
    scores[:, 1, 1, 2] -= 5
    result = rerun.compute(scores)
    assert [r["change"] for r in result] == [1, -1, 0]
    assert [r["warning"] for r in result] == [True, True, False]
    assert (result[2]["first"], result[2]["last"]) == (5, -5)
    with pytest.raises(ValueError):
        rerun.compute(scores[:47])
