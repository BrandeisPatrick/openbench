import numpy as np
from experiments.evidence.budgets import design as d
from experiments.evidence.budgets import wording as w


def sample():
    return {model: np.array([[22, 1300, 1, 0] for _ in d.panel()]) for model in d.MEMBERS}


def test_identifier_does_not_affect_paired_change():
    data = sample()
    for m in data:
        for i, (_, a, t, _) in enumerate(d.panel()):
            if a == "label" and m == "exact":
                data[m][i, 1] = t
    assert all(x["mean"] == 0 for x in w.summarize(data))


def test_positive_is_larger_original_advantage():
    data = sample()
    for i, (_, a, t, _) in enumerate(d.panel()):
        if a == "literal":
            data["exact"][i, 1] = t
            data["large"][i, 1] = 2048 - t
    effects = w.summarize(data)
    assert effects[0]["mean"] == effects[0]["low"] == effects[0]["high"] == 100
    assert effects[1]["mean"] == -100
    assert effects[-1]["mean"] == -100


def test_recovery_from_main_analysis():
    rng = np.random.default_rng(72)
    x = sample()
    for observations in x.values():
        observations[:, 1] = rng.integers(100, 2450, size=len(d.panel()))
    rows = w.summarize(x)
    primary, _ = w.a.compute(x)
    levels = {(r["left"], r["right"], r["arm"]): r for r in primary["contrasts"]}
    for r in rows:
        literal, paraphrase = (levels[r["left"], r["right"], k] for k in ["literal", "paraphrase"])
        assert abs(r["mean"] - literal["mean"] + paraphrase["mean"]) < 2e-7
