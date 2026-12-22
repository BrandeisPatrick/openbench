"""Budget matching, output constraints and response identities."""

import json
from collections import Counter

import pytest
from experiments.evidence.budgets import design as d
from experiments.evidence.budgets import run as acq


def test_budget_order_and_balance():
    assert d.plan()["count"] == 4_608
    assert len(d.problems()) == 48
    assert list(Counter(q.family for q in d.problems()).values()) == [2] * 24
    assert len(d.panel()) == 768
    assert sorted(d.order()) == list(range(768))
    assert len({d.seed(m, i) for m in d.MEMBERS for i in d.order()}) == 4_608
    assert list(Counter(map(d.prompt, d.order())).values()) == [2] * 384
    assert d.SAMPLING["max_tokens"] == 2560 > max(d.TARGET) * 1.35
    assert json.loads(json.dumps(d.plan())) == d.plan()
    for i, (item, word, target, draw) in enumerate(d.panel()):
        assert item == i // 16 and draw == i % 2 and word == d.ARMS[(i // 4) % 4]
        question = d.problems()[item]
        assert d.expected(item) == (question.value0 if item % 2 == 0 else question.value1)
        assert d.TEXT[word].format(n=target) in d.prompt(i)
        assert d.prompt(i).endswith("<think>\n")
        assert "Insufficient information" not in d.prompt(i)
        assert d.prompt(i).split("\n")[:-2] == d.prompt((i // 16) * 16).split("\n")[:-2]


def test_generated_length_windows_and_intervention():
    for width in (15, 25, 35):
        for n in range(1, d.LIMIT + 1):
            lo, hi = [d.response(n, t, width) for t in d.TARGET]
            assert lo == -hi
            assert lo == int(abs(n - 512) <= 512 * width / 100) - int(
                abs(n - 1536) <= 1536 * width / 100
            )
    for n, expected in [(383, 0), (384, 1), (640, 1), (641, 0), (1152, -1), (1920, -1), (1921, 0)]:
        assert d.response(n, 512) == expected
    assert d.measure(512, False, 512)["w25"] == 0
    with pytest.raises(ValueError):
        d.response(300, 500)


def test_inference_only_clipping_can_mimic_tracking():
    pairs = [d.measure(1300, True, t) for t in d.TARGET]
    for key, points in [
        ("w25", 0),
        ("naive", 100),
        ("visible", 50),
        ("bound_min", 0),
        ("bound_max", 100),
    ]:
        assert sum(r[key] for r in pairs) * 50 == points
    for target in d.TARGET:
        for n in range(1, d.LIMIT + 1):
            record = d.measure(n, n != d.LIMIT, target)
            assert record["bound_min"] <= record["w25"] <= record["bound_max"]


@pytest.mark.parametrize(
    "s,stop,hit",
    [
        (r"\boxed{23}", True, 1),
        (r"\boxed{23.0}", True, 1),
        (r"\boxed{23}", False, 0),
        (r"\boxed{23}\boxed{22}", True, 0),
        (r"\boxed{23}\boxed{no}", True, 0),
        ("23", True, 0),
        (r"\boxed{23 kg}", True, 0),
        (r"\boxed{2,3}", True, 0),
    ],
)
def test_last_box(s, stop, hit):
    assert d.boxed(s, stop, 23) == hit


def test_restart_preserves_seed_and_limit(tmp_path):
    path = tmp_path / "budget-scale.jsonl"
    rows = [[i, d.seed("scale", i), 134, d.LIMIT, "length", "test"] for i in d.order()]

    def save():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    save()
    assert list(acq.records(tmp_path, "scale")) == rows
    rows[1][3] -= 1
    save()
    with pytest.raises(ValueError, match="truncation"):
        list(acq.records(tmp_path, "scale"))
    with pytest.raises(ValueError, match="identity"):
        list(acq.records(tmp_path, "maximum", path))
