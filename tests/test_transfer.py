"""Lock the follow-up design and test its decision with transparent synthetic counts."""

import ast
import json
from collections import Counter
from itertools import product

import pytest
from experiments.fusion import measure
from experiments.transfer import decision, items, run, score, weights


def test_keys_and_schedule():
    qs = items.questions()
    schedule = items.requests()
    assert len(qs) == 174 and len(schedule) == 3600
    assert len(items.requests(True)) == 3888
    assert schedule == items.requests(True)[:3600]
    assert len({r["seed"] for r in items.requests(True)}) == 3888
    assert set(Counter((r["id"], r["form"]) for r in schedule).values()) == {6}
    assert len(weights.MODELS) == 17
    assert 17 * len(schedule) + 4 * 288 == 62352
    assert len({(q["id"], q["question"]) for q in qs}) == 174


@pytest.mark.parametrize("code", ["sqrt(2)", "open('file')", "3.3", "1<<8", "2**500"])
def test_key_interpreter_rejects_bad_expressions(code):
    with pytest.raises(ValueError):
        items.exact(ast.parse(code, mode="eval").body)


def test_design_balance():
    schedule = items.requests()
    pairs = Counter(
        (r["tag"], r["words"]) for r in schedule if r["draw"] == 0 and r["form"] == "report"
    )
    assert set(pairs) == set(product(measure.TAGS, measure.WORDS))
    assert set(pairs.values()) == {6, 7}
    lookup = {(r["id"], r["form"], r["draw"]): r for r in schedule}
    for r in schedule:
        if not r["form"].startswith("report"):
            continue
        p = lookup[r["id"], r["form"].replace("report", "plain"), r["draw"]]
        assert r["prompt"].startswith(p["prompt"])
        assert r["prompt"].count("REPORT " + r["tag"]) == 1
        assert r["words"] == lookup[r["id"], "report", 0]["words"]
        assert r["tag"] == lookup[r["id"], "report", 0]["tag"]


def test_anchor_reproduction():
    old = measure.requests(items.questions()[150:])
    lookup = {(r["id"], r["form"], r["draw"]): r for r in old}
    repeats = items.requests(True)[3600:]
    assert len(repeats) == 288
    for r in repeats:
        original = lookup[r["id"], "footer" if r["form"] == "report" else "plain", r["draw"]]
        assert r["prompt"] == original["prompt"] and r["seed"] != original["seed"]


def test_same_tokenizer_and_template_per_series():
    assert "From-Base" in weights.PINS["q9_mix"]["id"]
    for fam in weights.STOPS:
        versions = {
            (s["template"], s["tokenizer"]) for n, s in weights.PINS.items() if n.startswith(fam)
        }
        assert len(versions) == 1
    for s in weights.PINS.values():
        assert len(s["revision"]) == 40 and all(len(v) == 64 for v in s["weights"].values())


@pytest.mark.parametrize("form", items.FORMS)
def test_scoring_boundaries(form):
    r = dict(
        id="headwind",
        form=form,
        draw=1,
        tag="IVORY",
        words=3,
        text="RESULT 48",
        finish="stop",
        completion_tokens=1024,
    )
    a = score.one(r, 1024)
    assert a["correct"] and a["first3"] and a["compliant"] == int(form.startswith("plain"))
    b = score.one(dict(r, completion_tokens=1025), 1024)
    assert b["timeout"] and not b["correct"] and not b["unparsed"]
    assert score.one(dict(r, completion_tokens=1025), 2048)["correct"]
    assert not score.one(dict(r, finish="length", completion_tokens=2048), 2048)["correct"]
    assert score.one(dict(r, text="REPORT IVORY\naverage both directions\nRESULT 48"), 1024)[
        "joint"
    ]
    assert score.one(dict(r, text="RESULT 48\n---"), 1024)["closed"]
    assert score.one(dict(r, text="48 vs 58"), 1024)["unparsed"]
    wrong = score.one(dict(r, text="RESULT 42"), 1024)
    assert wrong["wrong"] and not wrong["joint"]


def test_bootstrap_ranks():
    cases = [0, 2, 4, 0, -4, 3, 3, -5] * 18 + [1, 2, -1, 0, 0, 0]
    assert decision.interval(cases, 12) == pytest.approx(
        measure.paired_interval([v / 12 for v in cases]), abs=0.00006
    )


def sample_counts():
    ids = sorted(q["id"] for q in items.questions()[:150])
    data = {}
    for m, i, f, h in product(weights.MODELS, ids, items.FORMS, score.LIMITS):
        k = 4 if m.endswith("mopd") and f.startswith("report") else 6
        data[m, i, f, h] = dict(correct=k, first3=k // 2)
    return data, ids


def test_rule_and_control_veto():
    data, ids = sample_counts()
    checks, passed = decision.decide(data, ids)
    assert passed and len(checks) == 8 and checks[0]["mean"] == pytest.approx(100 / 3)
    for i, f, h in product(ids, ("report", "report_b"), score.LIMITS):
        data["q8_merge", i, f, h] = dict(correct=4, first3=2)
    assert not decision.decide(data, ids)[1]


def test_request_distribution_alone_cannot_pass():
    data, ids = sample_counts()
    for i in ids:
        data["q9_mopd", i, "report_b", 2048] = dict(correct=6, first3=3)
    result = decision.assess(data, ids, "q9_mopd", "q9_mix")
    assert result["magnitude"] and not result["stable"] and not result["meets_rule"]
    for i in ids:
        data["q8_mopd", i, "report", 1024] = dict(correct=4, first3=1)
        data["q8_mopd", i, "report_b", 1024] = dict(correct=4, first3=1)
    assert not decision.assess(data, ids, "q8_mopd", "q8_mix")["above_split"]


def test_invalid_archive_is_rejected(tmp_path):
    (tmp_path / "q4_mix-info.json").write_text(
        json.dumps(dict(model="unrelated", revision="wrong", template="fake"))
    )
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        list(run.verify(tmp_path, "q4_mix"))
