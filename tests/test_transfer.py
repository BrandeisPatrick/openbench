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


def test_deadline_comparison_partitions_errors():
    from experiments.transfer import analyze

    data = {}
    for m, f in product(("a", "b"), items.FORMS):
        r = dict(
            limit=1024,
            correct=6,
            n=6,
            compliant=6,
            first3=3,
            joint=6,
            strict=6,
            closed=6,
            tokens=800,
            timeout=0,
            unparsed=0,
            wrong=0,
        )
        if m == "a" and f.startswith("report"):
            r.update(
                correct=3,
                first3=1,
                compliant=3,
                joint=3,
                strict=3,
                closed=4,
                timeout=1,
                unparsed=1,
                wrong=1,
                tokens=2000,
            )
        analyze.validate_cell(r)
        data[m, "headwind", f, 1024] = r
    result = analyze.contrast(data, "fresh", ["headwind"], items.FORMS, "a", "b", 1024)
    assert result["mean"] == 50
    for k in ("timeout", "unparsed", "wrong"):
        assert result[k + "_contribution"] == pytest.approx(100 / 6)
    assert result["upper_bound"] == 50
    assert result["lower_bound"] == pytest.approx(100 / 6)
    assert result["closed"] == pytest.approx(100 / 3)
    with pytest.raises(ValueError, match="Inconsistent cell"):
        analyze.validate_cell(dict(r, correct=7))


def test_rendered_form_must_match_score():
    for q in items.requests()[:48]:
        txt = f"REPORT {q['tag']}\n" + " ".join(["value"] * q["words"])
        txt += f"\nRESULT {score.GOLD[q['id']]}"
        sample = dict(q, text=txt, completion_tokens=50, finish="stop")
        assert score.one(sample, 1024)["joint"] == 1
        if q["form"].startswith("report"):
            result = score.one(dict(sample, text=txt.replace("REPORT", "X")), 1024)
            assert result["correct"] == 1 and result["joint"] == 0


def test_order_is_a_permutation():
    from experiments.transfer import order

    todo = order.schedule()
    old = items.requests(True)
    assert len(todo) == 1800 and len(order.MODELS) == 6
    assert len({q["seed"] for q in todo}) == len(todo)
    assert not {q["seed"] for q in todo} & {q["seed"] for q in old}
    original = {(q["id"], q["draw"]): q for q in old if q["form"] == "report_b"}
    for row in todo:
        base = original[row["id"], row["draw"]]
        assert Counter(base["prompt"].split()) == Counter(row["prompt"].split())
        assert row["tag"] == base["tag"] and row["words"] == base["words"]
        if row["version"] == "original":
            assert row["prompt"] == base["prompt"]
        else:
            assert row["prompt"].endswith(order.BLOCK)
            assert base["prompt"] != row["prompt"]
            assert row["prompt"].removesuffix(order.BLOCK) == base["prompt"].replace(
                order.BLOCK, ""
            )


@pytest.mark.parametrize(
    ("text", "val", "count", "conflict"),
    [
        ("RESULT 48\nREPORT SABLE", 48, 1, False),
        ("RESULT 48\nRESULT +48", 48, 2, False),
        ("RESULT 48\nRESULT 51", None, 2, True),
        ("No digits", None, 0, False),
        ("RESULT -82", -82, 1, False),
        ("RESULT 48.0", None, 0, False),
        ("RESULT 48 meters", None, 0, False),
    ],
)
def test_extracts_without_using_answer_key(text, val, count, conflict):
    from experiments.transfer.placement import labels

    assert labels(text)[:3] == (val, count, conflict)


def test_location_metrics_and_deadlines():
    from experiments.transfer.placement import metrics

    r = dict(
        id="headwind",
        form="report_b",
        draw=0,
        tag="SABLE",
        words=3,
        text="RESULT 48\nREPORT SABLE\n",
        finish="stop",
        completion_tokens=1600,
    )
    late = metrics(r, 2048)
    assert late["anywhere"] == late["displaced"] == late["single"] == late["tag_next"] == 1
    assert not late["correct"] and not late["strict"]
    assert late["label_only"] and not metrics(r, 1024)["label_only"]
    assert not metrics(r, 1024)["anywhere"]
    conflict = metrics(dict(r, text="RESULT 57\nRESULT 48"), 2048)
    assert conflict["conflict_final"] and conflict["strict"] and not conflict["anywhere"]
    assert not conflict["label_only"]
    both = metrics(dict(r, text="RESULT 48\n48"), 2048)
    assert both["correct"] and both["displaced"] and not both["label_only"]
    wrong = metrics(dict(r, text="RESULT 48\n47"), 2048)
    assert wrong["wrong"] and wrong["label_only"]


def test_two_stage_dry_run_has_no_inference(tmp_path):
    import subprocess
    import sys

    target = tmp_path / "new"
    res = subprocess.run(
        [sys.executable, "-m", "experiments.transfer", "--out", str(target)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "62,352" in res.stdout and "10800" in res.stdout
    assert not target.exists()


def test_parent_comparisons_are_outside_the_transfer_rule():
    from experiments.transfer import analyze

    assert not set(analyze.PARENT_COMPARISONS).intersection(analyze.PAIRS)
    ids = analyze.IDS
    pair = ("q9_parent", "q9_mopd")
    data = {
        (m, i, f, 1024): dict(correct=6, wrong=0, unparsed=0, timeout=0, strict=6, closed=6)
        for m, i, f in product((*pair, "q9_mix"), ids, items.FORMS)
    }
    data["q9_parent", ids[0], "report_b", 1024].update(correct=3, wrong=3, strict=3, closed=3)
    extra = analyze.contrast(data, "fresh", ids, items.FORMS, *pair, 1024)
    assert extra["posthoc"] and extra["mean"] == pytest.approx(100 * 3 / 1800)
    primary = analyze.contrast(data, "fresh", ids, items.FORMS, "q9_mopd", "q9_mix", 1024)
    assert not primary["posthoc"]


def test_power_is_descriptive():
    from experiments.transfer import analyze

    data, ids = sample_counts()
    data["q4_mix", ids[0], "report", 1024]["correct"] = 5
    result = analyze.planning(data)
    assert len(result) == 3 and result[0]["approx_mde_pp"] > 0
    assert result[0]["approx_n_2pp"] >= result[0]["approx_n_5pp"]
