"""Checks on the public replays and the design of the separate policy experiment."""

import csv
import io
import math
from collections import Counter
from decimal import Decimal
from itertools import product

import numpy as np
import pytest
from experiments.confirm import design as second
from experiments.graders import (
    answers,
    checker,
    collect,
    data,
    design,
    invariance,
    matching,
    mentions,
    opus,
    policy,
    regrade,
    reports,
    selection,
    switches,
    transfer,
)
from experiments.shift import design as first


def table(x):
    return list(csv.DictReader(io.StringIO(x.decode())))


def test_pinned_acquisition():
    summary = design.summary()
    assert summary["sha256"] == reports.FROZEN
    assert summary["total"] == 104400
    assert set(summary["counts"].values()) == {16576, 1648}
    assert len({s for model in design.MODELS for _, _, s in design.schedule(model)}) == 104400
    assert len(design.examples()) == 368
    assert len(design.judge("judge_general")) == 412
    assert len(checker.grades()) == 1104
    assert design.options("letter")["allowed_token_ids"] == [32, 33]
    assert design.options("natural")["max_tokens"] == 384
    assert "allowed_token_ids" not in design.options("fill")
    with pytest.raises(ValueError):
        design.prompts("unknown")


def test_bridge_contains_exactly_the_earlier_math_requests():
    expected = Counter(design.chat(first.prompt(i, 0, w)) for i, w in product(range(96), range(2)))
    expected.update(design.chat(second.prompt(i, 0, w, 0)) for i, w in product(range(96), range(2)))
    assert Counter(x.text for x in design.bridge()) == expected


def test_gate_only_for_unresolved_equivalence():
    g = checker.grades()
    assert g["word-0-0-0", "alternative"] == ("19", 1, 0)
    assert g["word-0-0-1", "alternative"] == ("19pears", 0, 1)
    assert g["word-0-0-1", "wrong"] == ("20pears", 0, 1)
    assert not checker.route("19", "18", False)
    assert checker.route(design.box("19"), "18", False)
    assert not checker.route("19", "", False)
    assert not checker.route("19", "19pears", True)
    assert regrade.wrap("19") == regrade.wrap(design.box("19"))
    assert (
        regrade.normalized("a<|im_start|>assistant19</s>Bad", lambda s, **kw: s)
        == "<|im_start|>assistant19"
    )
    assert regrade.safe_fragment(r"\frac{1}{3}")
    assert not regrade.safe_fragment("a" * 241)


def test_parquet_reduction_roundtrip():
    row = {
        "source": "topic",
        "question_type": "text",
        "generations_count": 2,
        "solution_is_valid": "Yes",
        "problem_is_valid": "Yes",
        "correctness": dict(
            zip(collect.GRADES, ([True, None], [False, False], [True, False]), strict=True)
        ),
    }
    records = collect.summarize(4, [row, row])
    assert records == {(4, "topic", "text", 1, 2, "1x", "00", "10"): 2}
    assert len(table(collect.pack(records)[0])) == 1
    with pytest.raises(ValueError):
        collect.summarize(0, [{**row, "generations_count": 1}])
    with pytest.raises(ValueError):
        collect.bits([0])
    assert table(collect.exposure([("2 apples, 3 pears", "5")]))[1]["questions"] == "1"


def test_archive_and_missingness():
    raw = data.panels()["two"]
    assert sum(raw.values()) == 420305
    sample = data.complete(raw)
    assert sum(sample.values()) == 294551
    assert sum(v for k, v in raw.items() if "x" not in k[0] + k[1]) == 294551
    t = selection.table_pair(sample, "program", "ai")
    assert sum(t[k] for k in selection.RELATIONS) == 294551
    assert [t[k] for k in selection.RELATIONS] == [180282, 7931, 99233, 4767, 2338]
    assert t["single"] == 225140
    assert selection.table_pair(sample, "program", "fallback")["oppose"] == 0
    low, high = next(r[2:] for r in selection.missing_bounds(raw) if r[0] == "opposite")
    assert float(low) == pytest.approx(100 * 2338 / 420305)
    assert float(high) == pytest.approx(100 * (2338 + 19886 + 20226) / 420305)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_added_credit_identity_on_every_binary_pattern(k):
    labels = ["".join(s) for s in product("01", repeat=k)]
    for u, v in product(labels, repeat=2):
        probs, pairs = selection.distances({(u, v, u): 1})
        gap = probs["fallback"]["01"] - probs["program"]["01"]
        assert pairs["program", "fallback"] == pytest.approx((gap, gap))
    with pytest.raises(ValueError):
        selection.choose("x")


def test_exact_sampling_and_paired_tests():
    assert transfer.classify(1, (0.1, 0.3), (0.1, 0.3)) == pytest.approx(0.6)
    assert transfer.matched(12, 0, 0) == (0.5, 0.0, 0.0)
    assert transfer.matched(6, 1.0, 0.0) == (1.0, 1.0, 0.0)
    assert transfer.matched(6, 0.0, 1.0) == (0.0, 0.0, 1.0)
    for n in (1, 12, 96, 384):
        x, a, b = transfer.matched(n, 0.16, 0.16)
        assert x == pytest.approx(0.5)
        assert a == pytest.approx(b) and a + b <= 0.05 + 1e-10
    with pytest.raises(ValueError):
        transfer.binom(3, 1.01)
    with pytest.raises(ValueError):
        transfer.masses("two", 2)
    with pytest.raises(ValueError):
        transfer.matched(2, 0.6, 0.6)
    assert np.isclose(
        transfer.masses("two", 1)[1] - transfer.masses("two", 1)[0], 46463 / (294551 * 2)
    )


def test_reverse_design_on_four_rules():
    assert switches.contrast("01", "00") == (0, 1, 1, 0)
    assert switches.contrast("11", "10") == (0, 1, 0, 1)
    assert switches.contrast("10", "01") == (1, -1, 0, 1)
    assert switches.identification(20, 0.5) == pytest.approx((0.25, 0.25, 0.25))
    assert switches.identification(48, 0.60)[0] == pytest.approx(0.57537019)
    z = switches.identification(192, 1)
    assert z == pytest.approx((1, 0.50, 0.75))
    for p in (0.01, 0.1, 0.5, 0.9, 0.99):
        discordance, toward = switches.conditional(p, math.log(1.5))
        assert discordance > 0 and toward == pytest.approx(0.6)
        assert switches.conditional(p, 0)[1] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        switches.conditional(1, 1)


def test_independent_readouts_and_coverage():
    assert len(mentions.finite()) == 190
    assert sum(len(g) for g in answers.keys().values()) == 192
    assert answers.keys()["matched"][-2] == r"\frac{40}{3}"
    assert mentions.numbers("x=2,345.0, minus \N{MINUS SIGN}4 and .1") == [2345, -4, Decimal(".1")]
    assert mentions.marked(r"**9** \boxed{19} **2**") == [19]
    assert mentions.marked("**19 pears** tail 5") == [19]
    assert not mentions.marked("**19 and 18**")
    x = mentions.score(("initial", "48", 0, 0, 0), "**24**\n5")
    assert x[6:11] == (0, 1, 1, 0, 1)
    seen = opus.observations()
    assert len(seen) == 4032
    ordinary = [v for (_, m, *_), v in seen.items() if not m.endswith("d")]
    assert len(ordinary) == 3840
    assert sum(row.boxed - row.plain for row in ordinary) == 832
    assert all((not f.unresolved and f.numeric) for f in ordinary if f.boxed != f.plain)
    assert sum(f.unresolved for f in ordinary) == 10
    assert sum(f.boxed - f.plain for f in ordinary if not f.cap) == 703


def test_problem_intervals_and_opportunities():
    by = table(opus.reductions()["opportunity.csv"])
    both = next(r for r in by if r["model"] == "ordinary")
    assert [int(both[k]) for k in ("messages", "strict", "plain_any", "boxed_any")] == [
        1920,
        301,
        97,
        635,
    ]
    for panel, gaps in (("initial", [-7, 68, 75]), ("matched", [-8, 53, 61])):
        series = opus.resample(panel)
        assert [r[4] for r in series] == gaps
        assert float(series[0][6]) < 0 < float(series[0][7])
        assert float(series[2][6]) > 0
        assert all(sum(r[-3:]) == 96 for r in series)


def test_published_direction_counts():
    records = table(data.published())
    assert Counter(r["direction"] for r in records if r["relative"]) == {
        "negative": 6,
        "near zero": 1,
        "positive": 1,
    }
    assert records[1]["hard"] == "26.42"


def test_joint_replay():
    assert reports.verify() == 24


def test_within_grade_condition_and_audit():
    assert invariance.sign(0, 0) == 1 and invariance.sign(3, 0) == 0.25
    assert invariance.sign(30, 3) == pytest.approx(1.401174814e-6)
    out = invariance.reports()
    subsample = [r for r in table(out["invariance.csv"]) if r["match"] == "first"]
    assert len(subsample) == 92
    assert sum(float(r["bonferroni"]) < 0.05 for r in subsample) == 4
    assert not any(float(r["bonferroni"]) < 0.05 for r in subsample if r["kind"] != "adjacent")
    for panel, n, a, b in [("initial", 72, 30, 3), ("matched", 77, 26, 5)]:
        raw = list(invariance.eligible(panel, "48", "5", 1))
        chosen = list(invariance.select(raw, "first"))
        assert n == len(chosen) == len({k[0] for k in chosen})
        assert invariance.counts(chosen, "used_box")[-2:] == (a, b)
        for i, w, d, x, y in chosen:
            assert x.passed and y.passed and not (x.unresolved or y.unresolved)
            assert x == opus.observations()[panel, "48", i, w, d]
            assert y == opus.observations()[panel, "5", i, w, d]
    with pytest.raises(ValueError):
        invariance.sign(-1, 2)


def test_reading_multiple_forms():
    assert policy.final_box(r"\boxed{8} \boxed{\text{19 pears}}") == r"\text{19 pears}"
    assert policy.final_box(r"\boxed{8} \boxed{9") is None
    assert policy.inside("19} extra") == "19"
    for e in design.examples():
        assert policy.match_form(e, e.simple) == 0 and policy.match_form(e, e.alternative) == 1
        assert policy.match_form(e, None) == -1
    assert policy.letter("letter", "1", "A") == 1
    assert policy.letter("correct", "1", "A") == 0
    assert policy.letter("correct", "0", "A") == 1
    assert policy.grade("judge_general", "Final Decision: No. Final Decision: Yes", None) == (0, 0)
    assert policy.grade("judge_r1", "1", lambda s, **k: "1") == (-1, 1)
    assert policy.grade("judge_tuned", r"\boxed{1}", lambda s, **k: "1") == (1, 1)


def constructed_flags(intervention=False):
    """Exercise the frozen gate on known mathematical cases only."""
    for m in design.MODELS:
        for p in design.prompts(m):
            if p.panel not in ("letter", "fill", "correct", "grade"):
                continue
            e = policy.ITEMS[p.item]
            if e.block != "word":
                continue
            for j in range(design.N[p.panel]):
                if p.panel == "grade":
                    value = int(p.condition == "alternative")
                elif p.panel == "correct":
                    value = 1
                else:
                    value = int(intervention and m in design.HYBRIDS and e.side == 1)
                yield m, p.panel, p.item, p.condition, j, 0, 1, value, -1, -1, -1


def test_logic_on_constant_inputs_only():
    first = policy.analyze(list(constructed_flags()))
    assert first["primary"] == (0, 0, 0) and not first["all_pass"]
    changed = list(constructed_flags(True))
    other = policy.analyze(changed)
    assert other["primary"] == (1, 1, 1) and other["all_pass"]
    assert sum(int(r["n"]) for r in table(policy.aggregate(changed))) == len(changed)
    for i, row in enumerate(changed):
        if row[1] == "fill" and row[0] in design.HYBRIDS and policy.ITEMS[row[2]].side:
            changed[i] = (*row[:7], -1, *row[8:])
    failed = policy.analyze(changed)
    assert failed["primary"] == (0.5, 0.5, 0.5) and not failed["all_pass"]
    assert failed["arbitrary_invalid"] == [0, 1]
    with pytest.raises(ValueError):
        policy.analyze(changed[1:])


def test_rescue_counterexample_and_extremes():
    assert matching.counterexample() == ((5, 1, 3), (5, 3, 1))
    assert matching.extremes("initial", "48", "5", False) == (72, 19, 6, 13, 47, 2, 45)
    assert matching.extremes("matched", "48", "5", False) == (77, 11, 9, 2, 44, 1, 43)
    assert matching.extremes("matched", "48", "5", True) == (78, 9, 9, 0, 46, 0, 46)
    for r in table(matching.reports()["matching.csv"]):
        assert int(r["minimum"]) <= int(r["maximum"])
        assert int(r["maximum"]) <= int(r["eligible"])
