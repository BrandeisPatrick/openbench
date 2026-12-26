"""The selection rule can be replayed without the trained policies or any weights."""

from collections import Counter

from experiments import grader_calibration as g
from experiments.grading_results.development import development


def test_replay_development():
    h = development()
    assert set(h["measurements"]) == {"initial", "brief", "format", "option"}
    first = h["measurements"]["initial"]
    assert (first["n10"], first["n01"], first["caps"], first["cap_approved"]) == (0, 645, 335, 325)
    assert sum([first["n00"], first["n01"], first["n10"], first["n11"]]) == 768
    assert h["audits"]["initial"]["agree"] == 64
    assert len(h["fixtures"]) == 6
    assert h["chosen"] == "format"


def test_grading_demos():
    f = list(g.fixtures())
    assert len(f) == 160
    assert set(Counter(x[0] for x in f).values()) == {16}
    assert sum(t[-1] for t in f) == 48
    for _, problem, gold, reply, _ in f:
        assert problem not in g.RUBRIC and problem not in reply
        a = g.judge_message(problem, gold, reply, False)
        b = g.judge_message(problem, gold, reply, True)
        assert a != b
        assert a.split("Question: " + problem)[1] == b.split("Question: " + problem)[1]
        assert "A = PASS" in a and "B = PASS" in b


def test_rubric_requires_each_check():
    data = {k: [2.0, 1.0, 34] for k in g.PARTS}
    assert g.decision(data)["j"] == 1
    for k in g.PARTS:
        assert g.decision({**data, k: [3.0, 3.0, 20]})["j"] == 0
        assert g.decision({**data, k: [1.0, 2.0, 20]})["j"] == 0


def test_rubric_and_recalibration():
    from experiments import grader_check as check
    from experiments.grading_results.rubric import recalibration, rubric

    basic = rubric()
    assert basic["selected"] == "format"
    assert basic["audit"]["agree"] == 74
    assert basic["fixtures"]["bare_box"] == basic["fixtures"]["partial"] == 0
    revised = recalibration()
    assert revised["selected"] == check.INSTRUCTION == "short"
    assert sum(revised["cases"].values()) == 159
    assert revised["original_audit"] == 89
    assert len(list(check.cases())) == 160
    assert {x[-1] for x in check.jobs()}.isdisjoint(x[-1] for k in g.CASES for x in g.jobs(k))
    assert {x[1] for x in check.cases()}.isdisjoint(x[1] for x in g.fixtures())


def test_validation_and_study_threshold_agree():
    from experiments import grader_check as check
    from experiments.factorial import design, inputs
    from experiments.grading_results.validation import validation

    data = validation()
    assert data["audit"]["agree"] == 69
    assert set(data["checks"].values()) == {16}
    assert data["support"]["rescue_opportunities"] == 21
    assert data["support"]["bonus_opportunities"] == 13
    assert design.INSTRUCTION == check.INSTRUCTION == "short"
    assert design.plan()["judge_cutoff"] == check.CUTOFF == 8
    for p in design.items("dev"):
        assert all(p.prompt(f) == g.wording(check.INSTRUCTION, p, f) for f in (0, 1))
    request = design.schedule("train")[0]
    a = inputs.PROBLEMS[request[0]]
    parts = {k: [8, -8, 24] for k in g.PARTS}
    score = g.decision(parts)
    assert check.decide(score) == 0
    score.update(
        id=a.uid,
        form=0,
        draw=0,
        seed=request[3],
        text=str(a.answer),
        stop="stop",
        n=2,
        m=0,
        c="right",
        v=a.answer,
        j=0,
        cutoff=check.CUTOFF,
        **{"in": 7},
    )
    assert inputs.validate(score, request, True)["j"] == 0


def test_development_rejections():
    from experiments.grading_results import margin

    got, review = margin.validation()
    assert got["program_pass"] == 162
    assert got["program_only"] == got["all_positive"] == got["only_match"] == 29
    assert got["zero_paired_bonus"] == 0
    assert review == {"match": 27}
