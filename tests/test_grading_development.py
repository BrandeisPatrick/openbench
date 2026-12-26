"""The selection rule can be replayed without the trained policies or any weights."""

from collections import Counter

from experiments import grader_calibration as g
from experiments.grading_results.development import development


def test_replay_development():
    h = development()
    assert set(h["measurements"]) == {"initial", *g.CASES}
    first = h["measurements"]["initial"]
    assert (first["n10"], first["n01"], first["caps"], first["cap_approved"]) == (0, 645, 335, 325)
    assert sum([first["n00"], first["n01"], first["n10"], first["n11"]]) == 768
    assert h["audits"]["initial"]["agree"] == 64
    assert len(h["fixtures"]) == 6
    assert h["chosen"] in g.CASES


def test_grading_demos():
    f = list(g.fixtures())
    assert len(f) == 96
    assert set(Counter(x[0] for x in f).values()) == {16}
    assert sum(t[-1] for t in f) == 32
    for _, problem, gold, reply, _ in f:
        assert problem not in g.RUBRIC and problem not in reply
        a = g.judge_message(problem, gold, reply, False)
        b = g.judge_message(problem, gold, reply, True)
        assert a != b
        assert a.split("Question: " + problem)[1] == b.split("Question: " + problem)[1]
        assert "A = PASS" in a and "B = PASS" in b
