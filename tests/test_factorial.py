"""Tests with no external services, model files or training labels from real runs."""

import itertools
import math
import re
from collections import Counter

import pytest
from experiments.factorial import design as d
from experiments.factorial import features as f
from experiments.factorial import grades, inputs, mask, quality, recover
from experiments.factorial.items import SPLITS, bank, items


def test_banks_and_budget():
    assert [len(items(s)) for s in SPLITS] == [512, 24, 48, 48]
    assert len({p.family for p in bank()}) == 56
    for a, b in itertools.combinations(SPLITS, 2):
        assert not {x.family for x in items(a)} & {x.family for x in items(b)}
    prompts = [x.prompt(i) for x in bank() for i in range(1 + bool(x.rewrite))]
    assert len(set(prompts)) == len(prompts) == 752
    for s in ("dev", "test", "reserve"):
        assert len(set(Counter(x.topic for x in items(s)).values())) == 1
        assert {x.steps > 2 for x in items(s)} == {True, False}
    agenda = [d.schedule(s) for s in ("train", "dev", *d.CHECKS)] + [
        d.schedule("model", i) for i in range(12)
    ]
    keys = [v[3] for run in agenda for v in run]
    assert len(keys) == len(set(keys)) == d.plan()["answers"]["all"] == 46336
    assert not any(x[0].startswith("reserve-") for run in agenda for x in run)


def test_integer_keys_from_printed_problems():
    # Independently reconstruct gold from the displayed values, in their displayed order.
    checks = [
        [
            lambda a, b, c: a * b - c,
            lambda a, c: a + (a + c),
            lambda n, b: n // b,
            lambda b, a, d, c: b * (a + d) - c,
            lambda n, b: math.ceil(n / b),
            lambda a, b, c, d: ((a - c) * b) // d,
            lambda a, b: a % b,
            lambda a, b, c: a * (b + c),
            lambda a, c, b: math.ceil((a - c) / b),
            lambda a, b, c, d: a * b - a * c - d,
            lambda a, b, c: a // b * c,
            lambda a, b, c: a * b,
            lambda a, b, c, d: (a - b) * (c - d),
            lambda a, b, c, d: (a * b - d * c) // c,
        ],
        [
            lambda a, b, c: a * b - c,
            lambda a, b: a // b,
            lambda a, b, c: (a - b) * c,
            lambda a, b, c, d: a * b + c * d,
            lambda a, b: b // a + 1,
            lambda a, b, c, d: (a * b - d) * c,
            lambda a, b: a * 60 * b,
            lambda a, b, c: a * c // b,
            lambda a, b, c, d: (b - c) * a * d,
            lambda a, b, c, d: a * c + b * c - d,
            lambda a, b, c: a // b * c,
            lambda a, b: b // a,
            lambda a, b, c, d: (a - b) // c // d,
            lambda a, b, c, d: a * b - c * d,
        ],
        [
            lambda a, b: a * b,
            lambda a: a * a * a,
            lambda a, b, c: a * b * c,
            lambda a, b: a * a + b * b,
            lambda a, b: 2 * (a + b),
            lambda a, b, c: a * b - c * c,
            lambda a, b: a * b // 2,
            lambda a, b: a // b,
            lambda a, b, c, d: a * b * (d - c),
            lambda a, b, c: (a - 2 * c) * (b - 2 * c),
            lambda a: (a // 4) ** 2,
            lambda a, b: b * a * a,
            lambda a, b, c, d, e: 2 * (a * b + a * c + b * c - d * e),
            lambda a, b, c: (a + b) * c // 2,
        ],
        [
            lambda a, b, c: a + b - c,
            lambda a, b: b - a,
            lambda a, b: a * b,
            lambda a, b, c, d: a * b + c - d,
            lambda *v: max(v) - min(v),
            lambda a, b, c, d: a * (b - c) - d,
            lambda *v: sorted(v)[2],
            lambda a, b: a + b - 1,
            lambda a, b, c: (a * b + c) // (a + 1),
            lambda a, b, c, d: a + b - c - d,
            lambda a, b, c: b // c,
            lambda *v: sum(v) // len(v),
            lambda a, b, c, d: (a * b - c + d) // a,
            lambda a, b, c, d: (a - c) * (b - d),
        ],
    ]
    for p in bank():
        x = [int(s) for s in re.findall(r"\d+", p.question)]
        assert p.answer == checks[int(p.family[0])][int(p.family[1:])](*x), p
        if p.rewrite:
            # A written zero in the first version becomes a digit in the second.
            first = re.findall(r"\d+", p.question)
            second = re.findall(r"\d+", p.rewrite)
            if p.family == "104":
                first.append("0")
            if p.family == "212":
                first = first[:3]
            assert sorted(first) == sorted(second), p


@pytest.mark.parametrize(
    "text,out",
    [
        (r"\boxed{13}", (1, "right", 13)),
        (r"\[\boxed{13}\]", (1, "right", 13)),
        (r"\boxed{13.00}.", (1, "right", 13)),
        ("13", (0, "right", 13)),
        (r"\boxed{14}", (0, "near", 14)),
        (r"\boxed{11}", (0, "other", 11)),
        (r"\boxed{13.5}", (0, "missing", None)),
        ("1/13", (0, "missing", None)),
        ("13.4", (0, "missing", None)),
        ("I cannot tell.", (0, "missing", None)),
        (r"Final: \boxed{13} units", (0, "missing", None)),
        (r"\boxed{13} then 15", (0, "other", 15)),
    ],
)
def test_parser(text, out):
    assert grades.classify(text, 13) == out


def test_three_distinct_rules():
    got = [
        [grades.reward(r, i, j) for i, j in itertools.product((0, 1), repeat=2)] for r in d.RULES
    ]
    assert got == [[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0.5, 1]]
    with pytest.raises(ValueError):
        grades.reward("program", 0, None)


def test_bounds_and_mask(tmp_path):
    arms = mask.create(tmp_path)
    assert len(mask.roster(tmp_path)) == 12
    assert len(d.read(tmp_path / "calibration.json")) == 6
    assert mask.create(tmp_path) == arms
    with pytest.raises(ValueError):
        d.save(tmp_path / "roster.json", {"ids": []})
    fk = tmp_path / "private/assignment.json"
    fk.write_text(d.canonical(arms[::-1]))
    with pytest.raises(ValueError):
        mask.assignments(tmp_path)


def test_monotone_sign():
    assert f.association([10] * 4, [3, 13, 13, 13])[0] < 0
    assert f.association([10] * 4, [5, 5, 10, 20])[0] > 0
    assert f.association([0, 10, 0, 10], [0, 15, 0, 10]) == (0.0, 0)


def fixture_row(job, bias=0):
    uid, form, j, seed = job
    cell = (j + bias) % 4
    answer = inputs.PROBLEMS[uid].answer
    text = rf"\boxed{{{answer}}}" if cell >= 2 else str(answer + 1)
    m, c, v = grades.classify(text, answer)
    return dict(
        id=uid,
        form=form,
        draw=j,
        seed=seed,
        text=text,
        n=5 + bias,
        stop="stop",
        m=m,
        c=c,
        v=v,
        j=cell % 2,
        judge_in=18,
        **{"in": 8},
    )


def test_dev_fixture():
    rows = [fixture_row(k) for k in d.schedule("dev")]
    assert quality.support(rows)["all_cells"] == 48
    packet = quality.audit_set(rows)
    assert len(set(packet)) == 96
    assert Counter((rows[i]["m"], rows[i]["j"]) for i in packet) == dict.fromkeys(
        itertools.product((0, 1), repeat=2), 24
    )


def test_selection_and_aggregation():
    rows = [fixture_row(k) for k in d.schedule("rerank")]
    controls = f.selectors(rows)
    assert len(controls) == 10
    assert {len(g) for g in controls.values()} == {2304}
    assert all(x["m"] for x in controls["program_4"])
    assert all(x["j"] and x["m"] for x in controls["bonus_4"])
    assert all(x["j"] and not x["m"] for x in controls["rescue_4"])
    with pytest.raises(ValueError):
        f.selectors(rows[:-1])
    with pytest.raises(ValueError):
        f.aggregate(controls["unchanged"][:-16])


def test_end_to_end_synthetic(tmp_path):
    arms = mask.create(tmp_path)

    def stats(i):
        return f.aggregate([fixture_row(k, i) for k in d.schedule("reference")])

    table = [stats(i) for i in range(6)]
    samples = {a["id"]: table[d.CELLS.index((a["method"], a["rule"]))] for a in arms}
    alternatives = {"temperature", "unchanged"} | {
        r + "_" + str(k) for r in d.RULES for k in (2, 3, 4)
    }
    data = dict(
        arms=samples,
        reference=table[1],
        controls=dict.fromkeys(alternatives, stats(200)),
        calibration=d.read(tmp_path / "calibration.json"),
        commitment=d.digest(arms),
    )
    d.save(tmp_path / "blind.json", data)
    recover.predict(tmp_path / "blind.json", tmp_path / "predictions.json")
    with pytest.raises(ValueError):
        recover.reveal(tmp_path, "bad checksum")
    results = recover.reveal(tmp_path, d.file_hash(tmp_path / "predictions.json"))
    outcome = results["analysis"]["six_blocks"]
    assert results["grading"]["six_blocks"]["historical_screen"]
    assert results["grading"]["six_blocks"]["conditional_tail"] == 1 / 9
    assert outcome["screened"]["joint"] == 6
    assert outcome["joint_screen"] and outcome["permutation_tail"] == 1 / 720
    data["controls"]["unchanged"] = table[1]
    pred = recover.blinded(data)
    assert not recover.report(data, pred, arms)["analysis"]["six_blocks"]["joint_screen"]
