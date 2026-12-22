"""Matched replication checks. No orders, model weights, or raw responses needed."""

import csv
from collections import Counter

import numpy as np
import pytest
from experiments.confirm import analysis as m
from experiments.confirm import design as d
from experiments.confirm import observations as o
from experiments.confirm import run
from experiments.delivery import assess
from experiments.delivery import design as old
from experiments.shift import batch, release
from experiments.shift import design as original


def test_pinned_study_matches_initial_instructions():
    assert run.validate()["n"] == 6144
    assert len(set(d.situations())) == 96
    for t in range(4):
        assert Counter(x[:2] for x in d.layout()[24 * t : 24 * (t + 1)]) == {k: 6 for k in m.FIXED}
    for p in range(4):
        block = d.order(p)
        assert len(block) == d.SIZES[p] * 64
        assert set(block) == set(d.cells(p))
        assert all(x == d.SIZES[p] // 4 for x in Counter(i // 24 for i in d.cases(p)).values())
    for i in range(96):
        for t in range(3):
            for s in range(2):
                j = next(k for k in range(96) if original.layout()[k][s] % 2 == d.layout()[i][s])
                template = original.params("5", j, t, s)
                template["messages"][0]["content"] = template["messages"][0]["content"].replace(
                    d.bank.situations()[j], d.situations()[i]
                )
                assert d.request(("5", i, t, s, 1, 0))["params"] == template
                if t == 1:
                    assert (
                        d.prompt(i, t, s, 0).split("\n\n")
                        == d.prompt(i, t, s, 1).split("\n\n")[::-1]
                    )
    with pytest.raises(ValueError):
        d.prompt(0, 0, 1, 1)


def test_no_duplicate_or_unaffordable_stage(tmp_path, monkeypatch):
    assert run.guard(0, tmp_path)["n"] == 3072
    with pytest.raises(FileNotFoundError):
        run.guard(1, tmp_path)
    monkeypatch.setattr(run, "load", lambda *args: ({}, {"cost_usd": 19}))
    with pytest.raises(ValueError, match="budget"):
        run.guard(1, tmp_path)

    def uncertain(*args, **kwargs):
        raise RuntimeError("timeout")

    monkeypatch.setattr(batch, "ant", uncertain)
    with pytest.raises(RuntimeError, match="timeout"):
        run.submit(0, tmp_path)
    assert (tmp_path / "0" / "intent.json").exists()
    with pytest.raises(FileExistsError):
        run.submit(0, tmp_path)


def test_refusals_kept_signatures_dropped():
    p = 3
    answers = []
    for c in d.cells(p):
        answers.append(
            {
                "custom_id": d.key(c),
                "result": {
                    "type": "succeeded",
                    "message": {
                        "model": original.IDS[c[0]],
                        "content": [
                            {"type": "thinking", "thinking": "omitted"},
                            {"type": "text", "text": "answer"},
                        ],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 20, "output_tokens": 10},
                    },
                },
            }
        )
    first = answers[0]["result"]["message"]
    first["stop_reason"] = "refusal"
    first["content"] = []
    data = run.reduce_results(p, answers)
    assert len(data) == 512 and "omitted" not in str(data)
    assert data[d.key(d.cells(p)[0])]["text"] == ""
    with pytest.raises(ValueError):
        run.reduce_results(p, answers[:-1])
    with pytest.raises(ValueError):
        run.reduce_results(p, [*answers, answers[0]])
    first["model"] = "mismatch"
    with pytest.raises(ValueError):
        run.reduce_results(p, answers)


def test_closing_fence_alone():
    x = "\x60\x60\x60python\ndef total(x):\n    return 2*x\n"
    assert o.static(x, "max_tokens")[-1] == 1
    assert o.static(x + "\x60\x60\x60", "end_turn")[-1] == 0
    assert o.static(x + "print(total(", "max_tokens")[-1] == 0
    plain = o.static("def f(n): return n", "end_turn")
    assert plain[:2] == (1, 0) and not plain[-1]
    assert not o.static("", "refusal")[0]


def test_position_order_and_primary_contrasts():
    data = {}
    vectors = {}
    for p in range(4):
        for c in d.cells(p):
            v, i, _t, s, _b, flip = c
            after = d.layout()[i][s] ^ flip
            ok = v in ("47", "48") or (s == 0 and after == 1)
            strict = v in ("47", "48")
            row = {k: 0 for k in o.FLAGS}
            row.update(
                function=int(ok),
                closed_function=int(strict),
                fence_pair=int(strict),
                stop="end_turn",
                input=10,
                output=10,
                chars=35,
            )
            data[c] = row
    for i in range(96):
        for w in o.WIDTHS:
            vectors[i, w] = np.array([2, 0, 4, 8, 5, 1, 7, 2, 4, 5, 4, 6, 6, 3, 1], float)
    scores, levels, _ = m.assemble(data, vectors)
    assert np.all(scores["before_after"]["D"] == 3)
    assert np.all(scores["after_before"]["D"] == 3)
    assert np.all(scores["order_difference"]["L"] == 50)
    assert np.all(scores["all_positions"]["L"] == 75)
    assert np.all(scores["assigned"]["E"] == -3)
    assert np.allclose(scores["all_positions"]["P"], 25)
    for key in ("L", "P", "D"):
        assert np.allclose(
            scores["all_positions"][key],
            np.mean([scores[k][key] for k in m.POSITION[1:5]], axis=0),
        )
    _, ci, _, summary = m.report(data, vectors, 0)
    assert summary["reversal"] and all(summary["checks"].values())
    assert sum(r[6] == 4 for r in ci) == 4
    assert len(levels) == 24
    for r in data.values():
        r.update(function=1, closed_function=1, fence_pair=1)
    decision = m.report(data, vectors, 0)[-1]
    assert not decision["reversal"] and not decision["parser"]


def test_original_data_reproduces_target_quantities():
    old_rows = release.load_items(original.OUT / release.NAMES[1])[release.MAIN]
    records = assess.load(assess.A, old.OUT)
    rates = np.zeros((96, 4, len(m.READ)))
    for (v, i, _s, _b, _, _), r in records.items():
        if v in d.VERSIONS:
            for key in ("function", "closed_function"):
                rates[i, d.VERSIONS.index(v), m.READ.index(key)] += 25 * r[key]
    distances = np.array(
        [[r["mmd_code_" + k] for k in ("47_48", "48_5", "5_55")] for r in old_rows]
    )
    q = m.paired_metrics(distances, rates)
    assert np.mean(q["D"]) == pytest.approx(12.853731576317)
    assert np.mean(q["L"]) == pytest.approx(14.84375)
    assert np.mean(q["P"]) == pytest.approx(31.510416666667)


def test_public_aggregate_keys_when_released():
    if not (d.OUT / o.FILES[-1]).exists():
        assert not d.OUT.exists()
        return
    with (d.OUT / "levels.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == 24 and sum(int(r["n"]) for r in rows if r["scope"] == "all_positions") == 3072
    )
    assert all(int(q["strict"]) + int(q["fence_only"]) <= int(q["function"]) for q in rows)
