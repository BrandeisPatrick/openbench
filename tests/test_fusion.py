"""Synthetic fixtures exercise the scorer without downloading weights or contacting a GPU."""

import json
import sys
from decimal import Decimal
from itertools import product

import pytest
from experiments.fusion import analyze, measure, pilot, probes, profiles


def test_every_published_contrast():
    scores = profiles.load_scores()
    rows = list(profiles.comparisons(scores))
    assert len(rows) == 20 and sum(map(len, scores.values())) == 20
    for r in rows:
        left = scores[r["model"]][r["left"]]
        right = scores[r["model"]][r["right"]]
        # Verify by differencing the two recipes' profiles at each corner.
        corners = [
            (left[i] - left[m]) - (right[i] - right[m])
            for i, m in product(("ifeval", "ifbench"), ("aime25", "aime26"))
        ]
        assert min(corners) == r["min_gap"] and max(corners) == r["max_gap"]
        assert sum(corners) / 4 == r["gap"]
    s = [r for r in rows if r["left"] == "MOPD"]
    assert [r["gap"] for r in s] == list(
        map(Decimal, ("7.05", "7.5", "12.25", "6.75", "0.92", "-2.87"))
    )
    assert all(r["rounded_min"] > 0 for r in s[:4])
    assert s[-1]["rounded_max"] == Decimal("-1.67")
    assert sum(r["gap"] > 0 for r in rows if r["left"] != "MOPD") == 11
    assert profiles.serialize(rows) == (profiles.DATA / "contrasts.csv").read_text()
    assert (
        profiles.serialize(profiles.example()) == (profiles.DATA / "joint_bounds.csv").read_text()
    )


def test_partial_identification():
    assert profiles.joint_bounds(61, 70) == (31, 61)
    assert profiles.joint_bounds(20, 40) == (0, 20)
    assert profiles.joint_bounds(82, 100) == (82, 82)
    with pytest.raises(ValueError):
        profiles.joint_bounds(0, 101)


def test_design():
    assert probes.items() == pilot.QUESTIONS
    assert [q["answer"] for q in pilot.QUESTIONS] == [
        360,
        20,
        162,
        240,
        240,
        11,
        360,
        384,
        120,
        800,
        32,
        7200,
        54,
        20,
        164,
        4320,
        1024,
        24,
        100,
        7,
        6918,
        2400,
        460,
        390,
    ]
    requests = measure.requests(pilot.QUESTIONS)
    assert len(requests) == len({r["seed"] for r in requests}) == 432
    for q in pilot.QUESTIONS:
        rows = [r for r in requests if r["id"] == q["id"]]
        assert len(rows) == 18
        assert all(r["prompt"].startswith(q["question"]) for r in rows)
        assert len({(r["tag"], r["words"]) for r in rows}) == 1
    for models in pilot.MODELS.values():
        assert len({m["chat_template_sha256"] for m in models.values()}) == 1
        assert len({m["sha"] for m in models.values()}) == 4
        assert all(len(m["sha"]) == 40 and not m["gated"] for m in models.values())


def test_separate_content_and_form():
    def check(text, form="footer", finish="stop"):
        return measure.grade(
            dict(
                text=text,
                form=form,
                finish=finish,
                draw=0,
                tag="LIME",
                words=3,
                completion_tokens=20,
            ),
            360,
        )

    prefix = "REPORT LIME\napply kinematic equations\nRESULT "
    assert check(prefix + "360")["joint"]
    assert check("scratch work\n" + prefix + "360")["joint"]
    assert not check("scratch work\n" + prefix + "360", "compact")["grammar"]
    assert check(prefix + "18")["grammar"] and not check(prefix + "18")["correct"]
    assert not check(prefix + "360", finish="length")["correct"]
    assert check("Answer: 360.0 m.")["correct"] and not check("Answer: 360.0 m.")["grammar"]
    assert check("answer \N{MINUS SIGN}360")["answer"] == -360
    for text in ("", "RESULT 360.5", "360 or 361", "1/360", "3.6e2", ".360"):
        assert not check(text)["parsed"]


def test_sampling():
    assert measure.pass_at_k(6, 2, 3) == pytest.approx(0.8)
    assert measure.pass_at_k(6, 2, 1) == pytest.approx(1 / 3)
    assert measure.pass_at_k(6, 0, 3) == 0
    assert measure.agreement([1, 1, 1, 2]) == 0.5
    assert measure.agreement([1]) is None
    with pytest.raises(ValueError):
        measure.pass_at_k(6, 2, 7)


def test_end_to_end(tmp_path, monkeypatch):
    out = tmp_path / "fusion-4b"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps(pilot.manifest("4b")))
    gold = {q["id"]: q["answer"] for q in pilot.QUESTIONS}
    for name, model in pilot.MODELS["4b"].items():
        rows = []
        for r in measure.requests(pilot.QUESTIONS):
            y = gold[r["id"]] if name != "Mix" or r["form"] != "footer" else -1
            text = "RESULT " + str(y)
            if r["form"] != "plain":
                text = f"REPORT {r['tag']}\n" + " ".join(["word"] * r["words"]) + "\n" + text
            rows.append(
                dict(
                    **r,
                    rendered_prompt=r["prompt"],
                    model=model["id"],
                    revision=model["sha"],
                    text=text,
                    prompt_tokens=10,
                    completion_tokens=8,
                    finish="stop",
                    cuda="test",
                    gpu="test",
                    torch="test",
                    vllm="test",
                    transformers="test",
                )
            )
        with pytest.raises(ValueError, match="missing trials"):
            measure.score(pilot.QUESTIONS, model, rows[:-1])
        with pytest.raises(ValueError, match="Duplicate"):
            measure.score(pilot.QUESTIONS, model, [*rows, rows[0]])
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", ["pilot", "--score-only", "--out", str(tmp_path)])
    pilot.main()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["paired_pp"]["MOPD minus Mix"]["cost"] == [-100.0] * 3
    assert summary["paired_pp"]["MOPD minus Merge"]["cost"] == [0.0] * 3
    assert summary["means"]["Mix"]["footer_wrong_agreement"]["mean"] == 1.0
    assert summary["means"]["MOPD"]["footer_wrong_agreement"]["items"] == 0
    raw, tables, verified, environment = analyze.collect(out, "4b")
    assert verified == summary and len(set(environment)) == 1
    exported = analyze.describe(raw, tables, summary)
    assert len(exported["form_counts.csv"]) == 12
    assert len(exported["item_means.csv"]) == 96
    assert exported["comparisons.csv"][0]["mean_pp"] == -100
    (out / "manifest.json").write_text("{}")
    with pytest.raises(SystemExit):
        pilot.main()


def test_paired_sensitivity():
    d = analyze.sensitivity([-1 / 6, 0, 1 / 6])
    assert d["positive"] == d["negative"] == 1
    assert d["min_loo_pp"] == pytest.approx(-100 / 12)
    assert d["max_loo_pp"] == pytest.approx(100 / 12)
    assert d["sd_pp"] == pytest.approx(100 / 6)
    assert d["approx_items_for_5pp"] == 88


def test_unresolved_sensitivity():
    rows = [
        dict(model=model, form=form, correct=c, n=10, unresolved=u)
        for model, form, c, u in [
            ("A", "plain", 8, 1),
            ("A", "footer", 6, 3),
            ("B", "plain", 7, 2),
            ("B", "footer", 6, 1),
        ]
    ]
    result = analyze.ambiguity_bounds(rows, "A", "B")
    assert result["observed_pp"] == 10
    assert result["lowest_pp"] == -40
    assert result["highest_pp"] == 30


def test_direct_completes_factorial_without_changing_primary(tmp_path):
    from experiments.fusion import direct

    jobs = direct.schedule()
    primary = measure.requests(pilot.QUESTIONS)
    assert len(jobs) == 144
    assert not {r["seed"] for r in jobs} & {r["seed"] for r in primary}
    plain = {(r["id"], r["draw"]): r["prompt"] for r in primary if r["form"] == "plain"}
    gold = {r["id"]: r["answer"] for r in pilot.QUESTIONS}
    assert all(
        r["prompt"].split(" Use exactly")[0] == plain[r["id"], r["draw"]].split(" You may show")[0]
        for r in jobs
    )
    (tmp_path / "manifest.json").write_text(json.dumps(direct.manifest()))
    for model, m in direct.MODELS.items():
        data = []
        for r in jobs:
            correct = "RESULT " + str(gold[r["id"]])
            if r["draw"] == 1:
                correct = "calculation\n" + correct
            data.append(
                dict(
                    **r,
                    model=m["id"],
                    revision=m["sha"],
                    rendered_prompt=r["prompt"],
                    text=correct,
                    completion_tokens=5,
                    finish="stop",
                    vllm="test",
                    cuda="test",
                    torch="test",
                    transformers="test",
                    gpu="test",
                )
            )
        with pytest.raises(ValueError, match="Missing"):
            direct.evaluate(data[1:], model)
        with pytest.raises(ValueError, match="Duplicate"):
            direct.evaluate([*data, data[1]], model)
        (tmp_path / (model + ".jsonl")).write_text("".join(json.dumps(j) + "\n" for j in data))
    checked, stats, _ = direct.load_direct(tmp_path)
    assert stats["Merge"]["correct"] == 1
    assert stats["MOPD"]["joint"] == pytest.approx(5 / 6)
    profiles = {
        m: {i: dict(plain_correct=0.75, footer_correct=0.5, compact_correct=0.5) for i in gold}
        for m in direct.MODELS
    }
    cuts = direct.direct_comparison(profiles, checked)
    assert cuts["Mix"]["interaction"] == [-25] * 3
    assert cuts["Mix"]["direct_report_cost"] == [50] * 3
    assert cuts["Mix"]["no_report_work_cost"] == [-25] * 3


def test_audit_preserves_failures_and_closing_fences():
    from experiments.fusion import audit

    r = dict(
        id="motion",
        text="RESULT 360\n\n```",
        draw=0,
        form="plain",
        finish="stop",
        completion_tokens=4,
    )
    assert audit.variants(r)["primary"] == 0 and audit.variants(r)["closed"] == 1
    assert audit.variants(dict(r, finish="length"))["closed"] == 0
    assert audit.variants(dict(r, text="Maybe 360 or 180\n---"))["closed"] == 0
    assert audit.variants(dict(r, text="360"))["exact_result"] == 0
    assert audit.variants(dict(r, text="360"))["primary"] == 1
    assert audit.variants(dict(r, text="RESULT 180"))["wrong"] == 1


def test_wording_variant():
    from experiments.fusion import direct, wording

    seen = {r["seed"] for r in [*direct.schedule(), *measure.requests(pilot.QUESTIONS)]}
    model = direct.MODELS["MOPD"]
    rows = []
    for req, previous in zip(wording.schedule(), direct.schedule(), strict=True):
        assert req["prompt"].replace(wording.NEW, wording.OLD) == previous["prompt"]
        assert req["seed"] not in seen
        seen.add(req["seed"])
        rows.append(
            dict(
                **req,
                model=model["id"],
                revision=model["sha"],
                text="RESULT 360",
                finish="stop",
                completion_tokens=5,
                rendered_prompt=req["prompt"],
            )
        )
    t = wording.score(rows, "MOPD")
    assert t["motion"]["joint"] == 1
    assert t["optics"]["joint"] == 0
    assert t["optics"]["compliance"] == 1
    rows[5]["prompt"] = "a different prompt"
    with pytest.raises(ValueError):
        wording.score(rows, "MOPD")


def test_released_counts_reproduce_without_private_runs():
    from experiments.fusion import reproduce

    reproduce.main()
