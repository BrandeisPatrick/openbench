"""Exercise the conditional Opus decision with constructed data and known answers."""

import json
from collections import defaultdict

import numpy as np
import pytest
from experiments.shift import batch, markers, release
from experiments.shift import design as d


def test_references_and_markup():
    # Checked separately from the generator using the authored prompts.
    assert list(markers.KEY) == [
        24,
        198,
        83,
        55,
        504,
        10,
        540,
        7,
        12,
        46,
        40,
        56,
        330,
        9,
        11,
        8,
        455,
        8,
        210,
        4,
        21,
        47,
        150,
        18,
        111,
        13,
        400,
        30,
        8,
        30,
        270,
        1050,
        102,
        48,
        190,
        205,
        3,
        440,
        360,
        30,
        12,
        100,
        660,
        6,
        17,
        510,
        14,
        48,
        193,
        24,
        24,
        3,
        13,
        24,
        192,
        8,
        30,
        70,
        192,
        40,
        126,
        8,
        50,
        40,
        30,
        2448,
        300,
        72,
        21,
        48,
        11,
        162,
        12,
        11,
        3,
        4,
        4,
        85.5,
        30,
        23,
        36,
        43,
        24,
        9,
        5,
        2,
        14,
        13.2,
        42.5,
        112,
        12,
        77,
        9,
        106.25,
        11,
        6,
    ]

    def fields(text):
        return dict(zip(markers.FIELDS, markers.markers(text, 0, 0, 0), strict=True))

    assert markers.contains("cost $1,050.00.", 1050)
    assert markers.contains("**106.250%**", 106.25)
    assert not markers.contains("240, 1.24 or 24.3", 24)
    assert fields("  # A question?")["heading"] and fields("**24**")["bold"]
    assert fields("  - 24")["list"]
    assert fields("```python\ndef boxes(n):")["definition"]
    assert fields(" " * 12)["empty"]
    assert fields("a" * 127 + "24")["number_last"] and not fields("a" * 127 + "24")["number_first"]
    assert not fields("2" + "4" * 123)["number"]
    assert markers.plain_text("  # **Hi!** a_b?") == "hi a b"


def test_polarity_and_no_centering():
    texts = np.full((8, 3, 2, 2), "old", dtype=object)
    texts[[4, 5, 7], 2] = "!new"
    values = release.per_case(texts)
    release.validate(values, True)
    assert values["alignment"] == pytest.approx(values["excess"])
    assert values["alignment"] > 0 and values["setting_gap"] == 0
    assert values["b"] == pytest.approx(0)
    assert values["e_next128"] == pytest.approx(0)
    assert values["e_uncentered"] > values["excess"]
    texts[[4, 5, 7]] = "!new"
    values = release.per_case(texts)
    assert values["excess"] == pytest.approx(0)
    assert values["e_uncentered"] > 0


def test_gate_requires_every_condition():
    stats = defaultdict(lambda: (1.0, 0.5, 1.5, np.ones(4)))
    data = {release.MAIN: [{"excess": 1.0} for i in range(96)]}
    closed = defaultdict(set)
    closed["cap"].update(range(96))

    def verdict():
        return release.decision(data, stats, closed, {})

    assert verdict()["localized"]
    assert verdict()["exclude"]["cap"] == {"n": 0, "mean": None}
    for condition in (*release.TESTS, *release.SENSITIVE, "excess"):
        stats[release.MAIN, condition] = (-1, -2, 0, -np.ones(4))
        assert not verdict()["localized"]
        del stats[release.MAIN, condition]


def test_public_pipeline(tmp_path):
    src = tmp_path / "fiction"
    src.mkdir()
    for phase in batch.PHASES:
        entries = {}
        for row in d.schedule(phase):
            model, _, t, _, _ = row
            changed = model in ("5", "55", "5d") and t == 1
            entries[d.key(*row)] = {
                "state": "succeeded",
                "input": 100,
                "output": 30,
                "stop": "end_turn",
                "model": d.IDS[model.removesuffix("d")],
                "text": "Changed code." if changed else "Previous.",
            }
        batch.write_once(batch.path(src, phase, "intent"), d.plan())
        dest = batch.path(src, phase, "answers")
        batch.write_once(dest, entries)
        batch.write_once(batch.path(src, phase, "digest"), release.F(dest))
        batch.write_once(
            batch.path(src, phase, "final"),
            {
                "created_at": "2026-01-01",
                "ended_at": "2026-01-01",
                "state": "ended",
                "counts": {"succeeded": len(entries)},
            },
        )
    out = tmp_path / "release"
    release.export(out, src)
    q = release.run_analysis(out, True)
    assert q["localized"] and q["matched_alignment"] and q["excess"][0] > 0
    assert sum(x["requests"] for x in q["usage"].values()) == 7488
    assert release.run_analysis(out) == q
    assert not any(b"Previous." in p.read_bytes() for p in out.iterdir())
    p = out / release.NAMES[2]
    meta = json.loads(p.read_text())
    meta["acquisition"]["pilot"]["usd"] += 1
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        release.run_analysis(out)


def test_mmd_uses_only_disjoint_within_draws():
    from experiments.shift import baseline

    x = ["yes", "yes"]
    y = ["no", "no"]
    assert baseline.mmd(x, x) == pytest.approx(0)
    assert baseline.mmd(x, y) == pytest.approx(100 * (1 - baseline.k("yes", "no")))
    assert baseline.mmd(x, y) == baseline.mmd(y, x)
    assert baseline.mmd(["yes", "no"], ["no", "yes"]) < 0
    with pytest.raises(ValueError):
        baseline.mmd(x, ["no"])
