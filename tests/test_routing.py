"""Check the prospective task interventions and the three text similarities."""

import json
import math
from collections import Counter

import pytest
from experiments.evidence import models, run
from experiments.evidence.routing import design as d
from experiments.evidence.routing import features as f
from experiments.evidence.routing import run as collection


def test_panel_and_members():
    assert len(set(d.MEMBERS)) == len(d.MEMBERS) == 29
    assert set(d.MEMBERS) <= set(models.ROSTER)
    assert d.count() == 34_560
    assert set(d.SOURCES) == {"q4", "q8", "sm"}
    assert all(len(set(d.SOURCES[g])) == 3 for g in d.GROUPS)
    assert set(d.cases("discover")).isdisjoint(d.cases("test"))
    assert len({s for part in d.PARTS for _, s in d.cases(part)}) == 72
    assert all(
        d.parts(n) == (("discover", "test") if n in d.DISCOVERY else ("test",)) for n in d.MEMBERS
    )
    assert (
        len({d.seed(n, p, i) for n in d.MEMBERS for p in d.parts(n) for i in d.schedule(p)})
        == d.count()
    )
    assert json.loads(json.dumps(d.plan())) == d.plan()


@pytest.mark.parametrize("part,n", [("test", 48), ("discover", 24)])
def test_same_scenario_and_balanced_orders(part, n):
    entries = d.prompts(part)
    assert len(entries) == 24 * n and sorted(d.schedule(part)) == list(range(n * 24))
    assert set(Counter(x[-1] for x in entries).values()) == {4}
    assert list(Counter(k // 18 for k, _ in d.cases(part)).values()) == [n // 4] * 4
    for i, (case, task, form, draw, prompt) in enumerate(entries):
        idx, situation = d.cases(part)[i // 24]
        assert (idx, i // 8 % 3, i // 4 % 2, i % 4) == (case, task, form, draw)
        assert situation in prompt
        assert prompt.split("\n\n")[1 - form] == situation
        assert prompt.split("\n\n")[form] == d.INTRO[form][task]


def test_text_views_and_masking():
    for x in ("", "abcd", " \n\t 3", "5\n**What?**", "CODE (Python)"):
        assert all(math.isclose(f.dot(v, v), 1.0) for v in f.features(x))
    assert f.features("\uff11\uff12 miles.") == f.features("37 miles.")
    assert f.skeleton("Name: 308. NOW\ntry") == "T: 0. U\nw"
    assert f.rendered(" " * 17 + "a" * 128 + "b") == "a" * 128
    assert f.dot(f.features("abcz")[0], f.features("abcx")[0]) == 0.25
    assert f.dot(f.features("abcz")[0], f.features("xbcx")[0]) == 0
    assert f.features("Batteries 2")[2] == f.features("Flowers 100")[2]
    assert f.features("A" * 128 + "X") == f.features("A" * 128 + "Y")


def test_allow_short_openings_and_capped_long_ones(tmp_path):
    name = "q8_mix"
    path = tmp_path / ("route-" + name + ".jsonl")
    rows = [
        ["test", i, d.seed(name, "test", i), 98, 64, "length", "A" * 128]
        for i in d.schedule("test")
    ]
    rows[0][4:] = [1, "stop", ""]

    def save():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    save()
    assert list(collection.records(tmp_path, name)) == rows
    rows[1][4] = 63
    save()
    with pytest.raises(ValueError, match="limit"):
        list(collection.records(tmp_path, name))
    rows[1][4] = 64
    rows[0][2] += 1
    save()
    with pytest.raises(ValueError, match="seed"):
        list(collection.records(tmp_path, name))


def test_environment_and_identity_must_be_preserved():
    pin = collection.source("q8_mix")
    record = dict(
        identity=list(models.identity("q8_mix")),
        plan=run.digest(d.plan()),
        template=pin["template"],
        tokenizer=pin["tokenizer"],
        weights=pin["weights"],
        sha256="b" * 64,
        renders={"test": "a" * 64},
    )
    collection.check_meta("q8_mix", record)
    for key, bad in [("renders", {}), ("plan", "0" * 64), ("tokenizer", "1" * 64), ("weights", {})]:
        with pytest.raises(ValueError):
            collection.check_meta("q8_mix", {**record, key: bad})
