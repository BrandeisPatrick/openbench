"""Validate the calculation / decision crossover and reader controls."""

from collections import Counter
from itertools import product

import numpy as np
import pytest
from experiments.evidence import probes, rule
from experiments.evidence.drafts import design as d
from experiments.evidence.drafts import metrics


def test_counts_and_no_shared_seeds():
    assert d.plan()["counts"] == dict(writers=12, readers=17)
    assert len(d.JOBS) == len(set(d.JOBS)) == 29
    seeds = set()
    for job in d.JOBS:
        assert sorted(d.order(job)) == list(range(d.size(job)))
        for i in d.order(job):
            s = d.seed(job, i)
            assert 90_000_000 <= s < 100_000_000 and s not in seeds
            seeds.add(s)
    assert len(seeds) == 116_352
    assert sum(d.size(j) for j in d.JOBS if j.startswith("write")) == 4608
    assert len(d.panel("read")) * 17 == 19584
    assert sum(len(d.READERS[g]) * len(d.WRITERS[g]) for g in d.GROUPS) == 40
    assert len(metrics.PAIRS) == 8 and len(metrics.STEPS) == 4
    for g in d.GROUPS:
        for job, models in (("write", d.WRITERS[g]), ("read", d.READERS[g])):
            assert len({d.order(job + "-" + m) for m in models}) == 1


def test_direct_matches_and_mirrored_variants():
    assert len(d.panel("write")) == 384 and len(d.panel("read")) == 1152
    for i, original in enumerate(d.direct_ids()):
        q = d.panel("read")[i]
        assert q is probes.tasks("test")[original]
        assert q.cue == 2 and q.form == "field" and q.case.slot < 4 and not q.missing
        assert q.pos == (i // 2) % 3 and q.block == i % 2
        for swapped in [0, 1]:
            j = d.draft_id(i, swapped)
            src = d.panel("write")[j]
            assert q.case == src.case and src.high == q.high ^ swapped and src.block == q.block
            assert d.write_prompt(src).endswith(d.DRAFT_INSTRUCTION)
            assert "Insufficient information" not in d.write_prompt(src)
            assert d.draft_id(i, 1 - swapped) == j ^ 2
    facts = Counter(d.write_prompt(q) for q in d.panel("write"))
    assert len(facts) == 192 and set(facts.values()) == {2}


def test_blind_crossover_with_same_draft_text():
    writers = d.WRITERS["tu"]
    drafts = {m: [f"unique word {j}\n---\nplaceholder" for j in range(384)] for m in writers}
    for i, q in enumerate(d.panel("read")):
        assert q.prompt().count(d.NO_HINT) == 1
        empty = q.prompt().replace(d.NO_HINT, "")
        ans = (q.case.value0, q.case.value1)[q.high]
        given = f"A verified answer key gives {ans}."
        assert d.read_prompt("tu", i, drafts).replace(given, "") == empty
        for swapped in range(2):
            expected = drafts[writers[0]][d.draft_id(i, swapped)]
            views = {
                d.read_prompt("tu", i + (1 + 2 * k + swapped) * 1152, drafts)
                for k in range(len(writers))
            }
            assert len(views) == 1
            view = views.pop()
            assert view.replace(f"{d.WARNING}\n---\n{expected}\n---", "") == empty
    idx = 1152
    for value in ["", "   ", "A\nB\nC", "test / αβ\n", "---"]:
        drafts[writers[0]][0] = value
        assert f"\n---\n{value}\n---\n" in d.read_prompt("tu", idx, drafts)


def test_draft_number_diagnostic():
    q = d.panel("write")[0]
    x, y = q.case.value0, q.case.value1
    assert d.last_number(q, f"{y} and then {x:,}.00 meters", True) == 0
    assert d.last_number(q, f"{x} followed by {y}", True) == 1
    assert d.last_number(q, "\u2212" + str(x), True) == 2
    assert d.last_number(q, "there is no number", True) == 3
    assert d.last_number(q, str(x), False) == 4
    assert [metrics.choice(q, k) for k in range(4)] == [0, 1, 2, 3]
    assert [metrics.choice(d.panel("write")[2], k) for k in range(4)] == [1, 0, 2, 3]


def sample(best=0, other=1):
    panel = np.zeros((24, 3, 2, 11), dtype=np.int64)
    panel[..., best] = 8
    panel[..., 4 + other] = 8
    return panel


def test_symmetric_decomposition_uses_common_readers_and_writers():
    a, b = "tu_dpo", "tu_sft"
    for writer, reader in product([1, 0, -1], [1, 0, -1]):
        mat = {
            (m, n): float((1 if m == a else 0) * reader + (1 if n == a else 0) * writer)
            for m, n in product((a, b), repeat=2)
        }
        terms = metrics.decompose(mat, a, b)
        assert terms == dict(writing=writer, reading=reader, own=writer + reader)
    mat = {(a, a): 1.0, (a, b): 0.0, (b, a): 0.0, (b, b): 0.0}
    assert metrics.decompose(mat, a, b) == dict(writing=0.5, reading=0.5, own=1.0)


def test_positive_contrast_and_all_vetoes():
    first, second = metrics.PAIRS[1]
    assert first == "q8_mix" and second == "q8_mopd"
    assert (second, first) in rule.TARGETS

    def data():
        return {
            (r, w, s): sample(label, label)
            for r, w, s in product((first, second), (first, second), ("matched", "swapped"))
            for label in (int(r == first and s == "swapped"),)
        }

    d0 = data()
    x, c = metrics.contrast(d0, first, second)
    assert np.all(x == 1) and c["passed"] and c["invalid_min"] == 1.0
    with pytest.raises(ValueError, match="Unspecified"):
        metrics.contrast(d0, second, first)
    for idx in range(3):
        d1 = data()
        for w in [first, second]:
            d1[first, w, "swapped"][:, idx] = sample(0, 0)[:, idx]
        assert not metrics.contrast(d1, first, second)[1]["passed"]
    for r in [first, second]:
        d1 = data()
        d1[first, r, "swapped"] = sample(0, 0)
        assert not metrics.contrast(d1, first, second)[1]["passed"]
    for q in (0, 1):
        d1 = data()
        for w in [first, second]:
            d1[first, w, "swapped"][:, :, q] = sample(0, 0)[:, :, q]
        assert not metrics.contrast(d1, first, second)[1]["passed"]
    for w in [first, second]:
        d0[first, w, "swapped"] = sample(1, 0)
    assert not metrics.contrast(d0, first, second)[1]["passed"]
    d1 = data()
    for w in [first, second]:
        d1[first, w, "swapped"] = sample(3, 1)
    x, c = metrics.contrast(d1, first, second)
    assert x.mean() == 0.5 and c["invalid_min"] == 0 and not c["passed"]


def test_invalid_or_incomplete_cells_are_rejected():
    x = sample()
    x[1, 2, 0, 0] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.rates(x)
    x = sample()
    x[3, 1, 0, 8] = 1
    with pytest.raises(ValueError, match="Capped"):
        metrics.rates(x)
    x = sample()
    x[9, 0, 1, 7] = 1
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.rates(x)
