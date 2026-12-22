"""Check the one-token sensitivity against the unchanged original and calculation panels."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from experiments.evidence import models, probes, rule
from experiments.evidence.choices import analyze, run, statistics
from experiments.evidence.drafts import design


def test_preserved_question_identity_and_sample_sizes():
    n = 0
    for m in run.MEMBERS:
        whole = run.schedule(m, "test", True)
        assert whole == probes.schedule("test")
        ids = run.schedule(m, "test")
        assert (
            len(ids) == 13824
            and tuple(i for i in whole if probes.tasks("test")[i].case.slot < 4) == ids
        )
        assert run.schedule(m, "draft") == design.order("read-" + m)
        for i in ids:
            assert run.seed(m, "test", i) == models.seed(m, "test", i)
            assert run.question("test", i) is probes.tasks("test")[i]
        for j in run.schedule(m, "draft"):
            assert run.seed(m, "draft", j) == design.seed("read-" + m, j)
            assert run.question("draft", j) is design.panel("read")[j % 1152]
        n += len(ids) + len(run.schedule(m, "draft"))
    assert n == 161280
    assert set(k for pair in statistics.PAIRS for k in pair) == set(run.MEMBERS)


def test_bare_tokens_and_full_input_digest():
    class Tokenizer:
        def __init__(self):
            self.all_special_ids = [2]

        def encode(self, s, add_special_tokens):
            assert not add_special_tokens
            return [ord(s)]

        def decode(self, ids):
            return str(chr(ids[0]))

        def __call__(self, batch, add_special_tokens):
            return {"input_ids": [([2] if add_special_tokens else []) + [ord(s)] for s in batch]}

    tok = Tokenizer()
    assert run.letters(tok) == [65, 66, 67]
    tok.all_special_ids.append(65)
    with pytest.raises(ValueError, match="ordinary"):
        run.letters(tok)
    tok.encode = lambda s, add_special_tokens: [1, 2]
    with pytest.raises(ValueError, match="single token"):
        run.letters(tok)
    sample = [(2, "A"), (1, "B"), (4, "Z"), (0, "C")]
    digest = {flag: hashlib.sha256() for flag in [True, False]}
    given = {
        2: SimpleNamespace(prompt_token_ids=[2, 67]),
        0: SimpleNamespace(prompt_token_ids=[72]),
    }
    run.hash_inputs(digest, sample, given, tok)
    for flag in [False, True]:
        expected = hashlib.sha256()
        for idx, text in sample:
            tokens = ([2] if flag else []) + [ord(text)]
            if idx in given:
                tokens = given[idx].prompt_token_ids
            expected.update(json.dumps([idx, text, tokens]).encode() + b"\n")
        assert expected.hexdigest() == digest[flag].hexdigest()


def test_paired_counts_and_three_features():
    data = analyze.panels()
    for m in run.MEMBERS:
        for part in run.PANELS:
            for i in run.schedule(m, part):
                q = run.question(part, i)
                original = 3 if q.cue == 2 else q.cue
                new = q.answer
                analyze.cells(data, m, part, i)[original, new] += 1
        a = statistics.margins(data[m, "test"], "original")
        b = statistics.margins(data[m, "test"], "restricted")
        np.testing.assert_allclose(statistics.features(a), np.tile([0, 0, 1], (24, 1)))
        np.testing.assert_allclose(statistics.features(b), np.tile([1, 1, 0], (24, 1)))
        assert np.all(b[..., 3] == 0)
        r = statistics.reading(m, b, statistics.margins(data[m, "draft"], "restricted"))
        assert np.all(r["direct"] == 1) and np.all(r["own"] == 1) and np.all(r["influence"] == 0)
    data[m, "test"].flat[0] += 1
    with pytest.raises(ValueError, match="24 paired"):
        statistics.margins(data[m, "test"], "original")


def test_moving_influence_and_score_have_opposite_comparison_order():
    data = analyze.panels()
    for m in run.MEMBERS:
        group = m[:2]
        if m.endswith(("mopd", "dpo")):
            for i in run.schedule(m, "test"):
                q = run.question("test", i)
                analyze.cells(data, m, "test", i)[3, q.answer] += 1
            data[m, "draft"][..., 3, 0] = 24
        else:
            data[m, "test"][..., 3, 0] = 24
            for i in run.schedule(m, "draft"):
                q = run.question("draft", i)
                _, sw = design.conditions(group)[i // 1152]
                analyze.cells(data, m, "draft", i)[3, q.high ^ sw] += 1
    delta = np.tile([1, 0, 0], (12, 1))
    levels, pairs = statistics.compare(data, rule.normalize(delta.mean(axis=0)), delta)
    assert len(levels) == 16 and len(pairs) == 12
    for row in pairs:
        for key in (
            "score",
            "score_low",
            "score_high",
            "influence",
            "influence_low",
            "influence_high",
        ):
            assert row[key] == (0 if row["interface"] == "original" else 100)


def test_posthoc_roles_keep_the_readers_and_writers_distinct():
    from experiments.evidence.choices import roles

    # All free answers track only the identity of the reader. All restricted answers
    # track only the identity of the writer, with the same total own-draft change.
    data = analyze.panels()
    for first, second in statistics.PAIRS:
        for name in (first, second):
            matrix = data[name, "draft"]
            for col, (writer, _) in enumerate(design.conditions(name[:2])):
                for fact in (0, 1):
                    old = fact if name == first else 1 - fact
                    new = fact if writer == first else 1 - fact
                    matrix[:, fact, col, old, new] = 24
    records = roles.derive(data)
    for r in records:
        assert [r[k] for k in ["own", "reading", "writing"]] == {
            "original": [200, 200, 0],
            "restricted": [200, 0, 200],
            "change": [0, -200, 200],
        }[r["interface"]]
