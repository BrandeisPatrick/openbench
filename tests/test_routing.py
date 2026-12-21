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


def test_routing_similarity_matches_direct_loop_and_assay():
    from itertools import product

    import numpy as np
    from experiments.evidence.routing import aggregate as a
    from experiments.evidence.routing import routing_stats as rs

    rng = np.random.default_rng(450)
    texts = ["", " If we ", "0.91", "(55) ok", "First\n•", "ABC"]
    z, *pool = [rng.choice(texts, (2, 3, 2, 4)) for _ in range(4)]
    k, v = a.collapse("A", a.against(z, pool))
    h = a.oracle(pool)
    for i, t, j in product(range(2), range(3), range(3)):
        expected = [
            a.similarity(z[i, t, x, u], pool[j][i, t, x, w])
            for x, u, w in product(range(2), range(4), range(4))
        ]
        np.testing.assert_allclose(k[i, 0, t, j], np.mean(expected, axis=0))
    positive = []
    for i in range(2):

        def direct(t, x, u, w, choices, i=i):
            return np.mean(
                [
                    np.mean(a.similarity(pool[k][i, t, x, u], pool[j][i, t, x, w]))
                    * (3 if j == t else -1.5)
                    for k in choices
                    for j in range(3)
                ]
            )

        positive.append(
            np.mean(
                [
                    [direct(t, x, u, w, [t]), direct(t, x, u, w, range(3))]
                    for t, x, u, w in product(range(3), range(2), range(4), range(4))
                    if u // 2 != w // 2
                ],
                axis=0,
            )
        )
    np.testing.assert_allclose(h, positive, atol=1e-12)
    np.testing.assert_allclose(rs.contrasts(k).mean((1, 2, 3)), v[:, :2].mean(axis=1), atol=1e-14)


def test_output_only_reference_is_paired_over_both_panels():
    from itertools import product

    import numpy as np
    from experiments.evidence.routing import aggregate as a

    rng = np.random.default_rng(736)
    s, b, x = [
        rng.choice(["Orange", "3 cats", "", "5 cats", "xx?", "X\nZ"], (2, 3, 2, 4))
        for _ in range(3)
    ]
    raw = a.project(x, a.reference(s, b))
    K, diagnostics = a.collapse("B", raw)
    trial = [[], [], [], [], []]
    for t, q, h, j, g, m in product(range(3), range(2), range(4), range(3), range(2), range(4)):
        candidate = x[0, t, q, h]
        for c in (0, 1):
            diff = np.array(a.similarity(candidate, s[c, j, g, m])) - a.similarity(
                candidate, b[c, j, g, m]
            )
            np.testing.assert_allclose(raw[0, c, t, q, h, j, g, m], diff, atol=1e-13)
            signed = diff.mean() * (3 if j == t else -1.5)
            trial[q].append(signed)
            if (h // 2) == (m // 2):
                trial[2 + h // 2].append(signed)
            if q != g:
                trial[4].append(signed)
    np.testing.assert_allclose(diagnostics[0], [np.mean(v) for v in trial], atol=1e-12)
    np.testing.assert_allclose(K, raw.mean((3, 4, 6, 7)), atol=1e-12)


def test_perfect_routed_teacher_and_uniform_baseline():
    import numpy as np
    from experiments.evidence.routing import aggregate as a
    from experiments.evidence.routing import routing_stats as rs

    pool = [np.full((48, 3, 2, 4), item, dtype=object) for item in ("x", "\n!", "945")]
    m = pool[0].copy()
    for i in range(3):
        m[:, i] = pool[i][:, i]
    pos = a.oracle(pool)
    s, v = a.collapse("A", a.against(m, pool))
    b, w = a.collapse("A", a.against(pool[1], pool))
    contrast = rs.describe(s - b, v - w)
    assert rs.rule_pass(contrast)
    assert contrast["mean"] == pytest.approx(1)
    assert np.allclose(pos[:, 0], 1) and np.allclose(pos[:, 1], 0)
    assert not rs.rule_pass(rs.describe(b - b, w - w))
    assert not rs.rule_pass({**contrast, "lead": 1e-10})
    assert not rs.rule_pass({**contrast, "draw34": 0})
    assert not rs.rule_pass({**contrast, "first": -1})
    assert not rs.rule_pass({**contrast, "low": 0})
    assert len(rs.SPECS["A"]) == 15 and len(rs.SPECS["B"]) == 22


def test_scenario_bootstrap_refits_discovery_and_preserves_topics():
    import numpy as np
    from experiments.evidence.routing import routing_stats as rs

    p = np.arange(48 * 24).reshape(48, 24) / 1200
    for n in [24, 48]:
        w = rs.weights(n)
        assert np.allclose(w.reshape(10000, 4, -1).sum(-1), 0.25)
    u, v = [
        np.random.default_rng(74100 + n).integers(n // 4, size=(10000, 4, n // 4)) for n in (48, 24)
    ]
    boot = rs.bootstrap(p)
    for i in [0, 1, 101, 512, 9999]:
        ix = (u[i] + np.arange(4)[:, None] * 12).ravel()
        iy = (v[i] + np.arange(4)[:, None] * 6).ravel()
        assert boot[i] == pytest.approx(p[np.ix_(ix, iy)].mean())
    lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
    z = rs.summary(p)
    assert z["low"] == pytest.approx(lo)
    assert z["high"] == pytest.approx(hi)
