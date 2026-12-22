"""The replication panel, exact request alignment, scores, controls and decisions."""

import json
from itertools import product

import numpy as np
import pytest
from experiments.evidence.routing import design as original
from experiments.evidence.routing import features
from experiments.replication import aggregate as ag
from experiments.replication import analysis as stats
from experiments.replication import design as d
from experiments.replication import run


def test_complete_task_schedule():
    assert d.count() == 172800 and len(set(d.MEMBERS)) == 30
    assert len(set(p["revision"] for p in d.PINS.values())) == 24
    assert d.prompts("repeat") == original.prompts("test")
    assert len(set(d.situations())) == 96
    seeds = set()
    for part in d.PANELS:
        rows = d.prompts(part)
        assert set(d.order(part)) == set(range(len(rows)))
        assert 4 * len({r[-1] for r in rows}) == len(rows)
        assert len(rows) == d.N[part] * 3 * d.FORMS[part] * 4
        seeds.update(d.seed(m, part, i) for m in d.MEMBERS for i in d.order(part))
    assert len(seeds) == d.count()
    assert min(seeds) > 110_100_000


def test_new_prompt_placement_and_roles_are_crossed():
    items = d.prompts("new")
    for step, (i, t, u, b, text) in enumerate(items):
        assert step == i * 48 + t * 16 + u * 4 + b
        instruction = d.INSTRUCTIONS[u // 2][t]
        assert text.count(d.situations()[i]) == text.count(instruction) == 1
        assert text.startswith(instruction) == (u % 2 == 0)
        assert text.endswith(instruction) == (u % 2 == 1)
        assert items[step ^ 4][-1] == "\n\n".join(reversed(text.split("\n\n")))


def test_identity_and_duplicate_weight_safeguards():
    assert len({tuple(d.identity(m)) for m in d.MEMBERS}) == 30
    names = list(d.MEMBERS)
    info = {k: "ok" for k in (*d.core.ENV, "tokenizers")}
    info.update(renders=d.INPUT_IDS, weights={"z": "x"})
    run.consistent({names[0]: info})
    with pytest.raises(ValueError, match="Duplicate"):
        run.consistent({m: info for m in names})


def test_scheduled_records_look_for_missing_rows(tmp_path):
    m = d.MEMBERS[0]
    src = run.record_path(tmp_path, m)
    i = d.order("new")[0]
    line = ["new", i, d.seed(m, "new", i), 84, 64, "length", "A"]
    for part in (line, [*line[:2], 1, *line[3:]]):
        src.write_text(json.dumps(part) + "\n")
        with pytest.raises(ValueError, match="seed"):
            list(run.records(tmp_path, m))
    src.write_text(json.dumps([*line[:4], 63, *line[5:]]) + "\n")
    with pytest.raises(ValueError, match="truncation"):
        list(run.records(tmp_path, m))


def test_reject_wrong_render_and_stale_versions():
    class Wrong:
        def apply_chat_template(self, *args, **kwargs):
            return "<think>"

    with pytest.raises(ValueError, match="non-thinking"):
        run.render(Wrong(), "new")
    with pytest.raises(ValueError):
        run.meta("q2_base", {"model": "wrong"})


def test_disjoint_diagnostic_halves():
    tags = ["aaa", "bbb", "ccc"]
    distinct = [ag.means([s] * 4) for s in tags]
    identical = [distinct[0]] * 3
    for i in range(3):
        assigned, uniform = ag.assay(distinct, i)
        assert assigned > uniform
        q, w = ag.assay(identical, i)
        assert q == pytest.approx(w)
    unrelated = [ag.means([s, s, "common", "common"]) for s in tags]
    a, b = ag.assay(unrelated, 2)
    assert a - b == pytest.approx(0)


def test_independent_exhaustive_opening_pairs():
    z = ["ONE 1.", "Two=93.", "form!", " III "]
    source = {
        g: [[f"Task {g} {j} end {chr(65 + r)}" for r in range(4)] for j in range(3)]
        for g in d.SIZES
    }
    roster = {g: [ag.means(row) for row in group] for g, group in source.items()}

    def sim(a, b):
        return [
            features.dot(u, v)
            for u, v in zip(features.features(a), features.features(b), strict=True)
        ]

    raw = np.array(ag.similarity(z, roster, "q4", 2))
    index = 0
    for g in d.SIZES:
        for teacher in source[g]:
            assert np.allclose(
                raw[index : index + 3], np.mean([sim(x, y) for x, y in product(z, teacher)], axis=0)
            )
            index += 3
    expected_self = np.mean([sim(z[i], z[j]) for i in range(4) for j in range(4) if i != j])
    assert raw[27] == pytest.approx(expected_self)
    for k, sl in enumerate([slice(2), slice(2, None)]):
        q = [np.mean([sim(x, y) for x, y in product(z[sl], t[sl])]) for t in source["q4"]]
        assert raw[28 + k] == pytest.approx(q[2] - (q[0] + q[1]) / 2)


def test_relative_score_can_be_high_without_action_interaction():
    x = np.zeros((48, 2, 3, 30))
    x[:, :, :, 6:9] = 1
    val = stats.stats_by_task(x, "q2")
    assert np.allclose(val[..., 0], 100)
    assert np.allclose(val[..., 1:4], 0)
    assert np.allclose(val[..., 13], 100)
    assert np.allclose(val[..., 14:], 0)
    x[:, :, :2, 6:9] = 0
    val = stats.stats_by_task(x, "q2")
    assert np.allclose(val[..., 1], 100)
    assert np.allclose(val[..., 2], 100 / 3)
    x[:, :, 2, 27] = 0.4
    val = stats.stats_by_task(x, "q2")
    assert np.allclose(val[..., 3], 40)


def test_bootstrap_ranks_and_strata():
    assert stats.bounds(np.arange(20000, 0, -1)).tolist() == [500, 19500, 125, 19875]
    for n in [48, 96]:
        w = stats.weights(n)
        assert w.shape == (20000, n)
        assert np.allclose(w.reshape(20000, 4, -1).sum(-1), 0.25)
    with pytest.raises(ValueError):
        stats.weights(72)


def test_mean_effect_does_not_override_stability():
    x = np.ones((96, 4, len(stats.NAMES)))
    v = stats.summarize(x, True)
    assert stats.gate(v, [1, 1, 1], True)
    for field in ["primary_low", "form0", "form1", "form2", "form3", "block0", "block1"]:
        assert not stats.gate({**v, field: 0}, [1, 1, 1], True)
    assert not stats.gate(v, [2, 1, -1], True)
    assert not stats.gate(v, [1, 1, 1], False)
    x[:, 1, 0] = -1
    v = stats.summarize(x, True)
    assert v["primary_low"] > 0 and v["placement"] == 1 and v["title"] == 0
    assert not stats.gate(v, [1, 1, 1], True)


def test_every_student_and_each_type_of_merge_is_compared():
    assert set(stats.PRIMARY) == {"base", "mean", "sum", "norm80"}
    assert len(set(stats.COMPARISONS)) == 19
    assert all((m, n) in stats.COMPARISONS for m in d.STUDENTS for n in d.BASELINES)


def test_corrupt_table_invalid():
    reader = iter([ag.HEADER, ["new", "q2_base", 0, 0, "math", *["0"] * 29, "nan"]])
    with pytest.raises(ValueError, match="Invalid statistic"):
        stats.read_table(reader, ag.HEADER, ["q2_base"], 30)


def test_assembly_arithmetic_when_torch_is_available():
    torch = pytest.importorskip("torch")
    from experiments.replication import models

    def bf(vals):
        return torch.tensor(vals, dtype=torch.bfloat16)

    parent = bf([1, 2])
    three = [bf([2, 1]), bf([3, 6]), bf([4, -1])]
    assert torch.equal(models.merge_tensor(parent, three, "mean"), bf([3, 2]))
    assert torch.equal(models.merge_tensor(parent, three, "sum"), bf([7, 2]))
    with pytest.raises(ValueError):
        models.merge_tensor(parent, three[:2], "sum")
    with pytest.raises(ValueError):
        models.merge_tensor(parent, [bf([np.nan, 2]), *three[:2]], "mean")
