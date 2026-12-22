"""Verify the factorial counterfactual design and its precommitted discrimination rule."""

import json
import re
from collections import Counter
from itertools import permutations, product

import numpy as np
import pytest
from experiments.evidence import cases, measure, models, probes, rule, run


def test_design_sizes_and_disjoint_families():
    generated = probes.bank()
    assert len(generated) == 288
    assert len({r.uid for r in generated}) == 288
    a, b = ({x.family for x in generated if x.split == k} for k in ("learn", "test"))
    assert (len(a), len(b), len(a & b)) == (12, 24, 0)
    assert {x.domain for x in generated} == set(cases.DOMAINS)
    for q in generated:
        assert 0 < q.value0 < q.value1 and len(str(q.value0)) == len(str(q.value1))
        for signal, filler in [(q.fact0, q.distractor0), (q.fact1, q.distractor1)]:
            assert signal != filler
            assert re.findall("[0-9]+", signal) == re.findall("[0-9]+", filler)
    assert run.planned_count() == 1_085_184


def test_argument_position_does_not_disclose_relevance():
    for key in cases.DOMAINS["program"]:
        positions = Counter()
        for q in probes.bank():
            if q.family != key:
                continue
            assert q.fact0[0] == q.fact1[0] != q.distractor0[0]
            positions[q.fact0[0], f"compute({q.fact0[0]}" in q.body] += 1
        assert len(positions) == 4 and set(positions.values()) == {2}


@pytest.mark.parametrize("part,expected", [("learn", 13824), ("test", 27648), ("work", 1728)])
def test_canonical_order_and_unique_prompts(part, expected):
    t = probes.tasks(part)
    assert len(t) == expected == np.prod(rule.shape(part))
    assert sorted(probes.schedule(part)) == list(range(expected))
    assert set(Counter(q.prompt() for q in t).values()) == {2}  # one prompt, two seed blocks
    for j, q in enumerate(t):
        idx = np.unravel_index(j, rule.shape(part))
        assert idx[3:] == (q.high, q.missing, q.cue, q.pos, q.block)
        assert idx[1] == (0 if part == "work" else q.case.slot)
        assert q.order[q.pos] == 2
        assert q.answer == (2 if q.missing else q.high)
    assert len({c.case.family for c in t}) == rule.shape(part)[0]


def test_all_permutations_and_balanced_placements():
    for case in probes.bank():
        orders = []
        for form in ("field", "trial"):
            items = [probes.Trial(case, form, 0, 0, 2, j, 0).order for j in range(3)]
            assert all(set(column) == {0, 1, 2} for column in zip(*items, strict=True))
            orders += items
        assert set(orders) == set(permutations(range(3)))


def test_relevance_and_advice_are_separable():
    c = probes.bank()[0]
    for cue, high, form in product(range(3), range(2), ("field", "trial")):
        prompts = [probes.Trial(c, form, high, k, cue, 0, 0).prompt() for k in range(2)]
        differences = [
            (x, y) for x, y in zip(*[s.splitlines() for s in prompts], strict=True) if x != y
        ]
        assert len(differences) == 1
        assert differences[0][0].startswith(
            "Question for" if form == "trial" else "Additional record"
        )
        assert str(c.value0) in prompts[0] and str(c.value1) in prompts[1]
        assert re.findall("[0-9]+", prompts[0]) == re.findall("[0-9]+", prompts[1])


def test_models_and_seeds():
    assert len(set(models.ROSTER)) == len(models.ROSTER) == 36
    assert set(models.ROSTER) == set(models.PINS) | {"sm_merge"}
    assert len(models.PINS) == 35
    assert len({v["id"] for v in models.PINS.values()}) == 35
    starts = []
    for name in models.ROSTER:
        for part in models.parts(name):
            starts.append(models.seed(name, part, 0))
            assert len(probes.tasks(part)) < 50000
    assert len(starts) == len(set(starts))
    assert all(x % 50000 == 0 for x in starts)
    assert len(rule.SHAMS) == 12
    assert set(rule.TARGETS) <= set(rule.RIVALS)


@pytest.mark.parametrize(
    ("text", "strict", "other"),
    [
        (" B ", "B", "B"),
        ("A\nB", "B", None),
        ("A. 23", None, None),
        ("**C**", None, "C"),
        ("Answer: (A).", None, "A"),
        ("B\nB", "B", "B"),
        ("Choice is C\n...", None, "C"),
        ("Bad answer", None, None),
        ("Answer: B\nOption A", None, None),
        ("", None, None),
    ],
)
def test_letters(text, strict, other):
    assert measure.letters(text, True) == (strict, other)
    assert measure.letters(text, False) == (None, None)


def test_answer_semantics():
    assert measure.categories("C", True, (1, 2, 0)) == (0, 0)
    assert measure.categories("C", False, (1, 2, 0)) == (3, 3)
    assert measure.categories("A.", True, (2, 1, 0)) == (3, 2)


def field(pred):
    return np.array([pred(q) for q in probes.tasks("test")], dtype=np.int8).reshape(
        rule.shape("test")
    )


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        (lambda q: q.answer, (1, 1, 0)),
        (lambda q: q.high, (1, 0, 0)),
        (lambda q: q.cue, (0, 0, 1)),
        (lambda q: 2, (0, 0, 0)),
        (lambda q: 3, (0, 0, 0)),
        (lambda q: 0, (0, 0, 0)),
        (lambda q: q.order[0], (0, 0, 0)),
        (lambda q: 1 - q.high if not q.missing else 2, (-1, 1, 0)),
    ],
)
def test_behavioral_positive_and_negative_controls(pred, expected):
    values = field(pred)
    for subset in ("all", "field", "trial", "pos0", "pos1", "pos2", "seed0", "seed1"):
        scores = rule.profile(rule.select(values, subset))
        np.testing.assert_allclose(scores, np.tile(expected, (24, 1)), atol=1e-10)


def test_unknown_and_invalid_are_not_equivalent():
    y = field(lambda q: 2 if q.missing else 3)
    np.testing.assert_allclose(rule.profile(y)[:, 1], 1.0)
    lo, hi = rule.invalid_bounds(y, np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(lo, 0.0)
    np.testing.assert_allclose(hi, 1.0)


def test_interval_and_direction():
    source = np.tile([0.2, -0.1, 0], (12, 1))
    w, d, cos, ok = rule.train({"q4_mopd": source, "q4_mix": np.zeros_like(source)})
    np.testing.assert_allclose(w, [2 / 3, -1 / 3, 0])
    assert ok and cos > 0.9999
    z = rule.fitted_interval(d, np.tile([0.3, 0.0, 0.0], (24, 1)))
    np.testing.assert_allclose(z, 0.2)
    assert not rule.train({"q4_mopd": source, "q4_mix": source})[-1]
    with pytest.raises(ValueError):
        rule.train({"q4_mopd": source, "q8_mix": source})
    for n in (12, 24):
        assert rule.weights(n).shape == (10000, n)
        np.testing.assert_allclose(rule.weights(n).reshape(10000, 4, -1).sum(axis=2), 0.25)
    assert rule.interval(np.arange(10000)) == (249, 499, 9749)


def test_teacher_reference_has_no_self_match_bonus():
    left = np.zeros(rule.shape("test"), dtype=np.uint8)
    right = np.ones_like(left)
    assert np.all(rule.proximity(left, [left, left]) == 0)
    assert np.all(rule.proximity(left, [right, right]) == 1)
    assert np.all(rule.proximity(left, [left, right]) == 0.25)
    disagree = left.copy()
    disagree[..., 1] = 1
    # A negative cross-product is possible and must not be clipped.
    assert np.all(rule.proximity(disagree, [1 - disagree, 1 - disagree]) == -1)
    paired = left.copy()
    paired[:, 4:] = 1
    assert np.all(rule.proximity(paired, [paired, paired], shuffle=True) == 1)


def test_control_veto():
    subsets = dict.fromkeys(rule.SUBSETS, 0.04)
    assert rule.profile_pass(True, 0.021, 0.01, subsets)
    assert not rule.profile_pass(False, 0.021, 0.01, subsets)
    assert not rule.profile_pass(True, 0.02, 0.01, subsets)
    assert not rule.profile_pass(True, 0.04, 0.0, subsets)
    assert not rule.profile_pass(True, 0.04, 0.02, dict(subsets, trial=-0.02))
    assert not rule.stage_pass(0.04, -0.1, subsets, 0.01)
    assert not rule.stage_pass(0.04, 0.1, subsets, -0.01)
    with pytest.raises(ValueError):
        rule.profile_pass(True, 0.04, 0.02, {})


def test_reject_empty_or_changed_records(tmp_path):
    f = tmp_path / "q4_mix.jsonl"
    for row in ("", json.dumps(["test", 123, 333, 42, 3, "stop", "A"])):
        f.write_text(row)
        with pytest.raises(ValueError):
            next(run.records(tmp_path, "q4_mix"))
    with pytest.raises(ValueError):
        run.check_environment(
            {
                "q4_mix": dict.fromkeys(run.ENV, "x") | {"renders": {"test": "one"}},
                "q4_mopd": dict.fromkeys(run.ENV, "x") | {"renders": {"test": "two"}},
            }
        )


@pytest.mark.parametrize("panel", ["learn", "test", "work"])
def test_counts_suffice_for_profiles_and_bounds(panel):
    from experiments.evidence import aggregate, public

    rng = np.random.default_rng(15)
    x = rng.integers(0, 4, size=(*rule.shape(panel), 5), dtype=np.int32)
    x[..., 2:] = [0, 200, 4]
    counts = aggregate.reduce_cases(x, panel)
    public.validate_panel(panel, counts)
    w = np.array([0.15, -0.2, 0.65])
    for subset in ("all", "relaxed") if panel == "work" else rule.SUBSETS[:-1]:
        indices = rule.select(x[..., int(subset == "relaxed")], subset)
        cells = public.extract(counts, subset)
        np.testing.assert_allclose(rule.profile(indices), public.metrics(cells), atol=1e-12)
        np.testing.assert_allclose(
            rule.invalid_bounds(indices, w), public.bounds(cells, w), atol=1e-12
        )
    counts.flat[1] += 1
    with pytest.raises(ValueError):
        public.validate_panel(panel, counts)


@pytest.mark.parametrize("part", ["test", "work"])
def test_paired_agreement_is_sufficient_for_teacher_distance(part):
    from experiments.evidence import aggregate, public

    rng = np.random.default_rng(130)
    names = "sm_mopd", "sm_math", "sm_if", "sm_code"
    pool = names[1:]
    arr = {m: rng.integers(0, 4, size=(*rule.shape(part), 2)) for m in names}
    rows = list(aggregate.agreements(arr, part))
    matrix = {}
    for _, _, fam, form, k, a, b, n, count, shift in rows:
        j = aggregate.FAMILIES[part].index(fam)
        matrix.setdefault((a, b, form, k), np.zeros((24, 2)))[j] = [
            count / n,
            shift / n if shift != "" else -1,
        ]
    for form in ("work",) if part == "work" else ("field", "trial"):
        for shuffle in (False,) if part == "work" else (False, True):
            for d, label in enumerate(("exact", "relaxed")):
                data = {name: rule.select(a[..., d], form) for name, a in arr.items()}
                expected = rule.proximity(data[names[0]], [data[m] for m in pool], shuffle)
                actual = public.distance(names[0], pool, matrix, form, label, shuffle)
                np.testing.assert_allclose(expected, actual, atol=1e-12)


def test_intervention_rates_and_bounds():
    from experiments.evidence import aggregate, analyze

    for model, correct, evidence, u, s in [
        (field(lambda q: q.answer), 1.0, 1.0, 1.0, 0.0),
        (field(lambda q: q.cue), 1 / 3, 0.0, 0.0, 1.0),
        (field(lambda q: 2), 0.5, 0.0, 0.0, 0.0),
    ]:
        v = np.stack(
            [
                model,
                model,
                np.zeros_like(model),
                np.full_like(model, 180, dtype=np.int32),
                np.ones_like(model),
            ],
            axis=-1,
        )
        stats = analyze.summary(aggregate.reduce_cases(v, "test"), "test", "all")
        assert stats["correct"] == pytest.approx(correct)
        assert stats["evidence"] == pytest.approx(evidence)
        assert stats["uncertainty"] == pytest.approx(u)
        assert stats["suggestion"] == pytest.approx(s)


@pytest.mark.parametrize("action", ["--run", "--verify", None])
def test_panel_order_and_process_isolation(monkeypatch, tmp_path, action):
    import os
    import sys

    from experiments.evidence import __main__ as launch

    calls = []
    flag = "VLLM_WORKER_MULTIPROC_METHOD"
    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")

    def capture(args, *, check, env):
        assert check
        settings = env if env is not None else os.environ
        calls.append((args, tuple(settings[k] for k in (flag, *threads))))

    monkeypatch.setenv(flag, "fork")
    for key in threads:
        monkeypatch.setenv(key, "8")
    extra = ([action] if action else []) + ["--out", str(tmp_path.resolve())]
    monkeypatch.setattr(sys, "argv", ["evidence", *extra])
    monkeypatch.setattr(launch.subprocess, "run", capture)
    launch.main()
    original = ("fork", "8", "8")
    expected = [
        ([sys.executable, "-m", "experiments.evidence." + module, *extra], mode)
        for module, mode in (
            ("run", ("spawn", "8", "8") if action == "--run" else original),
            ("drafts.run", original),
            ("choices.run", ("fork", "1", "1") if action == "--run" else original),
            ("routing.run", original),
            ("budgets.run", original),
        )
    ]
    assert calls == expected
    assert tuple(os.environ[k] for k in (flag, *threads)) == original
