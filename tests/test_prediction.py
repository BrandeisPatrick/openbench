"""Checks for frozen held-out predictors, label constraints and alternative explanations."""

import csv
import io
from itertools import permutations, product

import numpy as np
import pytest
from experiments.evidence.routing import features
from experiments.paths import alternate, assignment, crossfit, fit, pretraining, robustness
from experiments.paths import classification as clf
from experiments.paths import data as d
from experiments.paths import predictors as p


@pytest.mark.parametrize("k", [3, 4])
def test_sparse_prediction_matches_direct_dual(k):
    x = np.asarray([f"item {i}: {' !' * (i % 7)} {chr(65 + i % 5)}" for i in range(k * 20)])
    x = x.reshape(10, k, 2)
    v = np.array(["", "item 122!", "Work", "new title 6", "item 7:  C", x[4, 1, 0]])

    def similarities(left, right):
        return np.array(
            [
                [
                    sum(
                        features.dot(a, b)
                        for a, b in zip(features.features(s), features.features(t), strict=True)
                    )
                    / 3
                    for t in right
                ]
                for s in left
            ]
        )

    y = np.eye(k)[np.indices(x.shape)[1].ravel()]
    direct = similarities(v, x.ravel()) @ np.linalg.solve(
        similarities(x.ravel(), x.ravel()) + np.eye(x.size), y
    )
    actual = fit.predict([fit.fit(x)], v)[:, 0]
    np.testing.assert_allclose(actual, direct, atol=1e-12, rtol=0)


def test_balanced_is_invariant_to_a_shared_reference():
    w = np.array([[4, 0, 1, 2], [1, 3, 0, 2], [0, 1, 3, 2], [0, 0, 0, 2]])
    offset = np.array([8, 0, 0, 0])
    assert clf.assign(w) == clf.assign(w + offset) == (4, "0|1|2|3")
    assert np.trace(clf.vote(w + offset)) == 1
    assert clf.assign(np.zeros_like(w))[0] == 1
    assert np.trace(clf.vote(np.zeros_like(w))) == 1


def test_held_out_questions_are_balanced():
    from experiments.shift import design

    assignments = crossfit.folds()
    for i, a, b, h in np.ndindex(4, 2, 2, 2):
        assert (
            sum(
                j // 24 == i and x[:2] == (a, 2 + b) and assignments[j] == h
                for j, x in enumerate(design.layout())
            )
            == 3
        )
    assert p.OLDER["wu4"] == "q4"
    assert not set(p.OLDER).intersection(d.SIZES)


def test_accuracy_limit_and_collision_identity():
    rng = np.random.default_rng(341)
    for s in (1, 2, 3):
        # Even an optimal mapping of each label to its best source has this ceiling.
        x = rng.dirichlet(np.ones(4), size=(100, s))
        assert np.all(x.max(1).sum(-1) <= s + 1e-12)
    base = np.eye(4, dtype=int)[:, None, :] * np.ones((4, 2, 4), int) * 10**8
    for k in (3, 4):
        assert clf.orientations(base, k) == 1
        assert clf.orientations(base[[0, 0, 1, 1]], k) == 0
    for order in permutations(range(4)):
        z = base[list(order)]
        sign = (-1) ** sum(order[i] > order[j] for i in range(4) for j in range(i + 1, 4))
        assert clf.orientations(z, 4) == sign
    z = np.array([base[[2, 0, 1, 3]], base])
    z[0, :, 1] = base[:, 0]
    calc = clf.orientations(z, 4)[0]
    raw = []
    for b in product((0, 1), repeat=4):
        q = z[0, np.arange(4), b].astype(float) / 1e8
        raw.append(np.sign(np.linalg.det(q)))
    assert calc == np.mean(raw)


def test_rate_inversion():
    x = np.linspace(0.6, 0.95, 96)
    b = clf.accuracy_lower(x, 280)
    assert 0 < b < x.mean()
    assert clf.accuracy_e(x, b) == pytest.approx(280)
    assert clf.accuracy_lower(x, 120) > b
    assert clf.accuracy_lower(np.zeros(5)) == 0
    with pytest.raises(ValueError):
        clf.accuracy_e(np.array([-0.1, 1.0]), 0.5)
    with pytest.raises(ValueError):
        clf.accuracy_lower(x, 1)


def test_pretraining_windows_are_equispaced():
    rows = list(pretraining.cases(d.OUT))
    assert len(rows) == 16 * 2 * 3 * 3
    for _, _, _, start, middle, end, *measures in rows:
        assert end - start == 120000 and middle - start in (40000, 60000, 80000)
        m = list(map(float, measures))
        assert m[3] == pytest.approx(m[0] - m[1], abs=1.6e-8)
    assert len(tuple(pretraining.controls())) == 18
    x = np.arange(6) / 6
    assert pretraining.profile(x, 2 * x, 3 * x)[3] == pytest.approx(0)


def test_probabilities_and_tie_correction():
    z = np.full((48, 3, 2, 3, 4, 3), 1 / 3)
    scores = list(alternate.reduce(("example",), z))
    assert len(scores) == 48 * 3
    assert all(row[3] == 24 * 4 for row in scores)
    assert len(set(alternate.design())) == len(list(alternate.design()))
    assert len(list(robustness.read(d.OUT))) == len(set(alternate.design()))


def test_robust_assignment_uses_best_wrong_permutation():
    weights = assignment.weights(48)
    for i in range(8):
        assert np.allclose(weights[:, 6 * i : 6 * i + 6].sum(1), 1 / 8)
    z = np.array([[5, 1, 2], [0, 7, 5], [0, 6, 8]])
    counts = np.ones((24, 3))
    records = list(
        assignment.summarize(("check", "all", "a"), counts, 1, np.tile(z, (24, 1, 1)) * 10**8)
    )
    row = records[0]
    assert float(row[-6]) == pytest.approx(4 / 3)
    assert row[-2:] == (1, "1.00000000")


def test_supervised_outputs_and_reference_denominators():
    for calc in (clf, pretraining, assignment, robustness):
        for name, blob in calc.tables(d.OUT).items():
            assert blob == (d.OUT / name).read_bytes()
            it = csv.reader(io.StringIO(blob.decode("ascii")))
            n = len(next(it))
            assert all(len(row) == n for row in it)
    rows = list(csv.DictReader((d.OUT / "classification.csv").read_text().splitlines()))
    pooled = [
        r
        for r in rows
        if r["scope"] == "all"
        and r["centering"] == "raw"
        and r["labels"] == "4"
        and r["split"] == "assigned"
        and r["reference"] == "other"
    ]
    assert sum(int(x["calls"]) for x in pooled) == 13824
    assert sum(float(x["correct"]) for x in pooled) == 3
    assert sum(float(x["assignment_credit"]) for x in pooled) == 8
    assert clf.FAMILY == 45


def test_column_offsets_and_ambiguity():
    from experiments.paths import cohort as q

    x = np.eye(4, dtype=int) + np.array([0, 0, 5, 0])
    assert q.independent(x) == 1
    assert q.independent(4 * x - x.sum(0)) == 4
    assert q.assign(x) == (4, 2)
    assert q.assign(np.zeros((4, 4))) == (1, 0)
    for n in (48, 96):
        draws = q.repeated(n)
        assert np.all(draws.sum(1) == n)
        if n == 96:
            for t, b in np.ndindex(4, 2):
                assert np.all(
                    draws[:, (np.arange(n) // 24 == t) & (crossfit.folds() == b)].sum(1) == 12
                )
        last = np.zeros((q.TRIALS, n))
        for k, z in q.budgets(n).items():
            assert np.all(z.sum(1) == k) and z.max() == 1 and np.all(last <= z)
            last = z


def test_streamed_extreme_percentiles():
    from experiments.paths import cohort as q
    from experiments.paths.statistics import resample

    rng = np.random.default_rng(240)
    x = rng.normal(size=(48, 3))
    for tests in (1, 45):
        alpha = 0.025 / tests
        truth = np.quantile(resample(x)[1:], [alpha, 1 - alpha], axis=0)
        got = q.precise(x, d.SEED + 48, d.BOOT, tests)
        np.testing.assert_allclose(got, truth, rtol=1e-12, atol=1e-12)


def test_confirm_calibration_counts():
    from experiments.paths import cohort as q

    z = p.read()
    rows = [
        q.evaluate(x, ref)[0]
        for key, x, ref in q.scores(z, d.OUT)
        if key[0] == "shared" and key[2] == "other"
    ]
    assert [sum(float(x[j]) for x in rows) for j in (3, 4, 5)] == [3, 7, 8]
    assert len(tuple(q.distance_rows(d.OUT, 0.5))) == 5


def test_single_reply_sign_by_permutation_and_scaling():
    from experiments.paths import single_draw as sd

    y = np.eye(4, dtype=np.int64) * 10**8
    assert sd.signs(y) == 1
    assert sd.signs(y[[2, 1, 0, 3]]) == -1
    assert sd.signs(y[[0, 0, 1, 3]]) == 0
    assert sd.signs(y // 10000) == 0
    assert sd.signs(y // 100) == 1
    # Enumerate all mixture choices. Independent row selection scales by det(M).
    m = np.array([[0.9, 0.1, 0, 0], [0.2, 0.5, 0.2, 0.1], [0, 0.3, 0.6, 0.1], [0.1, 0.1, 0.2, 0.6]])
    picks = np.array(list(product(range(4), repeat=4)))
    probabilities = m[np.arange(4), picks].prod(-1)
    assert probabilities.sum() == pytest.approx(1)
    assert sd.signs(y[picks]) @ probabilities == pytest.approx(np.linalg.det(m))


def test_frozen_model_calls_and_refit():
    from experiments.paths import refit
    from experiments.paths import single_draw as sd

    z = sd.read()
    assert z.shape == (4, 48, 2, 4, 8)
    predicted = z[..., :4].argmax(-1)
    actual = (predicted == np.arange(4)).sum((1, 2, 3))
    assert actual.tolist() == [309, 108, 309, 108]
    assert ((predicted[:2] != predicted[2:]).sum((1, 2, 3))).tolist() == [41, 20]
    both = refit.split()
    assert (both == 0).sum() == 24
    assert np.all(both.reshape(4, -1).sum(1) == 6)
    for engine, block in refit.read(d.OUT):
        assert block.shape == (4, 48, 2, 4, 4)
        if engine == ("full", "first"):
            assert (refit.rates(block)[1::2] * 8).sum(1).tolist() == [315, 308]
    for module in (refit, sd):
        for f, result in module.tables().items():
            assert result == (d.OUT / f).read_bytes()
    parts = list(sd.contrasts(z[..., 4:]))
    assert len(parts) == 44
    assert sum(a[0] == "prompt" for a, _ in parts) == 8
    assert sum(a[0] == "cap" for a, _ in parts) == 8
    assert sum(a[0] == "release" for a, _ in parts) == 12
