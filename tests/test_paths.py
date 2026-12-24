"""Independent scalar and exhaustive checks on the path estimators."""

import itertools
import math

import numpy as np
import pytest
from experiments.paths import data as d
from experiments.paths import geometry as g


def gram(ids):
    return np.equal.outer(ids, ids).astype(float)


def test_unbiased_distances():
    rng = np.random.default_rng(2912)
    vec = rng.normal(size=(12, 7))
    vec /= np.linalg.norm(vec, axis=1)[:, None]
    k = vec @ vec.T
    cells = [range(4 * j, 4 * j + 4) for j in range(3)]

    def mean(x, y):
        return np.mean([k[a, b] for a, b in itertools.product(x, y) if a != b])

    result = [
        mean(x, x) + mean(y, y) - 2 * mean(x, y)
        for x, y in ((cells[0], cells[1]), (cells[1], cells[2]), (cells[0], cells[2]))
    ]
    np.testing.assert_allclose(result, g.distances(k), atol=1e-14)
    assert (g.distances(gram([0, 1] * 3)) < 0).all()


def test_row_permutations_and_ties():
    matrix = np.array([[0.7, 0.2, 0.6], [0.32, 0.68, 0.92], [0.2, 0.7, 0.1]])
    original = g.canonical_det(matrix)
    assert abs(original) > 0.01
    for p in itertools.permutations(range(3)):
        inversions = sum(i > j for i, j in itertools.combinations(p, 2))
        assert g.canonical_det(matrix[list(p)]) == original * (-1) ** inversions
    assert g.canonical_det(matrix[[0, 0, 2]]) == 0
    np.testing.assert_allclose(g.parity(gram([0, 0, 1, 1, 2, 2])), [1, 1, 0])
    np.testing.assert_allclose(g.parity(gram([0, 0, 1, 1, 0, 0])), [0, 0, 1])


def test_router_timing_is_not_identification():
    k = gram([0] * 4 + [1] * 4 + [2] * 4)[None, None, None, None, :, :]
    for p in (0, 1):
        x = g.router(k, p, np.random.default_rng(1))
        a, h, t = g.coordinates(g.distances(x))
        assert (a == 2 * (2 * p - 1)).all() and (h == 0).all() and (t == p).all()
        assert (g.parity(x)[..., 0] == 0).all()
    assert math.isnan(g.coordinates(np.zeros(3))[-1])


def test_evalue_invariance_and_units():
    x = [0.25, 0.75, -0.5, 0.125]
    assert g.evalue([0, 0, 0]) == 1
    assert g.evalue(x) == pytest.approx(g.evalue(x[::-1]))
    with pytest.raises(ValueError):
        g.evalue([0.5, 1.1])
    assert d.digest(d.ROOT / "protocol.md") == d.PLAN_HASH


def test_arbitrary_two_source_menu_has_mean_zero_with_variable_routing():
    # Enumerate all left-side responses with three different routing probabilities,
    # conditioning on arbitrary right-side values. The two sources need not be pure.
    a = np.array([0.61, 0.11, 0.18, 0.10])
    b = np.array([0.07, 0.43, 0.40, 0.10])
    q = [(1 - t) * a + t * b for t in (0.02, 0.47, 0.83)]
    basis = np.array([[1, 0.4, 0.1], [0.3, 0.9, 0.2], [0.1, 0.4, 1], [0.8, 0, 0.5]])
    pts = np.array(list(itertools.product(range(4), repeat=3)))
    mass = np.prod(np.stack([p[pts[:, i]] for i, p in enumerate(q)]), axis=0)
    det = g.canonical_det(basis[pts])
    vals = np.where(np.abs(det) > 1e-10, np.sign(det), 0)
    assert abs(mass @ vals) < 1e-14
    assert abs(mass @ det) < 1e-14
    assert (vals != 0).any()
    # Replacing one component with an arbitrary probability law changes the sign mean
    # by at most the replacement probability.
    qa = q.copy()
    qa[1] = 0.85 * q[1] + 0.15 * np.array([0, 0, 1.0, 0])
    alt = np.prod(np.stack([p[pts[:, i]] for i, p in enumerate(qa)]), axis=0)
    assert abs(alt @ vals) <= 0.15 + 1e-12


def test_nonpositive_turn_for_any_router():
    rng = np.random.default_rng(223)
    p, q = rng.dirichlet([1, 1, 1, 1], size=(2, 120))
    choice = rng.uniform(size=(len(p), 1))
    mid = p + choice * (q - p)
    distances = np.stack([((x - y) ** 2).sum(-1) for x, y in ((p, mid), (mid, q), (p, q))], -1)
    gap, h, t = g.coordinates(distances)
    assert np.all(h <= 1e-10)
    np.testing.assert_allclose(t, choice.ravel(), atol=1e-10)
    np.testing.assert_allclose(gap, (2 * t - 1) * distances[:, 2], atol=1e-12)


def test_inversion_preserves_nominal_threshold():
    assert g.lower_limit([1] * 4) == 0
    assert g.lower_limit([-0.4] * 96) == 0
    a = np.linspace(0.4, 0.7, 96)
    x = g.lower_limit(a)
    assert 0 < x < a.mean()
    assert g.evalue((a - x) / (1 + x)) == pytest.approx(80, abs=1e-8)
    assert g.lower_limit(a, 160) < x


def test_simulation_has_same_signs_as_direct_splits():
    from experiments.paths import simulation as s
    from experiments.paths.analysis import subset_scores

    rng = np.random.default_rng(321)
    vec = rng.normal(size=(5, 8, 3)) ** 2
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
    # Add orthogonal coordinates to avoid singular minors.
    mat = 0.7 * (vec @ vec.swapaxes(1, 2)) + 0.3 * np.eye(8)
    labels = rng.integers(8, size=(20, len(vec), 8))
    grams = g.take(np.broadcast_to(mat, (len(labels), *mat.shape)), labels)
    for k in (3, 4):
        table = s.signs(mat, k)
        assert np.array_equal(s.score(table, labels, k), subset_scores(grams, k)[..., 0])


def test_grade_overlap_matches_excluding_diagonal():
    from experiments.paths.grades import squared

    rng = np.random.default_rng(501)
    for n in (6, 16, 64):
        x, y = rng.integers(2, size=(2, 30, n))
        expected = np.mean(
            [
                ((x[:, i] - y[:, i]) * (x[:, j] - y[:, j]))
                for i in range(n)
                for j in range(n)
                if i != j
            ],
            axis=0,
        )
        actual = squared(x.sum(1), y.sum(1), (x * y).sum(1), n)
        np.testing.assert_allclose(expected, actual[:, 1], atol=1e-12)
    with pytest.raises(ValueError):
        squared(np.array([2]), np.array([4]), np.array([3]), 6)


def test_branch_signs_match_unbiased_scalar_classification():
    from experiments.paths import branches as b

    rng = np.random.default_rng(201)
    y = rng.integers(2, size=(5, 3, 11, 6)).astype(float)
    vals = b.correctness(y)
    for size, code in np.ndindex(3, 9):

        def score(j, code=code, size=size):
            x = y[:, size, code, :]
            u = y[:, j, 9, :]
            v = y[:, j, 10, :]
            return np.mean(
                [
                    (x[:, lhs] - u[:, lhs]) * (x[:, r] - u[:, r])
                    - (x[:, lhs] - v[:, lhs]) * (x[:, r] - v[:, r])
                    for lhs, r in itertools.permutations(range(6), 2)
                ],
                axis=0,
            )

        np.testing.assert_allclose(vals[:, 1, 0, size, code], score(size), atol=1e-12)
        other = np.mean([score(j) for j in range(3) if j != size], axis=0)
        np.testing.assert_allclose(vals[:, 1, 1, size, code], other, atol=1e-12)


def test_all_public_paths():
    import csv
    import io

    from experiments.paths.analysis import tables

    reports = tables()

    def rows(key):
        return list(csv.DictReader(io.StringIO(reports[key + ".csv"].decode())))

    paths = [r for r in rows("timing") if r["group"] in d.SIZES and r["view"] == "original"]
    assert len(paths) == 27
    for panel, expected in [("initial", 9), ("flipped", 9), ("repeat", 8)]:
        current = [r for r in paths if r["panel"] == panel]
        assert sum((float(r["gap"]) < 0) == (r["path"] == "merge") for r in current) == expected
    assert (
        sum(float(r["low"]) <= 0 <= float(r["high"]) for r in paths if r["panel"] == "initial") == 1
    )
    sources = [
        r
        for r in rows("sources")
        if r["test"] == "four" and r["view"] == "original" and r["panel"] != "alternate"
    ]
    assert len(sources) == 4
    for row in sources:
        assert float(row["batch_e"]) < 80 <= float(row["e_value"])
        assert float(row["lower_tv"]) == pytest.approx(float(row["lower_exception"]) / 2, abs=1e-8)
    assert reports == {name: (d.OUT / name).read_bytes() for name in reports}
