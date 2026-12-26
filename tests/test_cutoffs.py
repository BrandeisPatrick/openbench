"""Check strict, tied, abstaining and out-of-menu decisions independently."""

import csv
from fractions import Fraction
from itertools import combinations, pairwise, product

import numpy as np
import pytest
from experiments.cutoffs import geometry as g
from experiments.cutoffs import graders, opus, panel
from experiments.cutoffs.__main__ import OUT


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_two_tails_never_split_ties():
    assert len(list(g.tail_rules([5, 5, 6], [0, -1, 1]))) == 6
    assert len(list(g.tail_rules([5, 5, 5], [0, -1, 1]))) == 3
    for labels in product((-1, 0, 1), repeat=4):
        seq = list(g.tail_rules([7, 1, 3, 5], labels))
        assert len(seq) == 15
        order = [labels[j] for j in [1, 2, 3, 0]]
        for left, right, correct, wrong, outside, unassigned in seq:
            result = [-1] * left + [0] * unassigned + [1] * right
            assert correct == sum(a == b and b != 0 for a, b in zip(result, order, strict=True))
            assert wrong == sum(a * b == -1 for a, b in zip(result, order, strict=True))
            assert outside == sum(v != 0 and y == 0 for v, y in zip(result, order, strict=True))


def test_adapted_weights_and_zero_margins():
    assert g.best_mix([[1, 0, 0], [0, 0, 0], [0, -1, 0]], [1, 0, -1]) == 2
    assert g.best_mix([[1, 0, 0], [0, 0, 0], [1, 0, 0]], [1, 0, -1]) == 0
    assert g.best_mix([[1, -1, 0], [-1, 1, 0], [0, 0, 0]], [1, 1, 0]) == 1
    with pytest.raises(ValueError):
        g.best_mix([[1, 1, 1], [0, 0, 0]], [1, -1])
    # A strictly feasible sliver between nearly coincident slopes.
    big = 10**30
    assert g.best_mix([[1, -big, 0], [-1, big + 1, 0], [0, 0, 0]], [1, 1, 0]) == 2


def test_witness_signs():
    assert g.determinant([[0, 3, 0], [1, 2, 0], [1, 2, 5]]) == -15
    assert g.witness([(1, 1)], [(0, 0), (0, 3), (3, 0)]) == (3, -1, -1, -1)
    with pytest.raises(ValueError):
        g.witness([(5,)], [(0,), (2,)])


def test_exact_equal_weight_minima():
    rows = read("cuts")
    assert len(rows) == 462
    for direction, minimum in [("1", 4), ("-1", 1)]:
        choices = [r for r in rows if r["orientation"] == direction and int(r["correct"]) > 0]
        assert min(int(r["false"]) for r in choices) == minimum
    original = [r for r in rows if r["orientation"] == "1"]
    assert max(int(r["correct"]) for r in original) == 6
    assert sum(int(r["correct"]) >= 1 and int(r["false"]) == 0 for r in original) == 0


def test_exact_mixture_certificate():
    z, x = panel.panel()
    data = x.sum((0, 2, 4)).T
    assert g.best_mix(data, panel.LABELS) == 1
    assert len(list(panel.contrasts(x))) == 6
    assert len(list(panel.on_panel(x))) == 20
    assert len(list(panel.hulls(z, x))) == 22
    assert np.all(data[:, 1] < 0) and np.all(data[:, 2] > 0)
    for row in read("sensitivity"):
        if row["change"] == "drop_problem":
            assert int(row["least_false"]) >= 3 and int(row["clean_weighted"]) == 1


def test_exact_affine_certificate_from_files():
    for view, dim in [("outputs", 4), ("student", 6), ("merge", 6)]:
        case = [r for r in read("hulls") if r["coordinates"] == view]
        assert len(case) == dim + 2
        sides = []
        for side in ("0", "1"):
            rows = [r for r in case if r["first_side"] == side]
            weights = [Fraction(int(r["numerator"]), int(r["denominator"])) for r in rows]
            assert all(w > 0 for w in weights) and sum(weights) == 1
            sides.append(
                [
                    sum(w * int(r["z" + str(j + 1)]) for r, w in zip(rows, weights, strict=True))
                    for j in range(dim)
                ]
            )
        assert sides[0] == sides[1]


def test_no_common_opus_cutoff():
    for row in opus.overlap(opus.codes()):
        assert row[-1] == 0 and float(row[-2]) < 0
    for cap in ("512", "1536"):
        rows = [r for r in read("opus") if r["cap"] == cap]
        pairs = [sorted([float(r["first"]), float(r["standard"])]) for r in rows]
        assert len(pairs) == 4
        for a, b in combinations(pairs, 2):
            assert a[1] > b[0] and b[1] > a[0]
    assert len(read("contrasts")) == 32


def test_minimum_diagnostic_design():
    rows = list(graders.scenarios())
    assert sum(r[4] for r in rows if r[0] == "two") == 106338
    assert len(rows) == 36
    margins = {r[0]: r[7] for r in graders.designs(rows)}
    assert len(margins) == 15
    for key, eps in margins.items():
        expected = 0 if len(key) < 3 else Fraction(1, 4 if "FP" in key else 8)
        assert eps == expected
    # At the boundary a shift by minus one half makes a unit pass bonus
    # indistinguishable from the program under quarter-unit errors.
    for group in rows:
        p, _, _, b = group[5:]
        assert abs(Fraction(p) - b + Fraction(1, 2)) == Fraction(1, 2)


def test_arbitrary_grade_offsets_and_slopes():
    assert graders.closest([0, 2], [1, 5])[0] == 0
    assert graders.closest([1, 1, 1], [1, 0, 1])[0] == Fraction(1, 4)
    assert graders.closest([0, -1, 1], [0, -1, 2])[0] == Fraction(1, 8)
    with pytest.raises(ValueError):
        graders.closest([], [])


def test_signed_weights_bound_exactly_two():
    _, x = panel.panel()
    rows = list(panel.signed_weights(x))
    task = x.sum((0, 2, 4)).T
    cases = {row[0] for row in rows}
    assert len(cases) == 5
    for names in cases:
        target = names.split("|")
        group = [row for row in rows if row[0] == names]
        assert len(group) == 4
        assert sum(Fraction(int(r[2]), int(r[3])) for r in group) == 1
        assert all(r[2] > 0 for r in group)
        for j in range(3):
            v = sum(int(task[panel.NAMES.index(k), j]) for k in target)
            actual = sum(Fraction(r[2] * r[5 + j], r[3]) for r in group)
            assert actual == Fraction(v, len(target))
    singles = {k for k in cases if "|" not in k}
    assert singles == {"smol.merge", "smol.mopd", "wu4.merge", "wu4.mopd"}
    assert cases - singles == {"wu8.mopd|vl9.mopd"}
    y = list(panel.signed_example(x))
    assert y[0][0] == "wu8.merge" and y[-1][0] == "vl9.mopd"
    assert all(a[2] < b[2] for a, b in pairwise(y))


def test_six_correct_after_one_deletion():
    from collections import Counter

    r = read("six_calls")
    assert (r[0]["rules"], r[0]["min_false"]) == ("1", "13")
    assert Counter(row["min_false"] for row in r[1:]) == {
        "13": 21,
        "12": 12,
        "11": 9,
        "10": 5,
        "": 1,
    }
