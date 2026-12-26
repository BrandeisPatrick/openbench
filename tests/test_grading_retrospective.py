from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb

import pytest
from experiments.factorial import design as d
from experiments.factorial.grades import classify, reward
from experiments.grading_results import comparisons as c
from experiments.grading_results import response_control as sim
from experiments.grading_results import robustness as rob
from experiments.grading_results.development import read


def test_last_box_keeps_original_checks_and_only_drops_the_trailer():
    for text, expected in [
        ("42", (0, 0)),
        (r"\boxed{42}.", (1, 1)),
        (r"\boxed{42} meters", (0, 1)),
        (r"\boxed{42} no, 36.", (0, 1)),
        (r"\boxed{42}\boxed{36}", (0, 0)),
        (r"\boxed{42 units}", (0, 0)),
    ]:
        assert (classify(text, 42)[0], rob.last_box(text, 42)) == expected
    with pytest.raises(ValueError, match="box flag"):
        rob.attach({"train": [{"m": 1}]}, {"train": [0]})


def test_hypergeometric_averaging_and_strict_ranks_by_enumeration():
    subsets = list(combinations(range(4), 2))
    weights = {}
    for key, cells in enumerate([(3, 1), (4, 3), (1, 0), (3, 0)]):
        brute = Counter(
            sum(j < n for picks, n in zip(draw, cells, strict=True) for j in picks)
            for draw in product(subsets, repeat=2)
        )
        weights[key] = rob.subset_mass(cells, 4, 2)
        assert [brute[i] for i in range(5)] == weights[key]
    weights[0] = [0, *weights[0]]
    den = num = 0
    for a, b, x, y in product(*(enumerate(row) for row in weights.values())):
        scale = a[1] * b[1] * x[1] * y[1]
        den += scale
        num += scale * (min(a[0], b[0]) > max(x[0], y[0]))
    assert rob.separated(weights, {0, 1}) == Fraction(num, den)


def test_selector_mass_including_ties():
    rows = [dict(m=m, j=j) for m, j in [*product([0, 1], repeat=2), (0, 1)]]
    n = len(rows)
    for rule in d.RULES:
        for size in (1, 2, 4):
            win = Counter(
                max(pool, key=lambda j, r=rule: reward(r, **rows[j]))
                for pool in product(range(n), repeat=size)
            )
            selected = sim.probabilities(rows, "dpo", rule, size)
            assert selected == pytest.approx([win[i] / n**size for i in range(n)])
        assert sim.probabilities(rows, "weighted", rule, 1) == pytest.approx([1 / n] * n)
    assert sim.probabilities(rows, "weighted", "bonus", 4) == pytest.approx(
        [1 / 9, 1 / 9, 2 / 9, 4 / 9, 1 / 9]
    )


def test_simulation_margins():
    cells = read("response_cells.csv")
    totals = read("response_control.csv")
    assert len(totals) == len(sim.LEVELS)
    for row in totals:
        group = [x for x in cells if x["level"] == row["level"]]
        assert len(group) == 6
        for k in ["hit", "wrong", "abstain", "ai_hits", "program_hits", "forced_hits"]:
            assert sum(int(x[k]) for x in group) == int(row[k])
        assert int(row["ai_hits"]) + int(row["program_hits"]) == int(row["hit"])
        assert sum(int(row[k]) for k in ["hit", "wrong", "abstain"]) == int(row["decisions"])
        assert int(row["decisions"]) == 6 * sim.REPETITIONS


def test_assignment_invariant_to_order_and_no_tie_break():
    assert c.assign({"a": (2, 1), "b": (2, 0), "c": (0, 3)}) == {}
    assert c.assign({"a": (3, 3), "b": (2, 0), "c": (0, 1)}) == {}
    for names in permutations(("a", "b", "c")):
        p, r, b = names
        assert c.assign({p: (20, 1), r: (7, 4), b: (11, 2)}) == dict(
            zip(names, d.RULES, strict=True)
        )


def test_mixture_integral_against_exact_polynomial_and_heterogeneous_null():
    def integral(x, y, k):
        return sum(
            Fraction(comb(x, i) * (-1) ** i * comb(y, j), k**j * (i + j + 1))
            for i in range(x + 1)
            for j in range(y + 1)
        )

    for x, y, k in product(range(6), range(6), [1, 2, 4]):
        assert c.selection_e(x, y, k) == pytest.approx(float(integral(x, y, k)))
    # Two dissimilar prompts with pass probabilities 1/10 and 2/5.
    for k in [1, 2, 4]:
        probs = [Fraction(1, 10), Fraction(2, 5)]
        probs += [1 - (1 - p) ** k for p in probs]
        mean = Fraction(0)
        for flags in product([0, 1], repeat=4):
            mass = Fraction(1)
            for p, hit in zip(probs, flags, strict=True):
                mass *= p if hit else 1 - p
            mean += mass * integral(sum(flags[:2]), sum(flags[2:]), k)
        assert 0 <= mean <= 1


def test_exact_mimicry_and_ranks_on_every_eight_candidate_composition():
    checked = 0
    for a, b, c1 in product(range(9), repeat=3):
        if a + b + c1 > 8:
            continue
        counts = (a, b, c1, 8 - a - b - c1)
        laws = {}
        for r in d.RULES:
            w = [int(4 ** reward(r, i // 2, i % 2)) * n for i, n in enumerate(counts)]
            laws[r] = [Fraction(v, sum(w)) for v in w]
        p = laws["program"]
        for r, marked, k in [("rescue", {1}, 4), ("bonus", {0, 1, 3}, 2)]:
            s = sum(p[i] for i in marked)
            if s in (0, 1):
                assert laws[r] == p
                continue
            at_least_one = 1 - (1 - s) ** k
            target = k * s / (1 + (k - 1) * s)
            alpha = (target - s) / (at_least_one - s)
            assert 0 <= alpha <= 1
            first_success = [
                v * (at_least_one / s if i in marked else (1 - s) ** (k - 1))
                for i, v in enumerate(p)
            ]
            mixed = [v + alpha * (u - v) for u, v in zip(first_success, p, strict=True)]
            assert mixed == laws[r]
        if b and c1:
            points = {k: (v[2], v[1]) for k, v in laws.items()}
            assert c.assign(points) == {k: k for k in laws}
        checked += 1
    assert checked == 165
