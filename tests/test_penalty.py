"""Compare the constructive bound with an independent finite transport problem."""

import hashlib
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, pairwise, product

import pytest
from experiments.penalty import filters, formatting, mass, overlap, records, replication, utility
from experiments.penalty.__main__ import example, run


def assignments(n, m, d):
    # Each individual may have any history, at unit cost if their answers
    # ever change after the first row or become visible after hiding.
    tracks = list(product(range(d + 1), repeat=m))

    def exceptional(t):
        return any(y and y != x for x, y in pairwise(t))

    best = {}
    for population in combinations_with_replacement(tracks, n):
        values = tuple(
            tuple(t.count(y) for y in range(1, d + 1)) for t in zip(*population, strict=True)
        )
        best[values] = min(best.get(values, n + 1), sum(map(exceptional, population)))
    return best


@pytest.mark.parametrize(("n", "m", "d"), [(2, 3, 2), (2, 4, 2), (2, 3, 3), (3, 3, 2)])
def test_decomposition_matches_exhaustive_populations(n, m, d):
    patterns = assignments(n, m, d)
    for rows, true_value in patterns.items():
        value, fixed, other = mass.decompose(rows, n)
        assert value == true_value
        assert mass.bounds(rows, rows) == (value, value)
        for r, f, o in zip(rows, fixed, other, strict=True):
            assert sum(f) == n - value and min(f) >= 0
            assert sum(o) == value and min(o) >= 0
            assert tuple(x + y for x, y in zip(f, o, strict=True)) == (*r, n - sum(r))
        for axis in zip(*fixed, strict=True):
            assert list(axis) == sorted(axis, reverse=True) or axis == tuple(x[-1] for x in fixed)


def test_a_rebound_can_draw_on_different_earlier_minima():
    # All adjacent one-step increases are at most 2. Both deviations
    # from earlier lows are present in the final row.
    rows = [(2, 5), (4, 1), (4, 3)]
    assert mass.deficits(rows, 10) == [0, 2, 4]
    assert mass.decompose(rows, 10)[0] == 4
    for bad in ([], [(1, -1)], [(10, 1)], [(1,), (1, 2)]):
        with pytest.raises(ValueError):
            mass.decompose(bad, 10)


def point(c, w):
    return records.Rate(F(c), F(w), ((F(c), F(w)),))


def test_block_calibration_equivalent_to_self_optimality():
    # Includes empty blocks, boundary ties and a nonzero initial abstention.
    outcomes = [point(10 * c, 10 * w) for c, w in product(range(5), repeat=2)]
    for a, b, c in product(outcomes, repeat=3):
        menu = [a, b, c]
        ok = all(utility.regret(menu, i, price) == 0 for i, price in enumerate([0, 1, 2]))
        if not filters.monotone(menu):
            assert not ok
            continue
        cells = filters.parts("grid", menu)
        assert all(v["calibrated_possible"] for v in cells) == ok
        assert [filters.replay(cells, p) for p in [0, 1, 2]] == [(v.c, v.w) for v in menu]
    with pytest.raises(ValueError):
        filters.parts("grid", [point(60, 20), point(61, 19)])


def test_interval_inequalities_and_outside():
    items = [point(70, 30), point(50, 10), point(40, 10)]
    assert utility.interval(items, 0) == (0, 1)
    assert utility.interval(items, 1) == (1, 5)
    assert utility.interval(items, 2) is None
    assert utility.interval(items, 1, outside=False) == (1, None)
    assert utility.interval(items, 2, tolerance=10) == (1, 5)
    assert utility.match(items, point(45, 10), "all") is None
    assert not utility.contains(None, 1)
    assert utility.contains((1, None), 100)


def test_display_rounding_and_integer_constraints():
    assert not filters.allowed(F("0.05"), "0.1")
    assert formatting.counts("0.04") == (15, 18)
    assert formatting.counts("0.00") == (0, 2)
    assert formatting.sign_tail(2, 15) == F(77, 65536)
    assert records.observed()["math"][1].a == F("6.14")
    with pytest.raises(ValueError):
        records.direct("80.0 20.0 5.0")
    with pytest.raises(ValueError):
        overlap.validate("medqa", 0, 0, 0)


def test_synthetic_certificate_replay_and_tampering():
    data = example()
    for key in overlap.TARGETS:
        rows = overlap.verify(key, data)
        assert [x["qualified"] for x in rows] == [0, *[x[0] for x in overlap.TARGETS[key]]]
        assert all(x["correct"] + x["wrong"] + x["abstain"] == x["slots"] for x in rows)
    with pytest.raises(ValueError):
        overlap.verify("math", [*data, data[0]])
    with pytest.raises(ValueError):
        overlap.verify("math", [{**data[0], "slots": data[0]["slots"] + 1}, *data[1:]])
    r = formatting.split(data)
    assert [z["format_error"] for z in r] == [644, 84, 43, 2, 15]
    assert r[-1]["changed_since_zero"] == 13


def test_second_study_conventions():
    for key in replication.ROWS:
        for x in replication.read(key):
            assert x.c + x.w + x.a + x.missing == 100
            assert x.score(x.r, "abstain") - 100 * x.r == (1 - x.r) * (x.c - x.w * x.price)
    data = replication.evaluate(records.observed())
    assert [x["incompatible"] for x in data["replication"]] == [0, 0, 8, 4, 7.8]
    assert [x["correct"] for x in data["replication"]] == [6, 6, 15, 3, 66]
    assert sum(r["beyond_rounding"] for r in data["replication"]) == 8
    assert data["matched"][-1]["spread"] == 71
    assert max(t["n"] for t in data["shared"]) == 1


def test_numbers_and_table_endpoints():
    results = run()
    assert len(results["synthetic_replay"]) == 13
    assert {r["panel"]: r["correct"] for r in results["ordering"]} == {
        "math": 10,
        "filter": 9,
        "medmcqa": 6,
        "medqa": 6,
        "logic": 15,
        "greedy": 10,
    }
    assert (
        next(r for r in results["tuning"] if r["price"] == 1 and r["rule"] == "matching")["gap"]
        == 1.82
    )
    assert (
        sum(
            r["exact"]
            for r in results["inverse_summary"]
            if r["zero"] and not r["tolerance"] and r["panel"] in overlap.TARGETS
        )
        == 6
    )
    assert Counter(r["mode"] for r in results["filters"]) == {"rates": 6, "display": 4}
    assert not any(v["optimal_all"] for v in results["filters"] if v["panel"] in overlap.TARGETS)


def test_calibration_bounds_match_all_rounded_cells():
    from experiments.penalty import calibration

    data = records.observed()
    for key, expected in (("math", F(143, 300)), ("medmcqa", F(7, 20)), ("medqa", F(91, 100))):
        row = calibration.analyze(key, "rates", data[key])
        assert F(row["fixed_exact"]) == expected
        assert row["low"] <= row["fixed"] <= row["high"] < 1 and row["low"] > 0
    # Compare isotonic regression to complete enumeration on a small grid.
    grid = [F(k, 4) for k in range(5)]
    for pts in product(grid, repeat=3):
        weights = (1, 2, 5)
        cost, _ = calibration.isotonic(pts, weights)
        direct = min(
            sum(v * abs(p - q) for p, q, v in zip(pts, fit, weights, strict=True))
            for fit in combinations_with_replacement(grid, 3)
        )
        assert cost == direct


def test_jha_independent_table_transcription():
    # Digest of a separate reading of reward, correct, wrong and IDK from
    # the public PDF, Tables 3-6. The rates are never forced to sum to 100.
    rows = "".join(
        f"{name},{r},{c},{w},{a}\n"
        for name, items in replication.ROWS.items()
        for r, c, w, a in items
    )
    assert hashlib.sha256(rows.encode()).hexdigest() == (
        "47b1745c222f3b454b5b289d0894718cee72c682270bf900e181670c01d0a1c5"
    )
    sample = replication.read("math_targeted")[4]
    assert sample.r == F("-0.70") and sample.missing == -4
    assert (sample.c, sample.w, sample.a) == (28, 58, 18)
    low, high = sample.bands()
    for x in ((24, 58, 18), (28, 54, 18), (28, 58, 14)):
        assert all(a <= b <= c for a, b, c in zip(low, x, high, strict=True))


def test_format_weighted_utility():
    menu = records.observed()["math"]
    rows = list(formatting.charge(menu))
    normal, weighted = rows[:5], rows[5:]
    assert [q["admitted"] for q in normal] == [q["admitted"] for q in weighted]
    assert [q["gap"] for q in normal] == [0, 0, 1.43, 0.7, 0]
    assert [q["gap"] for q in weighted] == [0, 0, 1.33, 0.175, 0]
