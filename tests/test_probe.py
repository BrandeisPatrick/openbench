"""Check the probe against explicit allocations, known laws and archived inputs."""

import csv
import io
import math
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest
from experiments.probe import audit, index, pooling, sensitivity
from experiments.probe import conditional as stats
from experiments.probe import selectors as sel
from experiments.probe.__main__ import OUT


def test_single_prompt_and_null_rows():
    assert stats.counts("0001", "1011") == (1, 2, 0, 1)
    with pytest.raises(ValueError):
        stats.counts("0x", "01")
    with pytest.raises(ValueError):
        stats.counts("00", "1")
    with pytest.raises(ValueError):
        stats.test_tables([])
    a, b = (1, 0, 0, 1), (0, 1, 1, 0)
    x = stats.test_tables([(a, b)] * 6)
    assert (x.p_value, x.direction) == (Fraction(1, 32), "negative")
    assert stats.test_tables([(b, a)] * 6).direction == "positive"
    assert stats.test_tables([(b, a)] * 5).direction == "inconclusive"
    assert stats.test_tables([(a, b), (b, a)]).p_value == 1
    assert stats.test_tables([(a, a)]).informative == 0
    assert stats.test_tables([((1, 0, 0, 3), (0, 2, 1, 1))]).p_value == Fraction(1, 2)


def test_integer_weights_against_distinguishable_ball_assignments():
    """Brute-force the permitted allocations of labeled draws, with margin constraints."""
    for cells in ((0, 1, 2, 3), (0, 0, 1, 2, 3, 3, 3), (0, 0, 1, 1, 2, 2, 3, 3), (0, 0, 1, 2, 3)):
        totals = Counter(cells)
        for cut in range(1, len(cells)):
            alternatives = {}
            for chosen in combinations(range(len(cells)), cut):
                r = Counter(cells[i] for i in chosen)
                x = tuple(totals[i] - r[i] for i in range(4))
                y = tuple(r[i] for i in range(4))
                key = r[1] + r[3], r[2] + r[3]
                alternatives.setdefault(key, []).append((x, y))
            for group in alternatives.values():
                for x, y in set(group):
                    left = sum(v[3] <= y[3] for _, v in group)
                    right = sum(v[3] >= y[3] for _, v in group)
                    result = stats.test_tables([(x, y)])
                    assert result.left == Fraction(left, len(group))
                    assert result.right == Fraction(right, len(group))


def test_two_replies_need_opposing_diagonals():
    for cells in product(range(4), repeat=4):
        x, y = (tuple(z.count(i) for i in range(4)) for z in (cells[:2], cells[2:]))
        info = stats.test_tables([(x, y)]).informative
        assert info == (len(set(cells)) == 4 and sum(cells[:2]) == 3)
    for g in product((None, 0, 1), repeat=4):
        resolved, possible = audit.opportunity(g[:2], g[2:])
        assert resolved == (None not in g)
        assert possible == any(
            sum(r[:2]) == sum(r[2:]) == 1
            for r in product(*((0, 1) if i is None else (i,) for i in g))
        )


def test_input_guards():
    h = ",".join(stats.FIELDS) + "\n"
    m = "a,1,0,0,1,0,1,1,0\n"
    assert stats.test_tables(stats.read_counts(io.StringIO(h + m))).prompts == 1
    for bad in (
        m,
        h,
        h + m + m,
        h + ",1,0,0,1,0,1,1,0\n",
        h + "b,0,0,0,0,0,1,1,0\n",
        h + "a,1,0,x,1,0,1,1,0\n",
        h + "a,1,-1,0,1,0,1,1,0\n",
    ):
        with pytest.raises(ValueError):
            stats.test_tables(stats.read_counts(io.StringIO(bad)))


def test_directions_and_selection_by_enumeration():
    for hist in ((1, 1, 1, 1), (2, 1, 2, 3), (4, 2, 1, 1)):
        pool = [i for i, n in enumerate(hist) for _ in range(n)]
        for rule, rewards in sel.REWARDS.items():
            p, q = sel.policies(hist, rule)
            chosen = Counter(
                a if rewards[a] >= rewards[b] else b for a, b in product(pool, repeat=2)
            )
            assert tuple(Fraction(chosen[i], len(pool) ** 2) for i in range(4)) == q
            a, b = sel.orientations(hist, rule)
            assert int(a > b) - int(a < b) == {"rescue": -1, "bonus": 1, "additive": -1}.get(
                rule, 0
            )
            ratio = [v / u for u, v in zip(p, q, strict=True)]
            for i, k in enumerate((7, 11, 21, 33)):
                ratio[i] *= k  # row multipliers 1, 3 and column multipliers 7, 11
            assert a / b == ratio[0] * ratio[3] / (ratio[1] * ratio[2])


def test_block_power_against_full_distribution():
    rates = [(Fraction(1, 8), Fraction(1, 3)), (Fraction(1, 7), Fraction(1, 11))] * 4
    truth = Counter()
    for outcomes in product((-1, 0, 1), repeat=len(rates)):
        weight = math.prod(
            {1: a, -1: b, 0: 1 - a - b}[k] for k, (a, b) in zip(outcomes, rates, strict=True)
        )
        truth[len(outcomes) - outcomes.count(0), outcomes.count(1)] += weight
    x = sel.distribution(rates)
    for key, w in truth.items():
        assert x[key] == pytest.approx(float(w))
    for n, c in enumerate(sel.cutoffs(256)):
        tail = sum(math.comb(n, i) for i in range(c + 1))
        assert 40 * tail <= 2**n < 40 * (tail + math.comb(n, c + 1))


def test_pooled_reference_matches_scalar():
    pools = audit.stable_pools()
    rng = np.random.default_rng(308)
    pre, post = pooling.draws(rng, pools, "bonus", 6)
    x, y = pooling.cell_counts(pre), pooling.cell_counts(post)
    score, width, w = pooling.null_weights(x, y)
    calls, _ = pooling.pooled(x, y)
    for i in range(len(calls)):
        assert calls[i] == pooling.exact(x[i], y[i])
        for j in range(len(pools)):
            t, weights = stats.stratum(x[i, j].tolist(), y[i, j].tolist())
            assert t == score[i, j] and len(weights) == width[i, j] + 1
            assert np.allclose(
                np.array(weights) / sum(weights), w[i, j, : len(weights)], rtol=1e-12, atol=1e-15
            )


def test_archive_and_controls():
    audit.addresses()
    assert audit.coverage()[1] == ("4plus", 67659, 67659, 302, 250, 205, 191)
    assert len(audit.stable_pools()) == 191
    assert audit.halves() == (9644, 14, 20, 2, 9608)
    assert audit.halves(True) == (9644, 10, 14, 0, 9620)
    assert [audit.order(key).informative for key in (False, True)] == [141, 107]
    assert all(audit.order(k).direction == "inconclusive" for k in (False, True))
    assert [r[3:] for r in audit.opus() if r[1:3] == ("48", "5")] == [
        (192, 190, 13, 2, 14),
        (192, 191, 12, 1, 12),
    ]
    assert index.flags("10110101", "10111110", "10110101") == (1, 1, 1)
    assert index.flags("10110101", "10111110", "1x110101") == (0, 0, 0)


def test_mc_replicates_analytical_sign_power():
    with (OUT / "selectors.csv").open() as f:
        law = {r["rule"]: r for r in csv.DictReader(f) if r["blocks_per_pool"] == "8"}
    with (OUT / "pooling.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(law) == 5
    for r in rows:
        n = int(r["experiments"])
        for a in ("negative", "positive", "inconclusive"):
            p = float(law[r["rule"]]["prob_" + a])
            assert abs(int(r["blocks_" + a]) - n * p) < max(2, 5 * math.sqrt(n * p * (1 - p)))
        for kind in ("blocks_", "pooled_"):
            assert sum(int(r[kind + a]) for a in ("negative", "positive", "inconclusive")) == n
        assert (int(r["pooled_only"]) - int(r["blocks_only"])) / n == pytest.approx(
            float(r["difference"]), abs=1e-8
        )


def test_question_export_requires_an_exact_shard(monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from experiments.graders.collect import GRADES, pack, summarize

    grades = [[False, False, True, True], [False, True, False, True]]
    row = dict(
        problem="Example",
        answer="1",
        source="test",
        question_type="number",
        solution_is_valid="Yes",
        problem_is_valid="Yes",
        generations_count=4,
        correctness=dict(zip(GRADES, [*grades, grades[0]], strict=True)),
    )
    digest = hashlib.sha256(pack(summarize(0, [row]))[0]).hexdigest()
    file = {"grade_hash": digest, "rows": 1}
    monkeypatch.setattr(index, "FILES", [file])

    def load(*_):
        return SimpleNamespace(
            iter_batches=lambda *a, **kw: [SimpleNamespace(to_pylist=lambda: [row])]
        )

    selected = []
    raw = index.rebuild(load, selected)
    assert raw.decode().splitlines()[1] == "0,0,test,4,0011,0101,0011,1,1,1"
    assert selected == [{"prompt": "0:0", "problem": "Example", "reference": "1"}]
    row["source"] = "changed"
    with pytest.raises(ValueError, match="differs"):
        index.rebuild(load)


def test_additive_identity_and_boundary():
    truth = list(sensitivity.histograms(audit.stable_pools()))
    assert len(truth) == 70 and sum(row[5] for row in truth) == 191
    assert all(row[6] < row[8] < 1 < row[7] for row in truth)
    assert {row[0] for row in truth} == set(range(4, 9))
    for t, k in enumerate(sel.cutoffs(100)):
        w = sensitivity.boundary(t, k)
        assert 0 <= w < 1
        assert sum(math.comb(t, j) for j in range(k + 1)) + w * math.comb(t, k + 1) == Fraction(
            2**t, 40
        )
    for n in (0, 1, 5, 11):
        rates = [(Fraction(1, 9), Fraction(1, 9))] * n
        assert sensitivity.randomized(rates) == pytest.approx((0.025, 0.025))


def test_noncentral_conditional_laws_and_identification():
    from experiments.probe import magnitude as mag

    h = (1, 1, 1, 1)
    vals = mag.candidates([h])
    assert [row[0] for row in vals.values()] == [
        Fraction(1, 5),
        Fraction(7, 16),
        Fraction(1),
        Fraction(7, 5),
        Fraction(37, 169),
    ]
    x, y = (1, 0, 0, 1), (0, 1, 1, 0)
    for v in vals.values():
        assert stats.test_tables([(x, y)], v).left == 1 / (1 + v[0])
    with pytest.raises(ValueError):
        stats.test_tables([(x, y)], [])
    with pytest.raises(ValueError):
        stats.test_tables([(x, y)], [Fraction(0)])
    with pytest.raises(ValueError):
        mag.ratio((0, 1, 2, 3), "rescue")
    demo = ",".join(mag.COLUMNS) + "\n" + "q,1,1,1,1,1,0,0,1,0,1,1,0\n"
    assert len(mag.score(io.StringIO(demo))["surviving_groups_two_draws"]) == 4
    for label in ("additive", "rescue", "bonus"):
        hist = (2, 1, 1, 1)
        pool = (0, 0, 1, 2, 3)
        chosen = Counter(
            max(z, key=sel.REWARDS[label].__getitem__) for z in product(pool, repeat=3)
        )
        _, p = sel.policies(hist, label, 3)
        assert tuple(Fraction(chosen[i], 125) for i in range(4)) == p
    sim = list(mag.simulation([h, h, (2, 1, 3, 2)], n=5))
    assert len(sim) == 14
    for row in sim:
        assert sum(row[6:12]) == row[5] == 5
        assert (row[-1] == "") == (row[0] == "two_only" and row[2] == 3)
    assert mag.retain(
        dict(rescue=True, additive=False, neutral=False, bonus=False, additive3=True), True
    ) == ("rescue", "additive")


def test_likelihood_ceilings_and_identical_alternatives():
    from experiments.probe import likelihood as ll

    for v in (Fraction(1, 3), Fraction(0), Fraction(15, 64), Fraction(1), Fraction(1, 7)):
        w = ll.upper(v)
        assert w * w >= v * ll.SCALE**2
        assert w == 0 or (w - 1) ** 2 < v * ll.SCALE**2
    h = (1, 1, 1, 1)
    candidates = ll.laws([h])
    for k, v in candidates.items():
        observed = tuple(int(p * 64) for p in v[0])
        assert sum(observed) == 64
        assert ll.maximum([h], [observed]) == [k]
        assert ll.affinity(v[0], v[0]) == ll.SCALE
    rows = list(ll.bounds(audit.stable_pools()))
    assert len(rows) == 28
    assert max(float(r[-1]) for r in rows if r[1] == "all") < 0.000026


def test_check_mode(monkeypatch, tmp_path):
    import sys

    from experiments.probe import __main__ as entry

    (tmp_path / "one.csv").write_bytes(b"row\n1\n")
    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(entry, "OUT", tmp_path)
    monkeypatch.setattr(entry, "tables", lambda: {"one": b"row\n1\n"})
    entry.main()


def test_known_baseline_formula_and_batch_profiles():
    from experiments.probe import profile as p

    pools = [(1, 1, 2, 3), (2, 2, 2, 2), (1, 2, 2, 1)]
    rng = np.random.default_rng(919)
    for d in (2, 3):
        a, b = p.draws(rng, pools, "additive", 12, d)
        x, y = p.cell_counts(a), p.cell_counts(b)
        base = p.single_batch(y)
        for i, r in enumerate(y.tolist()):
            for j, t in enumerate(r):
                obs, w = p.single(t)
                assert obs == base[0][i, j] and len(w) == base[1][i, j] + 1
                assert np.allclose(np.array(w) / sum(w), base[2][i, j, : len(w)])
        for earlier, z, ratios in (
            (x, p.null_weights(x, y), p.candidates(pools)),
            (None, base, p.known_odds(pools)),
        ):
            for i, result in enumerate(p.profile_decisions(earlier, y, z, ratios)):
                pre = x[i].tolist() if earlier is not None else [None] * len(pools)
                assert result == p.exact_profile(zip(pre, y[i].tolist(), strict=True), ratios)
    header = "prompt,pool00,pool01,pool10,pool11,post00,post01,post10,post11\n"
    sample = p.score(io.StringIO(header + "q,1,1,1,1,0,0,1,0\n"), posts_only=True)
    assert sample["confidence_set"] == sample["conditional_maximum"] == list(p.GROUPS)
    with pytest.raises(ValueError):
        p.score(io.StringIO(header + "q,1,1,1,1,0,0,0,0\n"), posts_only=True)


def test_profile_coverage_and_false_unique_probability_small_design():
    from experiments.probe import profile as p

    for known in (True, False):
        pools = [(1, 1, 1, 1)] * 8
        ratios = p.known_odds(pools) if known else p.candidates(pools)
        a, b = (1, 0, 0, 1), (0, 1, 1, 0)
        for candidate, v in ratios.items():
            prob = v[0] / (1 + v[0])
            missed = Fraction(0)
            for k in range(9):
                obs = [(None if known else b, a)] * k + [(None if known else a, b)] * (8 - k)
                chosen, _ = p.exact_profile(obs, ratios)
                if p.group(candidate) not in chosen:
                    missed += math.comb(8, k) * prob**k * (1 - prob) ** (8 - k)
            assert missed <= stats.ALPHA


def test_profile_reuses_same_draws_and_keeps_denominators():
    from experiments.probe import profile as p

    old = list(csv.DictReader((OUT / "magnitude.csv").open()))
    curves = list(csv.DictReader((OUT / "profile.csv").open()))
    assert len(p.other_pools()) == 111
    for r in curves + list(csv.DictReader((OUT / "selected.csv").open())):
        assert sum(int(r[k]) for k in (*p.GROUPS, "several", "none")) == 1024
        assert int(r["pools"]) == {"stable": 191, "other": 111}[r["panel"]]
        if r["test"] == "profile":
            assert r["none"] == "0"
        if r["panel"] == "stable" and r["test"] == "total":
            (baseline,) = [
                z
                for z in old
                if z["selector"] == r["selector"]
                and z["draws"] == r["draws"]
                and z["menu"] == "allow_three"
            ]
            assert all(r[k] == baseline[k] for k in (*p.GROUPS, "several", "none", "excludes_true"))
    for r in curves:
        if r["test"] == "profile":
            (oldrow,) = [
                z
                for z in curves
                if z["test"] == "total"
                and all(z[k] == r[k] for k in ("selector", "panel", "draws"))
            ]
            assert int(r["gains"]) - int(r["losses"]) == int(r[r["truth"]]) - int(
                oldrow[r["truth"]]
            )
