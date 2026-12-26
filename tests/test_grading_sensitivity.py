from experiments.grading_results import sensitivity as s
from experiments.grading_results.development import read


def test_sign_scenarios():
    assert sum(all(t) for t in s.tables()) == 7
    assert s.tilt([1] * 4, 0, 4, "program") == [1, 1, 4, 4]
    assert s.tilt([1] * 4, 0, 4, "rescue") == [1, 4, 4, 4]
    assert s.tilt([1] * 4, 0, 4, "bonus") == [1, 1, 2, 4]
    assert s.tilt([0, 2, 3, 11], 0, 1, "bonus") == [0, 2, 3, 11]
    assert len(s.run(2)) == 12


def test_counts_and_support():
    rows = read("sensitivity.csv")
    assert len(rows) == 12
    for x in rows:
        assert sum(int(x[k]) for k in ("negative", "positive", "abstain")) == int(x["replicates"])
        cap = 48 if float(x["pseudocount"]) > 0 else 7
        assert int(x["active_sum"]) <= int(x["replicates"]) * cap
