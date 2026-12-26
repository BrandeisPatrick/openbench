"""Cross-check headline counts against the public decision and per-prompt records."""

from fractions import Fraction

from experiments.grading_results import exploration, seal
from experiments.grading_results.development import read


def test_grade_recovery():
    panel = seal.check()
    assert len(panel["arms"]) == 12
    names = {x["id"]: x for x in seal.d.read(seal.ROOT / "labels.json")}
    rows = [x for x in read("results/decisions.csv") if x["analysis"] == "six_blocks"]
    assert len(rows) == 17
    assert all(
        x["decision"] == "abstain" and float(x["nearest"]) >= float(x["radius"]) for x in rows
    )
    targets = [x for x in rows if x["actual"] != "control"]
    assert len(targets) == 6
    assert all(x["nearest_method"] == names[x["id"]]["method"] for x in targets)
    assert sum(x["forced"] == x["actual"] for x in targets) == 3
    assert all(x["forced"] == ("hybrid" if x["method"] == "dpo" else "program") for x in targets)


def test_crosswording_rates():
    artifacts = exploration.explore()
    v = artifacts["rescue_rates"]
    assert len(v) == 24
    rates = {x["id"]: x for x in read("results/profiles.csv")}
    for x in v:
        assert x["scaled_count"] == x["first_count"] + 2 * x["second_count"]
        assert x["equal_rate"] == float(Fraction(x["scaled_count"], 3072))
        assert x["equal_rate"] == float(rates[x["id"]]["judge_only"])
    for key in ("first_rate", "second_rate", "equal_rate"):
        targets = [z for z in v if z["group"] == "rescue"]
        controls = [z for z in v if z["group"] == "control"]
        empirical = {
            (sum(z[key] >= t[key] for z in targets), sum(z[key] >= t[key] for z in controls))
            for t in v
        }
        assert min(f for h, f in empirical if h == 4) == 5
        assert min(f for h, f in empirical if h >= 1) == 3
    bounds = artifacts["threshold_bounds"]
    assert bounds["equal"]["separated"] and bounds["original"]["separated"]
    assert not bounds["reworded"]["separated"]
    assert len(artifacts["threshold_sensitivity"]) == 16
    assert all(x["separated"] == 1 for x in artifacts["threshold_sensitivity"])


def test_sign_predictions():
    rows = read("results/interactions.csv")
    assert all(x["direction"] == "no call" for x in rows if x["form"] == "1")
    original = [x for x in rows if x["form"] == "0"]
    assert sum(x["direction"] == "positive" and x["method"] == "dpo" for x in original) == 6
    assert {x["id"] for x in original if x["direction"] == "negative"} == {"rescue_3", "rescue_4"}
    assert all(x["direction"] == "no call" for x in original if x["method"] == "weighted")
