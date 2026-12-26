from experiments.factorial import design as d
from experiments.grading_results.exposure import comparison, proxy, report


def test_observational_equivalence():
    base = [0, 1] * 4
    same = comparison(base, [1, 2] * 4)
    assert same == dict(weight_changed=0, order_changed=0, weights_tv=0, pair_delta=0)
    smaller = comparison(base, [0, 0.5] * 4)
    assert smaller["weight_changed"] and not smaller["order_changed"]
    diff = comparison(base, [1, 1] * 4)
    assert diff["weight_changed"] and diff["order_changed"]
    assert diff["pair_delta"] == 16


def test_program_proxy():
    f = d.items("train")[0]

    def score(x):
        return proxy({"id": f.uid, "text": x})

    assert score(str(f.answer)) == 0
    assert score(r"\boxed{" + str(f.answer) + "}") == 0
    assert score(f"1+2={f.answer}") == 1
    assert score(f"1+2={f.answer}0") == 0


def test_all_groups():
    rows = [
        dict(uid=p, draw=k, m=int(k > 3), j=k % 2, proxy=k % 2, stop="stop")
        for p, _, k, _ in d.schedule("train")
    ]
    exposure = report(rows)
    assert exposure["rules"]["program"] == dict(active=512, pairs=16 * 512)
    for r in ["bonus", "rescue"]:
        assert exposure["comparisons"][r + "_vs_program"]["order_groups"] == 512
        assert exposure["comparisons"][r + "_vs_proxy"]["order_groups"] == 0
