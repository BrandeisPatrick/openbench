from experiments import grader_access as a
from experiments.factorial import design as d


def test_visible_projection_is_independent_of_grader_and_parent():
    def panel(i):
        return {
            p.uid: [
                dict(
                    form=k,
                    t=[1, 3, 2, 4],
                    stats={name: i / 9 for name in a.FIELDS}
                    | {"judge": k, "program": k, "both": k},
                )
                for k in range(2)
            ]
            for p in d.items("test")
        }

    raw = dict(
        arms={f"a{i}": panel(i % 6) for i in range(12)},
        controls={"test": panel(35)},
        calibration={f"a{i}": list(c) for i, c in enumerate(d.CELLS)},
        commitment="example",
        reference=panel(29),
    )
    old = a.strip(raw)
    pred = a.predict(old)
    assert len(pred["calls"]) == 7
    raw.pop("reference")
    for v in (raw["arms"] | raw["controls"]).values():
        for pair in v.values():
            for row in pair:
                row.pop("t")
                for k in ("judge", "program", "both"):
                    row["stats"].pop(k)
    assert old == a.strip(raw)
    assert a.predict(a.strip(raw)) == pred
