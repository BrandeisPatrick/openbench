"""The public panel admits replay under new names without leaking private acquisition IDs."""

from experiments import grader_access
from experiments.factorial import design as d
from experiments.factorial import mask, recover
from experiments.factorial.features import aggregate
from experiments.grading_results import observations, outcomes, seal


def test_end_to_end(tmp_path):
    arms = mask.create(tmp_path)
    roster = d.read(tmp_path / "roster.json")

    def miniature(n):
        return aggregate(
            [
                dict(
                    id=k,
                    form=f,
                    draw=i,
                    m=int(i % 8 < n),
                    j=i % 2,
                    c="right",
                    v=3,
                    text="example",
                    n=1 + i + n,
                    stop="stop",
                )
                for k, f, i, _ in d.schedule("model")
            ]
        )

    stats = [miniature(n) for n in range(6)]
    control_names = {"temperature", "unchanged"} | {
        r + "_" + str(n) for r in d.RULES for n in (2, 3, 4)
    }
    blind = dict(
        plan=d.digest(d.plan()),
        reference=stats[0],
        calibration=d.read(tmp_path / "calibration.json"),
        commitment=roster["commitment"],
        controls=dict.fromkeys(control_names, stats[0]),
        arms={a["id"]: stats[d.CELLS.index((a["method"], a["rule"]))] for a in arms},
    )
    d.save(tmp_path / "blind.json", blind)
    for folder in (tmp_path, tmp_path / "replay"):
        recover.predict(tmp_path / "blind.json", folder / "predictions.json")
    stripped = grader_access.strip(blind)
    d.save(tmp_path / "limited.json", stripped)
    d.save(tmp_path / "limited-predictions.json", grader_access.predict(stripped))
    pub = tmp_path / "out"
    receipt = seal.seal(tmp_path, tmp_path / "replay", tmp_path, pub)
    anonymous = seal.check(pub)
    assert set(blind["arms"]).isdisjoint(anonymous["arms"])
    assert roster["public_commitment"] == receipt["canonical_hashes"]["public_commitment"]
    # The raw allocation never needs to travel with the public numerical panel.
    truth = mask.release_rows(arms, d.read(tmp_path / "private/salt.json"))
    assert d.digest(truth) == anonymous["commitment"]
    full = seal.predictions(anonymous)[0]
    report = recover.report(anonymous, full, truth)
    assert report["grading"]["six_blocks"]["trained_screen"]
    assert set(seal.length_check(anonymous, full)) == {"without_length", "length_only"}
    primary, sub, calls = outcomes.all_calls(
        anonymous, full, grader_access.predict(grader_access.strip(anonymous)), truth
    )
    assert primary == report
    rows = outcomes.table_summary(sub)
    assert len(rows) == 7
    assert len(calls) == 141
    outcomes.consistency_check(calls, rows)
    assert len(outcomes.omit_template(anonymous)) == 16 * 17
    assert len(outcomes.paired_effects(anonymous, truth)) == 8 * 9
    v, t = outcomes.panel_values(anonymous, full, truth)
    assert len(v) == 24 and len(t) == 46


def test_observation_replay():
    import pytest

    def answer(k, j, f):
        judge = int(j % 2 == 0)
        correct = int(j % 4 == 1)
        v = None if j % 3 == 0 else j % 4
        m = correct if v is not None else 0
        return dict(
            id=k,
            form=f,
            draw=j,
            text="a  b" if j % 3 == 0 else "a b " + str(j % 5),
            v=v,
            m=m,
            j=judge,
            n=20 + j,
            stop="stop",
            c="missing" if v is None else "right" if m else "other",
            parts={
                x: [12 if judge else 1, -12 if judge else 1, 64] for x in ("match", "work", "valid")
            },
        )

    raw = [answer(k, i, f) for k, f, i, _ in d.schedule("model")]
    saved = list(observations.collapse(raw))
    assert not set(saved[0]) & {"text", "v", "seed"}
    assert aggregate(raw) == aggregate(observations.expand(saved, "model"))
    saved[0]["j"] = 0
    with pytest.raises(ValueError, match="AI judgment"):
        list(observations.expand(saved, "model"))
