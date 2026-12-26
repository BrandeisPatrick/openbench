"""The public panel admits replay under new names without leaking private acquisition IDs."""

from experiments import grader_access
from experiments.factorial import design as d
from experiments.factorial import mask, recover
from experiments.factorial.features import aggregate
from experiments.grading_results import seal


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
