"""Mock Batch API to check the additional study's safety and accounting."""

import pytest
from experiments.delivery import design as d
from experiments.delivery import run


def simulated():
    for row in d.order():
        x = d.request(row)
        yield {
            "custom_id": x["custom_id"],
            "result": {
                "type": "succeeded",
                "message": {
                    "model": x["params"]["model"],
                    "content": [{"type": "text", "text": "toy"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 106, "output_tokens": 120},
                },
            },
        }


def test_safe_run(monkeypatch, tmp_path):
    actions = []

    def mock(action, data=None, batch=None):
        actions.append(action)
        if action == "results":
            return list(simulated())[::-1]
        if data is not None:
            assert len(data["requests"]) == 1536
        return {
            "id": "demo",
            "created_at": "2026-01-01",
            "ended_at": "2026-01-01",
            "request_counts": {"succeeded": 1536},
            "processing_status": "ended",
        }

    monkeypatch.setattr(run.batch, "ant", mock)
    dest = tmp_path / "fixture"
    run.submit(dest)
    with pytest.raises(FileExistsError):
        run.submit(dest)
    assert run.collect(dest)["requests"] == 1536
    assert run.collect(dest)["usd"] < d.reserve()
    assert actions == ["create", "retrieve", "results"]
    (dest / "answers.json").write_text("{}")
    with pytest.raises(ValueError):
        run.load(dest)


def test_reject_bad_result_sets():
    rows = list(simulated())
    with pytest.raises(ValueError):
        run.reduce_results(rows[:-1])
    with pytest.raises(ValueError):
        run.reduce_results([*rows, rows[0]])
    rows[0]["result"]["message"]["model"] = "unplanned"
    with pytest.raises(ValueError):
        run.reduce_results(rows)


def test_integer_sign_flips():
    from experiments.delivery.heldout import paired_tail

    assert paired_tail([0, 0, 0]) == 1
    assert paired_tail([1, 2, 0]) == 0.5
    assert paired_tail([1, 1, 1, 1]) == 0.125
    assert paired_tail([1, -1, 2, -2]) == 1
    with pytest.raises(ValueError):
        paired_tail([1.0, 0.5, 0])


def test_two_readers_score_the_same_replies():
    from experiments.delivery import readers

    rows = list(readers.exclusions())
    assert len(rows) == 20
    for row in rows:
        n, primary, strict, extra, reach, open_block, both = row[4:]
        assert n in (96, 384)
        assert primary - strict == extra
        assert both <= min(reach, open_block) <= extra
        assert 0 <= reach + open_block - both <= extra
