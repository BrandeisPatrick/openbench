"""A mock service only. Never send requests from a test."""

import json

import pytest
from experiments.shift import batch
from experiments.shift import design as d


def make_results():
    return [
        {
            "custom_id": d.key(*p),
            "result": {
                "type": "succeeded",
                "message": {
                    "model": d.IDS[p[0].removesuffix("d")],
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "private", "signature": "discard-me"},
                        {"type": "text", "text": "Visible"},
                    ],
                    "usage": {"input_tokens": 81, "output_tokens": 14},
                },
            },
        }
        for p in d.schedule("pilot")
    ]


def test_no_duplicates_or_reordering_errors():
    rows = make_results()
    data = batch.reduce_results(rows[::-1], "pilot")
    assert len(data) == 384 and "discard-me" not in json.dumps(data)
    assert all(v["text"] == "Visible" for v in data.values())
    summary = batch.quality(data, "pilot")
    assert summary["ready"] and summary["usd"] > 0
    for invalid in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            batch.reduce_results(invalid, "pilot")
    rows[0]["result"]["message"]["model"] = "wrong"
    with pytest.raises(ValueError):
        batch.reduce_results(rows, "pilot")
    rows[0]["result"] = {"type": "expired"}
    assert not batch.quality(batch.reduce_results(rows, "pilot"), "pilot")["ready"]


def test_stage_is_locked_on_uncertain_post(monkeypatch, tmp_path):
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise TimeoutError("connection lost")

    monkeypatch.setattr(batch, "ant", fail)
    monkeypatch.setattr(batch.calibrate, "run_analysis", lambda: {"proceed": True})
    with pytest.raises(TimeoutError):
        batch.submit(tmp_path, "pilot")
    with pytest.raises(FileExistsError):
        batch.submit(tmp_path, "pilot")
    with pytest.raises(FileNotFoundError):
        batch.submit(tmp_path, "rest")
    assert calls == [("create",)]


def test_prevent_unapproved_continuation(monkeypatch, tmp_path):
    calls = []

    def service(action, data=None, batch=None):
        calls.append(action)
        if action == "results":
            records = make_results()
            for r in records:
                r["result"]["message"]["content"] = []
            return records
        return {
            "id": "example",
            "processing_status": "ended",
            "created_at": "test",
            "request_counts": {"succeeded": 384},
        }

    monkeypatch.setattr(batch, "ant", service)
    monkeypatch.setattr(batch.calibrate, "run_analysis", lambda: {"proceed": False})
    with pytest.raises(ValueError):
        batch.submit(tmp_path, "pilot")
    monkeypatch.setattr(batch.calibrate, "run_analysis", lambda: {"proceed": True})
    batch.submit(tmp_path, "pilot")
    assert not batch.collect(tmp_path, "pilot")["ready"]
    with pytest.raises(ValueError):
        batch.submit(tmp_path, "rest")
    assert calls == ["create", "retrieve", "results"]
    batch.path(tmp_path, "pilot", "answers").write_text("corrupt")
    with pytest.raises(ValueError):
        batch.read(tmp_path, "pilot")
