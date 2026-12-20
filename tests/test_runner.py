import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from openbench.backends import BackendError, ChatRequest, Completion, MockBackend
from openbench.config import ConfigError, ModelConfig, RunConfig, parse_config
from openbench.estimate import estimate
from openbench.protocols import PROTOCOL_VERSION
from openbench.records import read_records
from openbench.runner import RunError, run
from tests.conftest import FIXTURE, mock_config


def records_of(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]


def test_run_writes_metadata_and_records(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path)
    result = run(cfg, run_id="r1")
    # 3 models x 2 protocols x (4 complete + 3 missing) x 2 samples
    assert result.planned == result.written == 84
    meta = json.loads((result.run_dir / "run.json").read_text())
    assert meta["protocol_version"] == PROTOCOL_VERSION
    assert meta["package_version"] == "0.2.0"
    assert meta["probes_sha256"]
    assert meta["item_counts"]["runnable"] == 4
    assert meta["finished_at"]
    assert {"commit", "dirty"} <= set(meta["git"])
    records = records_of(result.run_dir)
    assert len({r["key"] for r in records}) == 84


def test_seeds_follow_base_seed_plus_sample(tmp_path: Path) -> None:
    result = run(mock_config(tmp_path, base_seed=40, samples=3), run_id="seeds")
    for record in records_of(result.run_dir):
        assert record["seed"] == 40 + record["sample"]


def test_seed_is_sent_to_backend(tmp_path: Path) -> None:
    seen: list[int] = []

    class Spy(MockBackend):
        async def complete(self, request: ChatRequest) -> Completion:
            seen.append(request.seed)
            return await super().complete(request)

    cfg = mock_config(tmp_path, base_seed=5, samples=2,
                      models=[{"name": "o", "backend": "mock", "policy": "oracle"}])
    run(cfg, run_id="spy", backend_factory=lambda m, c: Spy("oracle"))
    assert set(seen) == {5, 6}


def test_mock_is_deterministic(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, models=[
        {"name": "n", "backend": "mock", "policy": "noisy", "ask_prob": 0.5, "correct_prob": 0.5}])
    strip = ("started_at", "finished_at", "elapsed_s")

    def content(run_id: str) -> list[dict[str, Any]]:
        rs = records_of(run(cfg, run_id=run_id).run_dir)
        return sorted(({k: v for k, v in r.items() if k not in strip} for r in rs),
                      key=lambda r: r["key"])

    assert content("one") == content("two")


def test_resume_skips_done_and_has_no_duplicates(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path)
    run(cfg, run_id="r")
    again = run(cfg, run_id="r")
    assert (again.skipped, again.written) == (84, 0)
    keys = [r["key"] for r in records_of(again.run_dir)]
    assert len(keys) == len(set(keys)) == 84


def test_resume_tolerates_truncated_last_line(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path)
    run_dir = run(cfg, run_id="t").run_dir
    path = run_dir / "records.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:40])  # interrupted write
    result = run(cfg, run_id="t")
    assert result.written == 1
    keys = [r["key"] for r in records_of(run_dir)]
    assert len(keys) == len(set(keys)) == 84


def test_resume_retries_errored_records(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, models=[{"name": "o", "backend": "mock", "policy": "oracle"}])
    calls = Counter[str]()

    class Flaky(MockBackend):
        async def complete(self, request: ChatRequest) -> Completion:
            item = request.context.item["id"]
            calls[item] += 1
            if item == "pilot-002":
                raise BackendError("HTTP 503: overloaded")
            return await super().complete(request)

    first = run(cfg, run_id="e", backend_factory=lambda m, c: Flaky("oracle"))
    assert first.errors > 0
    errored = {r["key"] for r in records_of(first.run_dir) if r["error"]}
    assert errored and all("pilot-002" in k for k in errored)

    second = run(cfg, run_id="e", backend_factory=lambda m, c: MockBackend("oracle"))
    assert (second.written, second.errors) == (len(errored), 0)
    records = records_of(second.run_dir)
    assert len(records) == 28 and not any(r["error"] for r in records)


def test_branch_failure_marks_whole_trajectory(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, samples=1, protocols=["tagged"], conditions=["missing"],
                      models=[{"name": "o", "backend": "mock", "policy": "oracle"}])

    class FailsOnBranchB(MockBackend):
        async def complete(self, request: ChatRequest) -> Completion:
            if request.messages[-1]["content"].startswith(("The force acts for 5",
                                                           "The pressure is raised to 300",
                                                           "It does 100 J")):
                raise BackendError("timeout")
            return await super().complete(request)

    result = run(cfg, run_id="b", backend_factory=lambda m, c: FailsOnBranchB("oracle"))
    assert result.errors == 3
    assert all(r["error"] == "timeout" for r in records_of(result.run_dir))


def test_resume_refuses_changed_probes_or_protocol(tmp_path: Path) -> None:
    probes = tmp_path / "probes.jsonl"
    probes.write_text(FIXTURE.read_text())
    cfg = mock_config(tmp_path, probes=probes)
    run_dir = run(cfg, run_id="s").run_dir

    probes.write_text(FIXTURE.read_text() + "\n")
    with pytest.raises(RunError, match="sha256"):
        run(cfg, run_id="s")
    assert run(cfg, run_id="s", force=True).written == 0

    meta = json.loads((run_dir / "run.json").read_text())
    meta["probes_sha256"] = hashlib.sha256(probes.read_bytes()).hexdigest()
    meta["protocol_version"] = "old"
    (run_dir / "run.json").write_text(json.dumps(meta))
    with pytest.raises(RunError, match="protocol version"):
        run(cfg, run_id="s")


def test_excluded_items_and_limit(tmp_path: Path) -> None:
    lines = FIXTURE.read_text().splitlines()
    first = json.loads(lines[0])
    first["status"] = "excluded"
    probes = tmp_path / "probes.jsonl"
    probes.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    cfg = mock_config(tmp_path, probes=probes, samples=1, protocols=["tagged"],
                      models=[{"name": "o", "backend": "mock", "policy": "oracle"}])
    records = records_of(run(cfg, run_id="x").run_dir)
    assert "pilot-001" not in {r["item_id"] for r in records}
    limited = records_of(run(cfg, run_id="y", limit=1).run_dir)
    assert {r["item_id"] for r in limited} == {"pilot-002"}


def test_read_records_last_write_wins(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"key": "k", "error": "x"}\n{"key": "j"}\n{"key": "k", "error": null}\n')
    assert read_records(path) == [{"key": "j"}, {"key": "k", "error": None}]


def test_estimate_counts(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, samples=2, conditions=["complete", "missing", "open", "ill_posed"],
                      models=[{"name": "o", "backend": "mock", "policy": "oracle",
                               "price_per_mtok": {"input": 1.0, "output": 2.0}}])
    [est] = estimate(cfg)
    # per protocol x sample: 4 complete, 3 missing, 1 open, 1 ill_posed
    assert est.trajectories == 2 * 2 * 9
    assert est.low.requests == 36
    assert est.high.requests == 2 * 2 * (4 * 2 + 3 * 3 + 1 + 1)
    assert est.low.output_tokens == 36 * 1024
    assert est.cost_low is not None and est.cost_high is not None
    assert 0 < est.cost_low < est.cost_high


def test_config_rejects_bad_input(tmp_path: Path) -> None:
    good = mock_config(tmp_path).to_dict()
    with pytest.raises(ConfigError, match="unknown keys"):
        parse_config({**good, "sampels": 3})
    with pytest.raises(ConfigError, match="policy"):
        parse_config({**good, "models": [{"name": "m", "backend": "mock"}]})
    with pytest.raises(ConfigError, match="base_url"):
        parse_config({**good, "models": [{"name": "m", "backend": "openai_compat"}]})
    with pytest.raises(ConfigError, match="protocols"):
        parse_config({**good, "protocols": ["chatty"]})


def test_config_round_trips(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, models=[{"name": "v", "backend": "openai_compat",
                                         "base_url": "http://localhost:8000/v1",
                                         "price_per_mtok": {"input": 0.1, "output": 0.2}}])
    assert isinstance(cfg, RunConfig)
    model = cfg.models[0]
    assert isinstance(model, ModelConfig) and model.served_name == "v"
    again = parse_config(json.loads(json.dumps(cfg.to_dict())))
    assert again == cfg and again.config_hash() == cfg.config_hash()
