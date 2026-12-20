"""Planning and executing a run, with resume."""

import asyncio
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openbench import __version__
from openbench.backends import Backend, ChatRequest, Completion, make_backend
from openbench.config import ModelConfig, RunConfig
from openbench.probes import Item, prompt_for, sha256_file, validate_file
from openbench.protocols import PROTOCOL_VERSION
from openbench.records import append_record, read_records, rewrite_records
from openbench.trajectory import Sampling, Trajectory, run_trajectory


class RunError(RuntimeError):
    pass


def load_items(cfg: RunConfig, limit: int | None = None) -> tuple[Path, list[Item], list[Item]]:
    """Return (probes path, all valid items, runnable items). Errors in the file abort."""
    path = Path(cfg.probes)
    if not path.exists():
        raise RunError(f"probes file not found: {path}")
    validation = validate_file(path)
    if validation.errors:
        shown = "\n  ".join(validation.errors[:20])
        raise RunError(f"{path} has {len(validation.errors)} validation errors:\n  {shown}")
    runnable = [i for i in validation.items if i["status"] != "excluded"]
    return path, validation.items, runnable[:limit] if limit is not None else runnable


def plan(cfg: RunConfig, items: list[Item]) -> list[Trajectory]:
    return [
        Trajectory(model.name, protocol, item, condition, sample, cfg.base_seed + sample)
        for model in cfg.models
        for protocol in cfg.protocols
        for item in items
        for condition in cfg.conditions
        if prompt_for(item, condition) is not None
        for sample in range(cfg.samples)
    ]


class _Limited:
    """Shares one concurrency limit across every backend of a run."""

    def __init__(self, inner: Backend, semaphore: asyncio.Semaphore) -> None:
        self.inner = inner
        self.semaphore = semaphore

    async def complete(self, request: ChatRequest) -> Completion:
        async with self.semaphore:
            return await self.inner.complete(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_run_id(cfg: RunConfig) -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{cfg.config_hash()}"


def _item_counts(all_items: list[Item], runnable: list[Item]) -> dict[str, Any]:
    return {
        "valid": len(all_items),
        "by_status": dict(Counter(i["status"] for i in all_items)),
        "runnable": len(runnable),
        "with_missing_fact": sum("missing_fact" in i for i in runnable),
        "with_open": sum("open" in i for i in runnable),
        "with_ill_posed": sum("ill_posed" in i for i in runnable),
    }


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    planned: int
    skipped: int
    written: int
    errors: int


def _check_resume(meta: dict[str, Any], probes_sha: str, cfg: RunConfig, force: bool) -> None:
    problems = []
    if meta.get("probes_sha256") != probes_sha:
        problems.append("the probes file changed (sha256 differs)")
    if meta.get("protocol_version") != PROTOCOL_VERSION:
        problems.append(
            f"protocol version {meta.get('protocol_version')} != current {PROTOCOL_VERSION}"
        )
    if problems and not force:
        raise RunError("refusing to resume: " + "; ".join(problems) + " (use --force)")
    for problem in problems:
        print(f"warning: --force: {problem}", file=sys.stderr)
    if meta.get("config_hash") != cfg.config_hash():
        print("warning: config differs from run.json; run.json keeps the original",
              file=sys.stderr)


def run(
    cfg: RunConfig,
    *,
    run_id: str | None = None,
    limit: int | None = None,
    force: bool = False,
    backend_factory: Callable[[ModelConfig, RunConfig], Backend] = make_backend,
) -> RunResult:
    probes_path, all_items, items = load_items(cfg, limit)
    probes_sha = sha256_file(probes_path)
    run_dir = Path(cfg.output_dir) / (run_id or default_run_id(cfg))
    meta_path, records_path = run_dir / "run.json", run_dir / "records.jsonl"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _check_resume(meta, probes_sha, cfg, force)
        meta.setdefault("resumed_at", []).append(_now())
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_dir.name,
            "config": cfg.to_dict(),
            "config_hash": cfg.config_hash(),
            "probes_sha256": probes_sha,
            "item_counts": _item_counts(all_items, items),
            "limit": limit,
            "protocol_version": PROTOCOL_VERSION,
            "package_version": __version__,
            "git": _git_state(),
            "started_at": _now(),
            "finished_at": None,
        }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Keep only finished records; errored ones and a truncated last line are dropped and
    # their trajectories rerun.
    kept = [r for r in read_records(records_path) if not r.get("error")]
    rewrite_records(records_path, kept)
    done = {r["key"] for r in kept}
    trajectories = plan(cfg, items)
    todo = [t for t in trajectories if t.key not in done]

    errors = asyncio.run(_execute(cfg, todo, records_path, backend_factory))

    meta["finished_at"] = _now()
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return RunResult(run_dir, len(trajectories), len(trajectories) - len(todo), len(todo), errors)


async def _execute(
    cfg: RunConfig,
    todo: list[Trajectory],
    records_path: Path,
    backend_factory: Callable[[ModelConfig, RunConfig], Backend],
) -> int:
    if not todo:
        return 0
    semaphore = asyncio.Semaphore(cfg.concurrency)
    models = {m.name: m for m in cfg.models}
    backends = {name: _Limited(backend_factory(m, cfg), semaphore) for name, m in models.items()}
    sampling = Sampling(cfg.temperature, cfg.top_p, cfg.max_tokens, cfg.instruction_placement)
    errors = 0
    try:
        with records_path.open("a", encoding="utf-8") as handle:
            tasks = [
                run_trajectory(t, backends[t.model], sampling, models[t.model].served_name)
                for t in todo
            ]
            for finished, next_record in enumerate(asyncio.as_completed(tasks), start=1):
                record = await next_record
                append_record(handle, record)
                if record["error"]:
                    errors += 1
                    print(f"error: {record['key']}: {record['error']}", file=sys.stderr)
                if finished % 100 == 0:
                    print(f"{finished}/{len(todo)} trajectories done", file=sys.stderr)
    finally:
        for backend in backends.values():
            await backend.aclose()
    return errors
