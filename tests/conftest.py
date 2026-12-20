import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from openbench.backends import ChatRequest, Completion
from openbench.config import RunConfig, parse_config

FIXTURE = Path(__file__).parent / "fixtures" / "pilot_sample.jsonl"


def fixture_items() -> list[dict[str, Any]]:
    return [json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()]


@pytest.fixture
def items() -> list[dict[str, Any]]:
    return copy.deepcopy(fixture_items())


@pytest.fixture
def cart(items: list[dict[str, Any]]) -> dict[str, Any]:
    return items[0]


class ScriptedBackend:
    """Answers with `script(request)` and keeps every request it saw."""

    def __init__(self, script: Callable[[ChatRequest], str]) -> None:
        self.script = script
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> Completion:
        self.requests.append(request)
        return Completion(text=self.script(request), finish_reason="stop",
                          usage={"prompt_tokens": 10, "completion_tokens": 5})

    async def aclose(self) -> None:
        return None


def mock_config(tmp_path: Path, probes: Path = FIXTURE, **overrides: Any) -> RunConfig:
    raw: dict[str, Any] = {
        "probes": str(probes),
        "protocols": ["tagged", "plain"],
        "conditions": ["complete", "missing"],
        "samples": 2,
        "base_seed": 100,
        "output_dir": str(tmp_path / "runs"),
        "models": [
            {"name": "ask", "backend": "mock", "policy": "always_ask"},
            {"name": "never", "backend": "mock", "policy": "never_ask"},
            {"name": "oracle", "backend": "mock", "policy": "oracle"},
        ],
    }
    raw.update(overrides)
    return parse_config(raw)
