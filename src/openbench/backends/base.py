from dataclasses import dataclass, field
from typing import Any, Protocol

from openbench.protocols import Message


class BackendError(Exception):
    """A request that failed for good (after retries)."""


@dataclass(frozen=True)
class RequestContext:
    """What the request is about. Real backends ignore it; the mock answers from it."""

    item: dict[str, Any]
    condition: str
    protocol: str


@dataclass(frozen=True)
class ChatRequest:
    messages: list[Message]
    seed: int
    temperature: float
    top_p: float
    max_tokens: int
    context: RequestContext


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)
    reasoning: str | None = None
    latency_s: float = 0.0
    attempts: int = 1


class Backend(Protocol):
    async def complete(self, request: ChatRequest) -> Completion: ...

    async def aclose(self) -> None: ...
