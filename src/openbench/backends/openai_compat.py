"""OpenAI-compatible chat completions over async httpx (vLLM, OpenRouter, ...)."""

import asyncio
import os
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from openbench.backends.base import BackendError, ChatRequest, Completion

RETRY_STATUSES = {408, 429}  # plus every 5xx
MAX_BACKOFF_S = 60.0


def _usage(raw: dict[str, Any] | None) -> dict[str, int]:
    raw = raw or {}
    usage = {k: raw[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
             if isinstance(raw.get(k), int)}
    details = raw.get("completion_tokens_details") or {}
    if isinstance(details.get("reasoning_tokens"), int):
        usage["reasoning_tokens"] = details["reasoning_tokens"]
    return usage


class OpenAICompatBackend:
    def __init__(
        self,
        base_url: str,
        model_id: str,
        *,
        api_key_env: str | None = None,
        timeout_s: float = 120.0,
        max_attempts: int = 5,
        backoff_base_s: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise BackendError(f"environment variable {api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s, transport=transport
        )
        self.model_id = model_id
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), MAX_BACKOFF_S)
            except ValueError:
                pass
        base = self.backoff_base_s * 2 ** (attempt - 1)
        return min(base + random.uniform(0, self.backoff_base_s), MAX_BACKOFF_S)

    async def complete(self, request: ChatRequest) -> Completion:
        payload = {
            "model": self.model_id,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
        }
        last_problem = ""
        for attempt in range(1, self.max_attempts + 1):
            started = time.monotonic()
            retry_after = None
            try:
                response = await self._client.post("/chat/completions", json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_problem = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    return self._parse(response, time.monotonic() - started, attempt)
                last_problem = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRY_STATUSES and response.status_code < 500:
                    raise BackendError(last_problem)
                retry_after = response.headers.get("retry-after")
            if attempt < self.max_attempts:
                await self._sleep(self._delay(attempt, retry_after))
        raise BackendError(f"gave up after {self.max_attempts} attempts; last: {last_problem}")

    @staticmethod
    def _parse(response: httpx.Response, latency_s: float, attempts: int) -> Completion:
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"malformed response: {response.text[:300]}") from exc
        return Completion(
            text=message.get("content") or "",
            finish_reason=choice.get("finish_reason"),
            usage=_usage(body.get("usage")),
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            latency_s=round(latency_s, 3),
            attempts=attempts,
        )
