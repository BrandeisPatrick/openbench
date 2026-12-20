import asyncio
import json
from typing import Any

import httpx
import pytest

from openbench.backends import BackendError, ChatRequest, OpenAICompatBackend, RequestContext

REQUEST = ChatRequest(
    messages=[{"role": "user", "content": "hi"}],
    seed=11,
    temperature=0.7,
    top_p=0.9,
    max_tokens=64,
    context=RequestContext(item={"id": "x"}, condition="complete", protocol="tagged"),
)

OK_BODY = {
    "choices": [{
        "message": {"role": "assistant", "content": "ANSWER: 13 m/s",
                    "reasoning_content": "thinking..."},
        "finish_reason": "stop",
    }],
    "usage": {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42,
              "completion_tokens_details": {"reasoning_tokens": 20}},
}


def make(handler: Any, **kwargs: Any) -> tuple[OpenAICompatBackend, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    backend = OpenAICompatBackend(
        "http://vllm.test/v1/", "org/model", transport=httpx.MockTransport(handler),
        sleep=fake_sleep, **kwargs,
    )
    return backend, sleeps


def complete(backend: OpenAICompatBackend) -> Any:
    async def go() -> Any:
        try:
            return await backend.complete(REQUEST)
        finally:
            await backend.aclose()
    return asyncio.run(go())


def test_payload_and_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=OK_BODY)

    backend, _ = make(handler)
    result = complete(backend)
    [request] = seen
    assert str(request.url) == "http://vllm.test/v1/chat/completions"
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "model": "org/model", "messages": REQUEST.messages, "temperature": 0.7,
        "top_p": 0.9, "max_tokens": 64, "seed": 11,
    }
    assert result.text == "ANSWER: 13 m/s"
    assert result.reasoning == "thinking..."
    assert result.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42,
                            "reasoning_tokens": 20}
    assert result.attempts == 1


def test_429_then_success_retries_with_backoff() -> None:
    statuses = iter([429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json=OK_BODY if status == 200 else {"error": "slow down"})

    backend, sleeps = make(handler, backoff_base_s=0.5)
    result = complete(backend)
    assert result.attempts == 2
    assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.0


def test_retry_after_header_is_honoured() -> None:
    responses = iter([httpx.Response(503, headers={"retry-after": "3"}),
                      httpx.Response(200, json=OK_BODY)])
    backend, sleeps = make(lambda r: next(responses))
    assert complete(backend).attempts == 2
    assert sleeps == [3.0]


def test_timeouts_retry_then_give_up() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    backend, sleeps = make(handler, max_attempts=3)
    with pytest.raises(BackendError, match="gave up after 3 attempts"):
        complete(backend)
    assert len(sleeps) == 2


def test_client_errors_are_not_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(400, json={"error": "bad model"})

    backend, _ = make(handler)
    with pytest.raises(BackendError, match="HTTP 400"):
        complete(backend)
    assert len(calls) == 1


def test_api_key_from_env_is_sent_but_not_leaked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "sk-secret-123")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer sk-secret-123"
        return httpx.Response(500, text="internal")

    backend, _ = make(handler, api_key_env="TEST_KEY", max_attempts=2)
    with pytest.raises(BackendError) as info:
        complete(backend)
    assert "sk-secret-123" not in str(info.value)


def test_missing_env_var_fails_early(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(BackendError, match="NOPE_KEY"):
        OpenAICompatBackend("http://vllm.test/v1", "m", api_key_env="NOPE_KEY")
