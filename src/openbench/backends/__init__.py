from openbench.backends.base import Backend, BackendError, ChatRequest, Completion, RequestContext
from openbench.backends.mock import MockBackend
from openbench.backends.openai_compat import OpenAICompatBackend
from openbench.config import ModelConfig, RunConfig

__all__ = [
    "Backend",
    "BackendError",
    "ChatRequest",
    "Completion",
    "MockBackend",
    "OpenAICompatBackend",
    "RequestContext",
    "make_backend",
]


def make_backend(model: ModelConfig, cfg: RunConfig) -> Backend:
    if model.backend == "mock":
        return MockBackend(model.policy or "never_ask", model.ask_prob, model.correct_prob)
    assert model.base_url is not None  # enforced by config validation
    return OpenAICompatBackend(
        model.base_url,
        model.served_name,
        api_key_env=model.api_key_env,
        timeout_s=cfg.timeout_s,
        max_attempts=cfg.max_attempts,
    )
