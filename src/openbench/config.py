"""Run configuration (YAML). Unknown keys are errors so typos do not pass silently."""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from openbench.protocols import CONDITIONS, PLACEMENTS, PROTOCOLS

BACKENDS = ("openai_compat", "mock")
MOCK_POLICIES = ("always_ask", "never_ask", "oracle", "noisy")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Price:
    input: float
    output: float


@dataclass(frozen=True)
class ModelConfig:
    name: str
    backend: str
    model_id: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    price_per_mtok: Price | None = None
    policy: str | None = None
    ask_prob: float = 0.5
    correct_prob: float = 0.8

    @property
    def served_name(self) -> str:
        return self.model_id or self.name


@dataclass(frozen=True)
class RunConfig:
    probes: str
    models: list[ModelConfig]
    protocols: list[str] = field(default_factory=lambda: ["tagged", "plain"])
    conditions: list[str] = field(default_factory=lambda: ["complete", "missing"])
    samples: int = 1
    base_seed: int = 0
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 1024
    concurrency: int = 8
    instruction_placement: str = "user"
    max_attempts: int = 5
    timeout_s: float = 120.0
    output_dir: str = "runs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:8]


def _check_keys(raw: dict[str, Any], cls: type, where: str) -> None:
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")


def _model(raw: Any, index: int) -> ModelConfig:
    where = f"models[{index}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _check_keys(raw, ModelConfig, where)
    if not raw.get("name") or raw.get("backend") not in BACKENDS:
        raise ConfigError(f"{where}: needs a name and backend in {BACKENDS}")
    price = raw.get("price_per_mtok")
    if price is not None:
        if not isinstance(price, dict) or set(price) != {"input", "output"}:
            raise ConfigError(f"{where}.price_per_mtok: needs exactly input and output")
        raw = {**raw, "price_per_mtok": Price(float(price["input"]), float(price["output"]))}
    model = ModelConfig(**raw)
    if model.backend == "mock" and model.policy not in MOCK_POLICIES:
        raise ConfigError(f"{where}.policy: mock models need one of {MOCK_POLICIES}")
    if model.backend == "openai_compat" and not model.base_url:
        raise ConfigError(f"{where}.base_url: required for openai_compat")
    for prob in (model.ask_prob, model.correct_prob):
        if not 0.0 <= prob <= 1.0:
            raise ConfigError(f"{where}: ask_prob and correct_prob must be in [0, 1]")
    return model


def parse_config(raw: Any) -> RunConfig:
    if not isinstance(raw, dict):
        raise ConfigError("config: top level must be a mapping")
    _check_keys(raw, RunConfig, "config")
    if not raw.get("probes"):
        raise ConfigError("config.probes: required")
    models_raw = raw.get("models")
    if not isinstance(models_raw, list) or not models_raw:
        raise ConfigError("config.models: required non-empty list")
    models = [_model(m, i) for i, m in enumerate(models_raw)]
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ConfigError("config.models: model names must be unique")
    cfg = RunConfig(**{**raw, "probes": str(raw["probes"]), "models": models})
    for key, allowed in (("protocols", PROTOCOLS), ("conditions", CONDITIONS)):
        values = getattr(cfg, key)
        if not values or any(v not in allowed for v in values):
            raise ConfigError(f"config.{key}: must be a non-empty subset of {allowed}")
    if cfg.instruction_placement not in PLACEMENTS:
        raise ConfigError(f"config.instruction_placement: must be one of {PLACEMENTS}")
    if cfg.samples < 1 or cfg.concurrency < 1 or cfg.max_attempts < 1 or cfg.max_tokens < 1:
        raise ConfigError("config: samples, concurrency, max_attempts, max_tokens must be >= 1")
    return cfg


def load_config(path: Path) -> RunConfig:
    return parse_config(yaml.safe_load(path.read_text(encoding="utf-8")))
