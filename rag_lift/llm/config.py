"""configs/models.yaml 읽기 → 모델 · 백엔드 설정 객체."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

THINKING_CONTROLS = ("chat_template", "openrouter_reasoning", "no_think_suffix", "none")
NO_THINK_SUFFIX = " /no_think"


@dataclass(frozen=True)
class BackendSpec:
    name: str
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str | None = None
    api_key_default: str | None = None

    def resolve_base_url(self) -> str:
        if self.base_url:
            return self.base_url
        if self.base_url_env and os.getenv(self.base_url_env):
            return os.environ[self.base_url_env]
        raise RuntimeError(f"백엔드 '{self.name}'의 base_url 없음 (환경변수 {self.base_url_env} 확인)")

    def resolve_api_key(self) -> str:
        key = os.getenv(self.api_key_env) if self.api_key_env else None
        if key:
            return key
        if self.api_key_default is not None:
            return self.api_key_default
        raise RuntimeError(f"백엔드 '{self.name}'의 API 키 없음 (.env 의 {self.api_key_env} 확인)")


@dataclass(frozen=True)
class ModelSpec:
    alias: str                 # 실험에서 쓰는 이름 (run_key 에 들어감)
    backend: str
    name: str                  # 백엔드에 보내는 모델 이름
    tokenizer: str | None = None
    thinking_control: str = "none"

    def __post_init__(self):
        if self.thinking_control not in THINKING_CONTROLS:
            raise ValueError(f"{self.alias}: thinking_control={self.thinking_control!r} (허용: {THINKING_CONTROLS})")


@dataclass(frozen=True)
class LLMDefaults:
    concurrency: int = 8
    max_retries: int = 3
    retry_base_s: float = 1.0
    timeout_s: float = 120.0


@dataclass
class ModelsConfig:
    backends: dict[str, BackendSpec]
    models: dict[str, ModelSpec]
    defaults: LLMDefaults = field(default_factory=LLMDefaults)

    def model(self, alias: str) -> ModelSpec:
        if alias not in self.models:
            raise KeyError(f"models.yaml 에 없는 모델: {alias}")
        return self.models[alias]

    def backend_of(self, alias: str) -> BackendSpec:
        return self.backends[self.model(alias).backend]


def parse_models_config(raw: dict[str, Any]) -> ModelsConfig:
    backends = {k: BackendSpec(name=k, **(v or {})) for k, v in raw.get("backends", {}).items()}
    models = {k: ModelSpec(alias=k, **v) for k, v in raw.get("models", {}).items()}
    for m in models.values():
        if m.backend not in backends:
            raise ValueError(f"{m.alias}: 정의되지 않은 backend '{m.backend}'")
    defaults = LLMDefaults(**raw.get("defaults", {}))
    return ModelsConfig(backends=backends, models=models, defaults=defaults)


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelsConfig:
    with open(path, encoding="utf-8") as f:
        return parse_models_config(yaml.safe_load(f))


def thinking_request_options(spec: ModelSpec) -> dict[str, Any]:
    """thinking 끄기용 extra_body. no_think_suffix · none 은 요청 본문 변경 없음."""
    if spec.thinking_control == "chat_template":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if spec.thinking_control == "openrouter_reasoning":
        return {"reasoning": {"enabled": False}}
    return {}


def apply_no_think_suffix(spec: ModelSpec, messages: list[dict]) -> list[dict]:
    """no_think_suffix 방식이면 마지막 user 메시지 끝에 /no_think 추가 (원본 목록은 그대로)."""
    if spec.thinking_control != "no_think_suffix":
        return messages
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            m["content"] = str(m["content"]) + NO_THINK_SUFFIX
            break
    return out
