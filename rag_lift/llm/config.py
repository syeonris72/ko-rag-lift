"""configs/models.yaml 읽기 → 모델 · 백엔드 설정 객체."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

THINKING_CONTROLS = ("chat_template", "openrouter_reasoning", "no_think_suffix", "none")
# OpenRouter 제공자 라우팅 설정에서 받는 키 (https://openrouter.ai/docs 의 provider routing)
PROVIDER_KEYS = ("order", "only", "ignore", "allow_fallbacks", "quantizations", "require_parameters",
                 "data_collection", "sort")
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
    # OpenRouter 제공자 고정 (결정 006). 요청 본문의 provider 로 그대로 보냄. None 이면 OpenRouter 가 고름
    provider: dict[str, Any] | None = field(default=None, hash=False)

    def __post_init__(self):
        if self.thinking_control not in THINKING_CONTROLS:
            raise ValueError(f"{self.alias}: thinking_control={self.thinking_control!r} (허용: {THINKING_CONTROLS})")
        if self.provider is not None:
            if not isinstance(self.provider, dict) or not self.provider:
                raise ValueError(f"{self.alias}: provider 는 비어 있지 않은 표(dict)여야 함")
            unknown = sorted(set(self.provider) - set(PROVIDER_KEYS))
            if unknown:
                raise ValueError(f"{self.alias}: provider 에 모르는 키 {unknown} (허용: {PROVIDER_KEYS})")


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
        if m.provider is not None and m.backend != "openrouter":
            raise ValueError(f"{m.alias}: provider 고정은 openrouter 백엔드에서만 씀 (지금 '{m.backend}')")
    defaults = LLMDefaults(**raw.get("defaults", {}))
    return ModelsConfig(backends=backends, models=models, defaults=defaults)


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelsConfig:
    with open(path, encoding="utf-8") as f:
        return parse_models_config(yaml.safe_load(f))


def supports_thinking(spec: ModelSpec) -> bool:
    """thinking 을 켤 수 있는 모델인지. thinking_control=none (예: Gemma 3) 은 켤 방법이 없음."""
    return spec.thinking_control != "none"


def thinking_request_options(
    spec: ModelSpec, enabled: bool = False, budget: int | None = None
) -> dict[str, Any]:
    """thinking 켜기 · 끄기용 extra_body. no_think_suffix · none 은 요청 본문 변경 없음.

    enabled=True 는 예산 맞춤 구조(S1-B · S2-B)에서만 씀. budget 은 OpenRouter reasoning.max_tokens
    로만 전달되고, vLLM(chat_template)은 예산 지정이 없어 전체 max_tokens 로만 상한을 둠.
    """
    if enabled and not supports_thinking(spec):
        raise ValueError(f"{spec.alias}: thinking_control=none 이라 thinking 을 켤 수 없음")
    if spec.thinking_control == "chat_template":
        return {"chat_template_kwargs": {"enable_thinking": bool(enabled)}}
    if spec.thinking_control == "openrouter_reasoning":
        opts: dict[str, Any] = {"enabled": bool(enabled)}
        if enabled and budget:
            opts["max_tokens"] = int(budget)
        return {"reasoning": opts}
    return {}


def provider_request_options(spec: ModelSpec) -> dict[str, Any]:
    """OpenRouter 제공자 고정용 extra_body. provider 가 없으면 빈 dict."""
    return {"provider": dict(spec.provider)} if spec.provider else {}


def apply_no_think_suffix(spec: ModelSpec, messages: list[dict], enabled: bool = False) -> list[dict]:
    """no_think_suffix 방식이면 마지막 user 메시지 끝에 /no_think 추가 (원본 목록은 그대로).

    thinking 을 켠 호출(enabled=True)에는 붙이지 않음 (Qwen3 기본값이 thinking 켜짐).
    """
    if spec.thinking_control != "no_think_suffix" or enabled:
        return messages
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            m["content"] = str(m["content"]) + NO_THINK_SUFFIX
            break
    return out
