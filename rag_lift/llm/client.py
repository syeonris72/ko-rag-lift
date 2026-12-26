"""OpenAI 호환 생성 클라이언트 (OpenRouter · vLLM 공용, base_url 만 다름).

- thinking 모드 끄기: configs/models.yaml 의 thinking_control
- 토큰 수: 응답 usage 우선, 없으면 토크나이저로 계산 (token_source 로 표시)
- 재시도: 네트워크 · 타임아웃 · 429 · 5xx 오류 · 빈 응답(choices 없음) 최대 max_retries 회, 지수 대기. 시도마다 로그 1줄
- 동시 요청: 백엔드별 asyncio 세마포어 (기본 8)
- 제공자 고정: models.yaml 의 provider 를 OpenRouter 요청 본문에 넣고, 실제로 응답한 제공자를 기록 (결정 006)
"""
from __future__ import annotations

import asyncio
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import openai

from .calllog import CallLogger
from .config import (
    ModelsConfig,
    ModelSpec,
    apply_no_think_suffix,
    provider_request_options,
    thinking_request_options,
)
from .tokens import TokenCounter


class EmptyResponseError(Exception):
    """HTTP 는 성공했지만 choices 가 비어 있는 응답 (제공자 오류가 본문에 담겨 온 경우 등)."""


RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    openai.APIConnectionError,  # APITimeoutError 포함
    openai.RateLimitError,
    openai.InternalServerError,
    EmptyResponseError,
)

THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_think(text: str) -> tuple[str, str]:
    """응답 본문에서 <think>…</think> 블록 분리 → (답변, thinking 내용).

    - 짝이 맞는 블록은 모두 thinking
    - 여는 태그 없이 </think> 만 있으면 (채팅 템플릿이 <think> 를 프롬프트에 넣은 경우) 그 앞까지 thinking
    - 닫는 태그 없이 <think> 만 있으면 (출력 상한에서 잘린 경우) 그 뒤 전부 thinking
      → thinking 안의 "정답: X" 를 답으로 잘못 읽지 않게 함
    """
    text = text or ""
    thoughts = THINK_BLOCK.findall(text)
    rest = THINK_BLOCK.sub("", text)
    if "</think>" in rest:
        before, _, rest = rest.rpartition("</think>")
        thoughts.insert(0, before)
    if "<think>" in rest:
        rest, _, after = rest.partition("<think>")
        thoughts.append(after)
    return rest.strip(), "\n".join(t.strip() for t in thoughts if t.strip())


@dataclass
class ChatResult:
    text: str                      # <think> 블록 제거한 답변
    raw_text: str                  # 백엔드가 준 원문
    prompt_tokens: int
    completion_tokens: int
    token_source: str              # usage | tokenizer | estimate
    reasoning_tokens: int | None   # usage.completion_tokens_details.reasoning_tokens (있으면)
    thinking_leak: bool            # thinking 을 껐는데 추론 내용이 나왔는지
    finish_reason: str | None
    latency_s: float
    attempts: int
    model: str
    backend: str
    thinking_enabled: bool = False  # 이 호출에서 thinking 을 켰는지 (S1-B · S2-B)
    thinking_text: str = ""         # <think> 블록 또는 reasoning 필드 내용
    served_provider: str | None = None  # 실제로 응답한 제공자 (OpenRouter 응답의 provider, 없으면 None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMClient:
    """모델 하나에 대한 생성 클라이언트. `openai_client` 는 AsyncOpenAI 또는 같은 인터페이스의 모의 객체."""

    spec: ModelSpec
    openai_client: Any
    logger: CallLogger
    semaphore: asyncio.Semaphore
    token_counter: TokenCounter
    prompt_version: str = "v1"
    max_retries: int = 3
    retry_base_s: float = 1.0
    sleep: Callable[[float], Any] = field(default=asyncio.sleep, repr=False)

    async def chat(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        step: str,
        run_key: str,
        log_extra: dict[str, Any] | None = None,
        thinking: bool = False,
        thinking_budget: int | None = None,
    ) -> ChatResult:
        """thinking=False 가 기본 (설계서 3.3). True 는 S1-B · S2-B 처럼 예산을 맞춘 구조에서만."""
        sent_messages = apply_no_think_suffix(self.spec, messages, enabled=thinking)
        extra_body = {
            **thinking_request_options(self.spec, enabled=thinking, budget=thinking_budget),
            **provider_request_options(self.spec),
        }
        request = {
            "model": self.spec.name,
            "messages": sent_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_body:
            request["extra_body"] = extra_body

        attempt = 0
        while True:
            attempt += 1
            t0 = time.perf_counter()
            async with self.semaphore:
                try:
                    resp = await self.openai_client.chat.completions.create(**request)
                    if not getattr(resp, "choices", None):
                        raise EmptyResponseError(f"choices 없음 (error={getattr(resp, 'error', None)!r})")
                    error = None
                except RETRYABLE_ERRORS as e:
                    resp, error = None, e
            latency = time.perf_counter() - t0

            if error is not None:
                self._log(run_key, step, request, attempt, latency, error=error, log_extra=log_extra)
                if attempt > self.max_retries:
                    raise error
                delay = self.retry_base_s * 2 ** (attempt - 1) * (1 + random.random() * 0.25)
                await self.sleep(delay)
                continue

            result = self._parse(resp, sent_messages, extra_body, latency, attempt, thinking)
            self._log(run_key, step, request, attempt, latency, result=result, log_extra=log_extra,
                      thinking=thinking)
            return result

    # ------------------------------------------------------------------
    def _parse(self, resp, messages, extra_body, latency, attempt, thinking=False) -> ChatResult:
        choice = resp.choices[0]
        msg = choice.message
        raw = msg.content or ""
        text, think_inline = strip_think(raw)
        # OpenRouter 는 추론 내용을 message.reasoning 으로 따로 줄 수 있음
        reasoning_field = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""

        usage = getattr(resp, "usage", None)
        reasoning_tokens = None
        if usage is not None and usage.prompt_tokens is not None and usage.completion_tokens is not None:
            pt, ct, source = usage.prompt_tokens, usage.completion_tokens, "usage"
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None) if details else None
        else:
            pt, s1 = self.token_counter.count_prompt(messages, extra_body)
            ct, s2 = self.token_counter.count_text(raw + reasoning_field)
            source = "estimate" if "estimate" in (s1, s2) else "tokenizer"

        thought = "\n".join(t for t in (think_inline, str(reasoning_field).strip()) if t)
        # thinking 을 켠 호출에서는 추론 내용이 나오는 게 정상이므로 leak 아님
        leak = (not thinking) and (bool(thought) or bool(reasoning_tokens))
        return ChatResult(
            text=text,
            raw_text=raw,
            prompt_tokens=pt,
            completion_tokens=ct,
            token_source=source,
            reasoning_tokens=reasoning_tokens,
            thinking_leak=leak,
            finish_reason=getattr(choice, "finish_reason", None),
            latency_s=round(latency, 4),
            attempts=attempt,
            model=self.spec.alias,
            backend=self.spec.backend,
            thinking_enabled=thinking,
            thinking_text=thought,
            served_provider=getattr(resp, "provider", None),
        )

    def _log(self, run_key, step, request, attempt, latency, *, result=None, error=None, log_extra=None,
             thinking=False):
        rec: dict[str, Any] = {
            "run_key": run_key,
            "step": step,
            "model": self.spec.alias,
            "model_name": self.spec.name,
            "backend": self.spec.backend,
            "prompt_version": self.prompt_version,
            "thinking_control": self.spec.thinking_control,
            "thinking_enabled": thinking,
            "provider_pin": self.spec.provider,
            "attempt": attempt,
            "ok": error is None,
            "latency_s": round(latency, 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request": request,
        }
        if result is not None:
            rec.update(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                token_source=result.token_source,
                reasoning_tokens=result.reasoning_tokens,
                thinking_leak=result.thinking_leak,
                finish_reason=result.finish_reason,
                served_provider=result.served_provider,
                response=result.text,
                response_raw=result.raw_text,
            )
            if thinking:
                rec["response_thinking"] = result.thinking_text
        if error is not None:
            rec.update(error_type=type(error).__name__, error=str(error)[:500])
        if log_extra:
            rec.update(log_extra)
        self.logger.write(rec)


class LLMFactory:
    """설정에서 모델 클라이언트 생성. 같은 백엔드는 AsyncOpenAI · 세마포어 공유."""

    def __init__(
        self,
        config: ModelsConfig,
        logger: CallLogger,
        *,
        prompt_version: str = "v1",
        concurrency: int | None = None,
        openai_client_factory: Callable[[str], Any] | None = None,
    ):
        self.config = config
        self.logger = logger
        self.prompt_version = prompt_version
        self.concurrency = concurrency or config.defaults.concurrency
        self._client_factory = openai_client_factory or self._make_openai_client
        self._clients: dict[str, Any] = {}
        self._sems: dict[str, asyncio.Semaphore] = {}

    def _make_openai_client(self, backend: str):
        b = self.config.backends[backend]
        return openai.AsyncOpenAI(
            base_url=b.resolve_base_url(),
            api_key=b.resolve_api_key(),
            max_retries=0,  # 재시도는 LLMClient 가 직접 (시도마다 로그)
            timeout=self.config.defaults.timeout_s,
        )

    def get(self, alias: str) -> LLMClient:
        spec = self.config.model(alias)
        if spec.backend not in self._clients:
            self._clients[spec.backend] = self._client_factory(spec.backend)
            self._sems[spec.backend] = asyncio.Semaphore(self.concurrency)
        return LLMClient(
            spec=spec,
            openai_client=self._clients[spec.backend],
            logger=self.logger,
            semaphore=self._sems[spec.backend],
            token_counter=TokenCounter(spec.tokenizer),
            prompt_version=self.prompt_version,
            max_retries=self.config.defaults.max_retries,
            retry_base_s=self.config.defaults.retry_base_s,
        )
