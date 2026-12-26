"""모의(mock) 백엔드: AsyncOpenAI 의 chat.completions.create 와 같은 모양.

API 호출 없이 구조 · 실행기 · 로그를 시험할 때 사용.
- responder(request) -> str | dict : 요청을 받아 응답 본문(또는 {"content", "usage", ...}) 반환. None 이면 choices 가 빈 응답
- fail_times: 처음 n번은 연결 오류를 냄 (재시도 시험)
- with_usage=False: usage 없는 응답 (토크나이저 계산 경로 시험)
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Callable

import openai

try:  # openai 3.x 는 httpx2, 2.x 이하는 httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx


def default_responder(request: dict) -> str:
    return "모의 응답입니다.\n정답: A"


class _Completions:
    def __init__(self, parent: "MockAsyncOpenAI"):
        self.parent = parent

    async def create(self, **request) -> Any:
        p = self.parent
        p.requests.append(request)
        p.in_flight += 1
        p.max_in_flight = max(p.max_in_flight, p.in_flight)
        try:
            if p.delay_s:
                await asyncio.sleep(p.delay_s)
            if p.fail_times > 0:
                p.fail_times -= 1
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://mock/v1/chat/completions"))
            out = p.responder(request)
        finally:
            p.in_flight -= 1
        if out is None:   # 빈 응답 (choices 없음)
            return SimpleNamespace(choices=None, usage=None, model=request["model"], error={"code": 502})
        if isinstance(out, str):
            out = {"content": out}
        content = out["content"]
        usage = out.get("usage")
        if usage is None and p.with_usage:
            pt = sum(len(str(m["content"])) for m in request["messages"]) // 2
            usage = {"prompt_tokens": pt, "completion_tokens": max(1, len(content) // 2)}
        usage_obj = None
        if usage is not None:
            usage_obj = SimpleNamespace(
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                completion_tokens_details=(
                    SimpleNamespace(reasoning_tokens=usage["reasoning_tokens"]) if "reasoning_tokens" in usage else None
                ),
            )
        message = SimpleNamespace(content=content, reasoning=out.get("reasoning"))
        choice = SimpleNamespace(message=message, finish_reason=out.get("finish_reason", "stop"))
        return SimpleNamespace(choices=[choice], usage=usage_obj, model=request["model"], provider=out.get("provider"))


class MockAsyncOpenAI:
    def __init__(
        self,
        responder: Callable[[dict], Any] = default_responder,
        *,
        fail_times: int = 0,
        with_usage: bool = True,
        delay_s: float = 0.0,
    ):
        self.responder = responder
        self.fail_times = fail_times
        self.with_usage = with_usage
        self.delay_s = delay_s
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.chat = SimpleNamespace(completions=_Completions(self))
