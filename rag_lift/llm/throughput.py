"""vLLM 처리량 측정: 동시 요청 수를 유지하며 정해진 시간 동안의 입력 · 출력 tok/s 를 잼.

방법
- 동시 요청 c 개를 계속 채워 둠 (끝나면 바로 다음 요청). 준비 시간 뒤 window 초만 집계하고, 진행 중인 요청은 끝까지 받음
- 입력 토큰: 첫 토큰이 나온 때(프리필 끝)에 집계. 출력 토큰: 첫 토큰 ~ 끝 사이에 고르게 나눠 집계
- 요청마다 앞에 다른 표식을 붙여 프리픽스 캐시로 입력 처리량이 부풀지 않게 함
- 스트리밍으로 받아 RunPod 프록시의 100초 제한을 피하고 첫 토큰 지연(TTFT)도 잼

작업 종류
- mixed  : 실험의 실제 요청 (실행 기록 calls.jsonl) → T1 시간 추정의 기준
- prefill: 같은 요청, 출력 1 토큰 → 입력 처리량 상한
- decode : 짧은 입력, 출력 256 토큰 고정 → 출력 처리량 상한
"""
from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

WORKLOADS = ("mixed", "prefill", "decode")
DECODE_TOKENS = 256


@dataclass
class Sample:
    start: float
    first: float
    end: float
    prompt_tokens: int
    completion_tokens: int


def requests_from_calls(path: str | Path, model_name: str, *, limit: int = 400, seed: int = 20261213) -> list[dict]:
    """실행 기록에서 그 모델의 성공한 요청만 무작위 표본으로."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("ok") and r.get("model_name") == model_name:
                out.append(r["request"])
    random.Random(seed).shuffle(out)
    return out[:limit]


def make_request(base: dict, workload: str) -> dict:
    """프리픽스 캐시를 피하는 표식을 붙인 스트리밍 요청."""
    tag = f"[측정 {uuid.uuid4().hex}] "
    extra = dict(base.get("extra_body") or {})
    if workload == "decode":
        messages, max_tokens = [{"role": "user", "content": tag + "한국의 사계절을 자세히 설명하십시오."}], DECODE_TOKENS
        extra["ignore_eos"] = True
    else:
        messages = [dict(m) for m in base["messages"]]
        messages[0]["content"] = tag + str(messages[0]["content"])
        max_tokens = 1 if workload == "prefill" else base["max_tokens"]
    return {"model": base["model"], "messages": messages, "temperature": base.get("temperature", 0.1),
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}, "extra_body": extra}


async def _send(client: Any, req: dict) -> Sample:
    t0 = time.perf_counter()
    first = usage = None
    stream = await client.chat.completions.create(**req)
    async for chunk in stream:
        if first is None and chunk.choices:
            first = time.perf_counter()
        if getattr(chunk, "usage", None):
            usage = chunk.usage
    end = time.perf_counter()
    if usage is None:
        raise RuntimeError("스트리밍 응답에 usage 없음")
    return Sample(t0, first or end, end, usage.prompt_tokens, usage.completion_tokens)


def summarize(samples: Iterable[Sample], a: float, b: float) -> dict[str, Any]:
    """[a, b) 구간의 처리량."""
    samples = list(samples)
    done = [s for s in samples if a <= s.end < b]
    inp = sum(s.prompt_tokens for s in samples if a <= s.first < b)
    out = 0.0
    for s in samples:
        dur = s.end - s.first
        if dur <= 0:
            out += s.completion_tokens if a <= s.end < b else 0
        else:
            out += s.completion_tokens * max(0.0, min(s.end, b) - max(s.first, a)) / dur
    ttft = [s.first - s.start for s in samples if a <= s.first < b]
    lat = [s.end - s.start for s in done]
    q = lambda v, p: round(float(np.percentile(v, p)), 3) if v else None  # noqa: E731
    return {"window_s": round(b - a, 2), "requests": len(done), "requests_per_s": round(len(done) / (b - a), 3),
            "input_tok_s": round(inp / (b - a), 1), "output_tok_s": round(out / (b - a), 1),
            "ttft_p50_s": q(ttft, 50), "ttft_p95_s": q(ttft, 95), "latency_p50_s": q(lat, 50), "latency_p95_s": q(lat, 95)}


async def measure(client: Any, bases: list[dict], workload: str, concurrency: int, *, warmup_s: float = 5.0,
                  window_s: float = 20.0, max_errors: int = 5) -> dict[str, Any]:
    if workload not in WORKLOADS:
        raise ValueError(f"workload 는 {WORKLOADS} 중 하나")
    if not bases:
        raise ValueError("측정에 쓸 요청이 없음")
    samples: list[Sample] = []
    errors: list[str] = []
    t0 = time.perf_counter()
    a, b = t0 + warmup_s, t0 + warmup_s + window_s
    n = 0

    async def worker() -> None:
        nonlocal n
        while time.perf_counter() < b and len(errors) < max_errors:
            base = bases[n % len(bases)]
            n += 1
            try:
                samples.append(await _send(client, make_request(base, workload)))
            except Exception as e:
                errors.append(f"{type(e).__name__}: {str(e)[:200]}")

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    if len(errors) >= max_errors:
        raise RuntimeError(f"오류 {len(errors)}건으로 측정 중단 (마지막: {errors[-1]})")
    return {"workload": workload, "concurrency": concurrency, **summarize(samples, a, b), "errors": len(errors)}
