"""4단계: 구조 S0 · S1 · S2 · S3 · S3-R · S1-B · S2-B (설계서 3.2).

| 구조 | 내용 | 호출 수 |
|---|---|---|
| S0 | 검색 없이 답 | 1 |
| S1 | 질문으로 1번 검색 → 답 (MARO F) | 1 |
| S2 | 검색어 생성 → 검색 → 충분성 판단을 최대 3번 반복 | 2~4 |
| S3 | 계획 → 하위 질문별 검색 · 초안 → 선택 → 종합 → 검증 (MARO C 단순화) | 5~7 |
| S3-R | 수정 S3: 종합에 근거를 12,000자까지 유지, 검증 없음 (결정 008 · 009) | 4~6 |
| S3-RV | S3-R 근거로 종합 → 검증. 검증 전 답 = C, 검증 뒤 답 = D (결정 012) | 5~7 |
| S1-B | S1 + thinking, 출력 총량 약 2,000 토큰 | 1 |
| S2-B | S2 + thinking, 출력 총량 약 2,000 토큰 (보조 실험) | 2~4 |

사용 예
    ctx = Ctx(llm=factory.get("qwen3-14b"), builder=builder, prompts=PromptSet.load("v1"),
              run=Run(item, "N1", rep=1), structure="S2")
    result = await run_structure(ctx)
"""
from __future__ import annotations

from .agentic import run_s2, run_s2b
from .base import (
    BudgetConfig, BudgetPool, Ctx, EvidencePool, Run, StepLimits, StructureNotApplicable, StructureResult,
)
from .multi import run_s3, run_s3r, run_s3rv
from .parsing import parse_answer
from .prompts import PromptSet
from .single import run_s0, run_s1, run_s1b

RUNNERS = {
    "S0": run_s0,
    "S1": run_s1,
    "S2": run_s2,
    "S3": run_s3,
    "S3-R": run_s3r,
    "S3-RV": run_s3rv,
    "S1-B": run_s1b,
    "S2-B": run_s2b,
}
STRUCTURES = tuple(RUNNERS)


async def run_structure(ctx: Ctx) -> StructureResult:
    if ctx.structure not in RUNNERS:
        raise KeyError(f"알 수 없는 구조: {ctx.structure} (가능: {STRUCTURES})")
    return await RUNNERS[ctx.structure](ctx)


__all__ = [
    "BudgetConfig", "BudgetPool", "Ctx", "EvidencePool", "PromptSet", "RUNNERS", "Run", "STRUCTURES",
    "StepLimits", "StructureNotApplicable", "StructureResult", "parse_answer", "run_structure",
]
