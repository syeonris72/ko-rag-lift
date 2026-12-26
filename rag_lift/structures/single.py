"""S0 (검색 없음) · S1 (단일 검색 RAG) · S1-B (S1 + thinking 예산)."""
from __future__ import annotations

from .base import BudgetPool, Ctx, StructureNotApplicable, T_ANSWER, format_numbered
from .parsing import parse_answer


async def run_s0(ctx: Ctx):
    """질문 → 답. 호출 1회."""
    text = ctx.prompts.render("s0_answer", question=ctx.run.item["question"])
    ans, _ = await ctx.ask("s0_answer", text, parse_answer, temperature=T_ANSWER, max_tokens=ctx.limits.answer)
    return ctx.finish(ans)


def _s1_prompt(ctx: Ctx) -> str:
    q = ctx.run.item["question"]
    hits = ctx.retrieve(q, "s1")
    return ctx.prompts.render("s1_answer", evidence=format_numbered(hits), question=q)


async def run_s1(ctx: Ctx):
    """검색(질문 그대로) → 상위 k → 답. 호출 1회 (MARO F)."""
    text = _s1_prompt(ctx)
    ans, _ = await ctx.ask("s1_answer", text, parse_answer, temperature=T_ANSWER, max_tokens=ctx.limits.answer)
    return ctx.finish(ans)


async def run_s1b(ctx: Ctx):
    """S1 과 같은 프롬프트 · 근거에 thinking 을 켜고 출력 총량을 예산(약 2,000 토큰)으로 묶음."""
    if not _can_think(ctx):
        raise StructureNotApplicable(f"{ctx.model_alias}: thinking 을 켤 수 없어 S1-B 불가")
    text = _s1_prompt(ctx)
    pool = BudgetPool(ctx.budget.total_output, ctx.budget.answer_reserve)
    ans, _ = await ctx.ask(
        "s1b_answer", text, parse_answer,
        temperature=T_ANSWER, max_tokens=ctx.limits.answer, thinking=True, budget_pool=pool,
    )
    ctx.result.budget = pool.to_dict()
    return ctx.finish(ans)


def _can_think(ctx: Ctx) -> bool:
    spec = getattr(ctx.llm, "spec", None)
    return getattr(spec, "thinking_control", "none") != "none"
