"""S2 (에이전트 RAG) · S2-B (S2 + 출력 총량 예산).

흐름 (README: 검색어 생성 → 검색 → 충분성 판단을 최대 3턴 반복, 호출 2~4회)
1. 검색어 생성 (호출 1)
2. 검색 → 판단: 답하거나 다음 검색어 제시 (호출 1~3)
3. 검색을 3번 다 쓰면 판단 없이 마지막 답 (호출 0~1)
"""
from __future__ import annotations

from .base import (
    MULTI_CONTEXT_MAX_CHARS, BudgetPool, Ctx, EvidencePool, StructureNotApplicable, T_ANSWER, T_JUDGE,
)
from .parsing import parse_answer, parse_query, parse_s2_decision
from .single import _can_think

MAX_SEARCHES = 3


async def run_s2(ctx: Ctx, *, budgeted: bool = False):
    item = ctx.run.item
    question = item["question"]
    pool = BudgetPool(ctx.budget.total_output, ctx.budget.answer_reserve) if budgeted else None
    # S2-B 는 판단 · 답변만 thinking 켬. 검색어 생성에 켜면 한 줄 쓰는 데 예산을 대부분 써 버림 (결정 007)
    think = budgeted
    L = ctx.limits

    def kw(step_max: int, thinking: bool = think) -> dict:
        return {"max_tokens": step_max, "thinking": thinking, "budget_pool": pool}

    # 1. 검색어
    query, _ = await ctx.ask("s2_query", ctx.prompts.render("s2_query", question=question),
                             parse_query, temperature=T_JUDGE, **kw(L.query, thinking=False))
    if not query:
        query = item.get("meta", {}).get("stem") or question
        ctx.result.fallbacks.append("s2_query:question_as_query")

    ev = EvidencePool()
    queries: list[str] = []
    answer = None
    searches = 0
    while True:
        hits = ctx.retrieve(query, f"s2_search{searches + 1}")
        searches += 1
        queries.append(query)
        ev.add(hits, round_no=searches)
        shown, dropped = ev.capped(ev.hits, MULTI_CONTEXT_MAX_CHARS, keep_round=searches)
        ctx.result.evidence_dropped = sorted(set(ctx.result.evidence_dropped) | set(dropped))
        q_text = "\n".join(f"{i}. {q}" for i, q in enumerate(queries, start=1))
        remaining = MAX_SEARCHES - searches
        low_budget = pool is not None and pool.remaining < ctx.budget.min_call

        if remaining <= 0 or low_budget:
            if low_budget and remaining > 0:
                ctx.result.fallbacks.append("s2_decide:skipped_low_budget")
            text = ctx.prompts.render("s2_final", queries=q_text, evidence=ev.format(shown), question=question)
            answer, _ = await ctx.ask("s2_final", text, parse_answer, temperature=T_ANSWER, **kw(L.answer))
            break

        text = ctx.prompts.render("s2_decide", queries=q_text, evidence=ev.format(shown),
                                  question=question, remaining=remaining)
        decision, _ = await ctx.ask("s2_decide", text, parse_s2_decision, temperature=T_ANSWER,
                                    retry_truncated=False, **kw(L.decide))
        if decision is None:
            # 판단 형식이 재시도 후에도 틀리거나 thinking 이 잘림 → 더 검색하지 않고 지금 근거로 마지막 답
            ctx.result.fallbacks.append("s2_decide:forced_final")
            text = ctx.prompts.render("s2_final", queries=q_text, evidence=ev.format(shown), question=question)
            answer, _ = await ctx.ask("s2_final", text, parse_answer, temperature=T_ANSWER, **kw(L.answer))
            break
        kind, value = decision
        if kind == "answer":
            answer = value
            break
        query = value

    if pool is not None:
        ctx.result.budget = pool.to_dict()
    return ctx.finish(answer)


async def run_s2b(ctx: Ctx):
    if not _can_think(ctx):
        raise StructureNotApplicable(f"{ctx.model_alias}: thinking 을 켤 수 없어 S2-B 불가")
    return await run_s2(ctx, budgeted=True)
