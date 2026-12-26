"""S3 (다중 에이전트 RAG, MARO C 단순화 · 지식 그래프 없음).

계획 → 하위 질문별 검색 · 초안(병렬) → 선택 → 종합 → 검증. 호출 5~7회.
형식 실패 대체 규칙
- 계획 실패 → 원래 질문 하나로 진행
- 선택 실패 → 초안 · 근거 전부 사용
- 검증 실패 → 종합 단계의 답 유지
"""
from __future__ import annotations

import asyncio

from .base import MULTI_CONTEXT_MAX_CHARS, Ctx, EvidencePool, T_ANSWER, T_JUDGE
from .parsing import cited_numbers, parse_answer, parse_plan, parse_selection, parse_verdict

MAX_SUB_QUESTIONS = 3
NO_EVIDENCE = "근거 없음"


async def run_s3(ctx: Ctx):
    item = ctx.run.item
    question = item["question"]
    L = ctx.limits

    # 1. 계획
    subs, _ = await ctx.ask("s3_plan", ctx.prompts.render("s3_plan", question=question),
                            lambda t: parse_plan(t, MAX_SUB_QUESTIONS),
                            temperature=T_JUDGE, max_tokens=L.plan)
    if not subs:
        subs = [item.get("meta", {}).get("stem") or question]
        ctx.result.fallbacks.append("s3_plan:question_as_sub")

    # 2. 하위 질문별 검색 (순서대로, 번호 고정) → 초안 (병렬)
    ev = EvidencePool()
    per_sub = []
    for i, sq in enumerate(subs, start=1):
        hits = ctx.retrieve(sq, f"s3_search{i}")
        ev.add(hits, round_no=i)
        per_sub.append(hits)

    async def draft(i: int, sq: str, hits: list) -> str:
        text = ctx.prompts.render("s3_draft", question=question, sub_question=sq, evidence=ev.format(hits))
        out, raw = await ctx.ask(f"s3_draft{i}", text, lambda t: t.strip() or None,
                                 temperature=T_ANSWER, max_tokens=L.draft)
        return out or raw

    drafts = await asyncio.gather(*(draft(i, sq, h) for i, (sq, h) in enumerate(zip(subs, per_sub), start=1)))
    drafts_text = "\n\n".join(
        f"[초안 {i}] 하위 질문: {sq}\n{d}" for i, (sq, d) in enumerate(zip(subs, drafts), start=1)
    )

    # 3. 선택
    sel, _ = await ctx.ask("s3_select", ctx.prompts.render("s3_select", question=question, drafts=drafts_text),
                           parse_selection, temperature=T_JUDGE, max_tokens=L.select)
    if sel is None:
        ctx.result.fallbacks.append("s3_select:use_all")
        d_idx, e_nums = list(range(1, len(drafts) + 1)), []
    else:
        d_idx = [i for i in dict.fromkeys(sel[0]) if 1 <= i <= len(drafts)]
        e_nums = sel[1]
        if not d_idx:
            ctx.result.fallbacks.append("s3_select:no_valid_draft_use_all")
            d_idx = list(range(1, len(drafts) + 1))
    chosen_hits = ev.by_numbers(e_nums)
    if not chosen_hits:
        cited = [n for i in d_idx for n in cited_numbers(drafts[i - 1])]
        chosen_hits = ev.by_numbers(cited) or list(ev.hits)
        ctx.result.fallbacks.append("s3_select:evidence_from_citations" if cited else "s3_select:all_evidence")
    shown, dropped = ev.capped(chosen_hits, MULTI_CONTEXT_MAX_CHARS)
    ctx.result.evidence_dropped = dropped
    return await synth_and_verify(ctx, ev, shown, chosen_drafts_text(subs, drafts, d_idx), d_idx)


def chosen_drafts_text(subs: list[str], drafts: list[str], d_idx: list[int]) -> str:
    return "\n\n".join(f"[초안 {i}] 하위 질문: {subs[i - 1]}\n{drafts[i - 1]}" for i in d_idx)


async def synth_and_verify(ctx: Ctx, ev: EvidencePool, shown: list, drafts_text: str, d_idx: list[int]):
    """종합 → 검증 → 최종 답. 확인 실험(structures/replay.py)도 같은 코드를 씀."""
    question = ctx.run.item["question"]
    L = ctx.limits
    ev_text = ev.format(shown)

    # 4. 종합
    synth_ans, synth_text = await ctx.ask(
        "s3_synth", ctx.prompts.render("s3_synth", evidence=ev_text, drafts=drafts_text, question=question),
        parse_answer, temperature=T_ANSWER, max_tokens=L.synth,
    )

    # 5. 검증
    verdict, _ = await ctx.ask(
        "s3_verify", ctx.prompts.render("s3_verify", evidence=ev_text, question=question, answer=synth_text),
        parse_verdict, temperature=T_JUDGE, max_tokens=L.verify,
    )
    final = synth_ans
    if verdict is None:
        ctx.result.fallbacks.append("s3_verify:keep_synth")
    elif verdict["verdict"] == "수정" or synth_ans is None:
        final = verdict["answer"]
    ctx.result.steps.append({"step": "s3_final", "synth": synth_ans, "verify": verdict, "final": final,
                             "chosen_drafts": d_idx, "evidence_shown": [ev.number[h.pid] for h in shown]})
    return ctx.finish(final)
