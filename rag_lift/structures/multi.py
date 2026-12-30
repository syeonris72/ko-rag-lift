"""S3 (다중 에이전트 RAG, MARO C 단순화 · 지식 그래프 없음).

계획 → 하위 질문별 검색 · 초안(병렬) → 선택 → 종합 → 검증. 호출 5~7회.
형식 실패 대체 규칙
- 계획 실패 → 원래 질문 하나로 진행
- 선택 실패 → 초안 · 근거 전부 사용
- 검증 실패 → 종합 단계의 답 유지

S3-R (수정 S3, 결정 008 의 변형 C · 결정 009)
- 선택까지는 S3 와 같음
- 종합에 선택된 근거를 모두 남기고, 하위 질문별 검색 상위부터 번갈아 12,000자까지 채움
- 검증 단계 없음 → 종합 답이 최종 답. 호출 4~6회, 프롬프트는 S3 와 같은 파일을 씀

S3-RV (결정 012 의 C · D 를 한 번에)
- S3-R 과 같은 근거로 종합한 뒤 S3 와 같은 검증을 거침. 호출 5~7회
- s3_final 의 synth = 검증 전 답 (C, S3-R 과 같은 뜻), final = 검증 뒤 답 (D)
- S3 의 synth · final 이 각각 B · A 이므로, S3 와 S3-RV 두 구조로 A · B · C · D 를 모두 얻음
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .base import MULTI_CONTEXT_MAX_CHARS, Ctx, EvidencePool, T_ANSWER, T_JUDGE
from .parsing import cited_numbers, parse_plan, parse_selection

MAX_SUB_QUESTIONS = 3
NO_EVIDENCE = "근거 없음"
KEEP_MAX_CHARS = 12000      # S1 의 문맥 상한(NoiseConfig.max_chars)과 같음


@dataclass
class Selected:
    """선택 단계까지 끝난 상태 (S3 · S3-R 공통)."""
    pool: EvidencePool
    rounds: list[list[str]]   # 하위 질문별 검색 결과 pid (순위 순)
    shown: list               # 선택된 근거 (번호 순)
    drafts_text: str
    d_idx: list[int]


async def run_s3(ctx: Ctx):
    s = await _plan_to_select(ctx)
    return await synth_and_verify(ctx, s.pool, s.shown, s.drafts_text, s.d_idx)


async def run_s3r(ctx: Ctx):
    return await synth_filled(ctx, await _plan_to_select(ctx))


async def run_s3rv(ctx: Ctx):
    return await verify_filled(ctx, await _plan_to_select(ctx))


def _fill(ctx: Ctx, s: Selected) -> list:
    shown = fill_evidence(s.pool, s.rounds, s.shown, KEEP_MAX_CHARS)
    # 상한으로 빠졌던 조각이 채우기에서 다시 들어올 수 있음
    kept = {h.pid for h in shown}
    ctx.result.evidence_dropped = [p for p in ctx.result.evidence_dropped if p not in kept]
    return shown


async def verify_filled(ctx: Ctx, s: Selected):
    """S3-RV 의 뒷단계: 근거 채움 → 종합 → 검증. 앞단계 재사용(structures/replay.py)도 같은 코드를 씀."""
    return await synth_and_verify(ctx, s.pool, _fill(ctx, s), s.drafts_text, s.d_idx)


async def synth_filled(ctx: Ctx, s: Selected):
    """S3-R 의 뒷단계: 근거 채움 → 종합. 앞단계를 재사용할 때(structures/replay.py)도 같은 코드를 씀."""
    shown = _fill(ctx, s)
    ans, _ = await _synth(ctx, s.pool.format(shown), s.drafts_text)
    ctx.result.steps.append({"step": "s3_final", "synth": ans, "verify": None, "final": ans,
                             "chosen_drafts": s.d_idx, "evidence_shown": [s.pool.number[h.pid] for h in shown]})
    return ctx.finish(ans)


def fill_evidence(pool: EvidencePool, rounds: list[list[str]], shown: list, max_chars: int) -> list:
    """선택된 근거 전부 + 하위 질문별 상위부터 번갈아 max_chars 까지 (번호 순).

    넘치는 조각은 건너뛰고 다음 조각을 봄. 선택된 근거만으로 이미 넘으면 더하지 않음.
    """
    kept = {h.pid for h in shown}
    total = sum(len(h.text) for h in shown)
    by_pid = {h.pid: h for h in pool.hits}
    for rank in range(max((len(r) for r in rounds), default=0)):
        for pids in rounds:
            if rank >= len(pids) or pids[rank] in kept:
                continue
            n = len(by_pid[pids[rank]].text)
            if total + n <= max_chars:
                kept.add(pids[rank])
                total += n
    return [h for h in pool.hits if h.pid in kept]


async def _plan_to_select(ctx: Ctx) -> Selected:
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
    return Selected(ev, [[h.pid for h in hits] for hits in per_sub], shown,
                    chosen_drafts_text(subs, drafts, d_idx), d_idx)


def chosen_drafts_text(subs: list[str], drafts: list[str], d_idx: list[int]) -> str:
    return "\n\n".join(f"[초안 {i}] 하위 질문: {subs[i - 1]}\n{drafts[i - 1]}" for i in d_idx)


async def _synth(ctx: Ctx, ev_text: str, drafts_text: str):
    """종합 → (답, 원문)."""
    text = ctx.prompts.render("s3_synth", evidence=ev_text, drafts=drafts_text, question=ctx.run.item["question"])
    return await ctx.ask("s3_synth", text, ctx.parsers.answer, temperature=T_ANSWER, max_tokens=ctx.limits.synth)


async def synth_and_verify(ctx: Ctx, ev: EvidencePool, shown: list, drafts_text: str, d_idx: list[int]):
    """종합 → 검증 → 최종 답. 확인 실험(structures/replay.py)도 같은 코드를 씀."""
    question = ctx.run.item["question"]
    L = ctx.limits
    ev_text = ev.format(shown)

    # 4. 종합
    synth_ans, synth_text = await _synth(ctx, ev_text, drafts_text)

    # 5. 검증
    verdict, _ = await ctx.ask(
        "s3_verify", ctx.prompts.render("s3_verify", evidence=ev_text, question=question, answer=synth_text),
        ctx.parsers.verdict, temperature=T_JUDGE, max_tokens=L.verify,
    )
    final = synth_ans
    if verdict is None:
        ctx.result.fallbacks.append("s3_verify:keep_synth")
    elif verdict["verdict"] == "수정" or synth_ans is None:
        final = verdict["answer"] or synth_ans   # 서술형 "유지"는 답이 비어 있을 수 있음
    ctx.result.steps.append({"step": "s3_final", "synth": synth_ans, "verify": verdict, "final": final,
                             "chosen_drafts": d_idx, "evidence_shown": [ev.number[h.pid] for h in shown]})
    return ctx.finish(final)
