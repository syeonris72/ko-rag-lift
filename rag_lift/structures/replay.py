"""S3 확인 실험: 저장된 S3 기록에서 종합 직전 상태를 복원해 종합 · 검증만 다시 부름 (결정 008).

- 계획 · 검색 · 초안 · 선택은 기록 그대로 → 달라지는 것은 종합 · 검증에 보여 주는 근거뿐
- 근거 유지: 원래 선택된 근거는 모두 남기고, 남은 글자 수를 하위 질문별 검색 상위부터 번갈아 채움
- 프롬프트 · 온도 · 출력 상한은 S3 와 같음 (multi.synth_and_verify 를 같이 씀)
"""
from __future__ import annotations

from dataclasses import dataclass

from ..retrieval.index import Hit
from .base import Ctx, EvidencePool
from .multi import chosen_drafts_text, synth_and_verify

REPLAY_STRUCTURE = "S3-KEEP"
KEEP_MAX_CHARS = 12000      # S1 의 문맥 상한(NoiseConfig.max_chars)과 같음


class ReplaySourceError(ValueError):
    """원본 S3 기록으로 종합 직전 상태를 복원할 수 없음."""


@dataclass
class ReplayState:
    pool: EvidencePool
    rounds: list[list[str]]     # 하위 질문별 검색 결과 pid (순위 순)
    subs: list[str]
    drafts: list[str]
    d_idx: list[int]            # 선택된 초안 번호
    shown: list                 # 원래 종합 단계에 보여 준 근거 (번호 순)
    synth: str | None           # 원래 종합 답
    final: str | None           # 원래 최종 답

    @property
    def drafts_text(self) -> str:
        return chosen_drafts_text(self.subs, self.drafts, self.d_idx)


def restore(rec: dict, texts: dict[str, str]) -> ReplayState:
    """results.jsonl 의 S3 1줄 + 조각 본문(pid → text) → 종합 직전 상태."""
    key = rec.get("run_key", rec.get("qid"))
    finals = [s for s in rec["steps"] if s["step"] == "s3_final"]
    if rec["structure"] != "S3" or len(finals) != 1:
        raise ReplaySourceError(f"{key}: 완료된 S3 기록이 아님")
    pool = EvidencePool()
    for i, s in enumerate(rec["searches"], start=1):
        missing = [p for p in s["pids"] if p not in texts]
        if missing:
            raise ReplaySourceError(f"{key}: 인덱스에 없는 조각 {missing[:3]}")
        pool.add([Hit(idx=-1, pid=p, doc_id=p.split("#")[0], text=texts[p], dense_score=0.0, role=r)
                  for p, r in zip(s["pids"], s["roles"])], round_no=i)
    drafts = []
    for i in range(1, len(rec["searches"]) + 1):
        tries = [s["text"] for s in rec["steps"] if s["step"] == f"s3_draft{i}"]
        if not tries:
            raise ReplaySourceError(f"{key}: 초안 {i} 기록 없음")
        drafts.append(tries[-1].strip() or tries[-1])
    f = finals[0]
    return ReplayState(
        pool=pool, rounds=[s["pids"] for s in rec["searches"]], subs=[s["query"] for s in rec["searches"]],
        drafts=drafts, d_idx=f["chosen_drafts"], shown=pool.by_numbers(f["evidence_shown"]),
        synth=f["synth"], final=f["final"],
    )


def keep_evidence(state: ReplayState, max_chars: int = KEEP_MAX_CHARS) -> list:
    """원래 선택된 근거 전부 + 하위 질문별 상위부터 번갈아 max_chars 까지 (번호 순).

    넘치는 조각은 건너뛰고 다음 조각을 봄. 선택된 근거만으로 이미 넘으면 더하지 않음.
    """
    kept = {h.pid for h in state.shown}
    total = sum(len(h.text) for h in state.shown)
    by_pid = {h.pid: h for h in state.pool.hits}
    for rank in range(max((len(r) for r in state.rounds), default=0)):
        for pids in state.rounds:
            if rank >= len(pids) or pids[rank] in kept:
                continue
            n = len(by_pid[pids[rank]].text)
            if total + n <= max_chars:
                kept.add(pids[rank])
                total += n
    return [h for h in state.pool.hits if h.pid in kept]


def original_synth_prompt(state: ReplayState, prompts, question: str) -> str:
    """원래 종합 요청 본문 (복원이 맞는지 호출 로그와 대조하는 용도)."""
    return prompts.render("s3_synth", evidence=state.pool.format(state.shown), drafts=state.drafts_text,
                          question=question)


async def run_replay(ctx: Ctx, state: ReplayState, max_chars: int = KEEP_MAX_CHARS):
    """종합 1회 + 검증 1회. s3_final 의 synth = 검증 없는 답, final = 검증을 거친 답."""
    shown = keep_evidence(state, max_chars)
    ctx.result.searches.append({
        "label": "replay_kept", "query": None, "pids": [h.pid for h in shown], "roles": [h.role for h in shown],
        "n_chars": sum(len(h.text) for h in shown),
    })
    return await synth_and_verify(ctx, state.pool, shown, state.drafts_text, state.d_idx)
