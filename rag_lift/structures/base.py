"""구조 공통: 실행 문맥, 결과 기록, 형식 재시도 포함 호출, 근거 묶음.

설계서 3.3 통제 조건
- thinking 끔 (예산 맞춤 구조 S1-B · S2-B 만 예외)
- temperature 0.1, 판단 단계 0.0
- 형식 실패: 기록 + 재시도 1회, 실패도 결과로 보고
- 로그: 질문 × 모델 × 구조 × 잡음 × 반복마다 JSONL (호출 로그는 LLMClient 가 씀)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol

from .parsing import PARSERS, AnswerParsers
from .prompts import PromptSet

FORMAT_RETRY_PROMPT = "format_retry"

# 단계별 temperature: 답을 쓰는 단계 0.1, 판단 단계(검색어 · 계획 · 선택 · 검증) 0.0
T_ANSWER = 0.1
T_JUDGE = 0.0

# 다중 검색 구조(S2 · S3)에서 한 번에 모델에 보여 주는 근거 총량 상한 (글자 수).
# 한 번의 검색 결과는 잡음 조건 정책 그대로 두고, 이전 검색 결과를 오래된 것부터 뺌.
MULTI_CONTEXT_MAX_CHARS = 16000


class StructureNotApplicable(Exception):
    """이 모델에는 이 구조를 돌릴 수 없음 (예: thinking 을 켤 수 없는 모델의 S1-B)."""


class LLMLike(Protocol):
    spec: Any

    async def chat(self, messages: list[dict], **kw: Any) -> Any: ...


class BuilderLike(Protocol):
    def build(self, condition: str, query: str, gold_doc_ids: Any = (), seed_key: str = "") -> list: ...


@dataclass
class StepLimits:
    """단계별 출력 상한 (thinking 을 끈 호출 기준)."""
    answer: int = 768
    query: int = 128
    decide: int = 768
    plan: int = 256
    draft: int = 640
    select: int = 128
    synth: int = 1024
    verify: int = 256


@dataclass
class BudgetConfig:
    """S1-B · S2-B 예산 (설계서 3.2: S3 평균 출력에 맞춘 약 2,000 토큰)."""
    total_output: int = 2000      # 구조 전체 생성 출력 상한 (thinking 포함)
    answer_reserve: int = 512     # thinking 호출이 쓰지 못하게 남겨 두는 답 몫 (결정 007)
    min_call: int = 1024          # S2-B: 남은 예산이 이보다 적으면 추가 검색 없이 바로 답


@dataclass
class Run:
    item: dict
    noise: str
    rep: int = 1

    @property
    def qid(self) -> str:
        return self.item["qid"]

    @property
    def dataset(self) -> str:
        return self.item.get("dataset", "")

    @property
    def answer_type(self) -> str:
        return self.item.get("answer_type", "mcqa")

    @property
    def gold_ids(self) -> list[str]:
        meta = self.item.get("meta", {})
        return list(meta.get("gold_usable_ids") or self.item.get("gold_evidence_ids") or [])

    @property
    def search_seed(self) -> str:
        # 2단계 검색 평가(scripts/eval_retrieval.py)와 같은 시드 → N2 방해 조각 위치가 같음
        return self.qid


@dataclass
class StructureResult:
    dataset: str
    qid: str
    model: str
    structure: str
    noise: str
    rep: int
    prompt_version: str
    answer: str | None
    gold_answer: str | None
    correct: bool | None          # 서술형(free)은 채점 모델이 매기기 전이라 None
    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    format_failures: list[str] = field(default_factory=list)   # 첫 시도에서 형식이 틀린 단계
    format_unrecovered: list[str] = field(default_factory=list)  # 재시도 후에도 틀린 단계
    fallbacks: list[str] = field(default_factory=list)          # 형식 실패로 대체 규칙을 쓴 곳
    thinking_leaks: int = 0
    searches: list[dict] = field(default_factory=list)          # 검색마다 질의 · 조각 ID · 역할
    evidence_dropped: list[str] = field(default_factory=list)   # 총량 상한으로 빠진 조각 pid
    steps: list[dict] = field(default_factory=list)             # 단계별 출력 요약
    budget: dict | None = None
    served_providers: list[str] = field(default_factory=list)  # 호출마다 실제로 응답한 제공자 (중복 없이, 결정 006)
    answer_type: str = "mcqa"
    reused: dict | None = None    # 다른 실행에서 가져온 단계의 출처 · 호출 수 · 토큰 (위 합계에 포함됨, 결정 010)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Ctx:
    """구조 1회 실행에 필요한 것 모음."""
    llm: LLMLike
    builder: BuilderLike
    prompts: PromptSet
    run: Run
    structure: str
    limits: StepLimits = field(default_factory=StepLimits)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    result: StructureResult | None = None

    def __post_init__(self):
        if self.result is None:
            self.result = StructureResult(
                dataset=self.run.dataset,
                qid=self.run.qid,
                model=self.model_alias,
                structure=self.structure,
                noise=self.run.noise,
                rep=self.run.rep,
                prompt_version=self.prompts.version,
                answer=None,
                gold_answer=self.run.item.get("gold_answer"),
                correct=False,
                answer_type=self.run.answer_type,
            )

    @property
    def model_alias(self) -> str:
        return getattr(getattr(self.llm, "spec", None), "alias", "model")

    @property
    def parsers(self) -> AnswerParsers:
        return PARSERS[self.run.answer_type]

    @property
    def run_key(self) -> str:
        r = self.run
        return f"{r.dataset}|{r.qid}|{self.model_alias}|{self.structure}|{r.noise}|r{r.rep}"

    @property
    def log_extra(self) -> dict[str, Any]:
        r = self.run
        return {"dataset": r.dataset, "qid": r.qid, "structure": self.structure, "noise": r.noise, "rep": r.rep}

    # ------------------------------------------------------------------ 검색
    def retrieve(self, query: str, label: str) -> list:
        hits = self.builder.build(self.run.noise, query, self.run.gold_ids, seed_key=self.run.search_seed)
        self.result.searches.append({
            "label": label,
            "query": query,
            "pids": [h.pid for h in hits],
            "roles": [h.role for h in hits],
            "n_chars": sum(len(h.text) for h in hits),
        })
        return hits

    # ------------------------------------------------------------------ 호출
    def messages(self, user_text: str) -> list[dict]:
        return [
            {"role": "system", "content": self.prompts.texts["system"]},
            {"role": "user", "content": user_text},
        ]

    async def ask(
        self,
        step: str,
        user_text: str,
        parse: Callable[[str], Any],
        *,
        temperature: float,
        max_tokens: int,
        thinking: bool = False,
        thinking_budget: int | None = None,
        budget_pool: "BudgetPool | None" = None,
        retry_truncated: bool = True,
    ) -> tuple[Any, str]:
        """호출 → 해석. 형식이 틀리면 1회 재시도. (해석 결과 또는 None, 마지막 답변 본문).

        예산(budget_pool)을 쓰는 thinking 호출이 출력 상한에서 잘려 답이 없으면, 형식 재시도 대신
        thinking 을 끄고 같은 요청을 남겨 둔 답 몫으로 다시 보냄. retry_truncated=False 면 다시 보내지 않고
        끝냄 (S2-B 판단 단계: 부른 쪽이 답 몫으로 마지막 답을 받음).
        """
        msgs = self.messages(user_text)
        parsed, text = None, ""
        for attempt in (1, 2):
            mt, tb = max_tokens, thinking_budget
            if budget_pool is not None:
                if thinking and not budget_pool.can_think():
                    thinking = False
                    self.result.fallbacks.append(f"{step}:no_think_low_budget")
                mt, tb = budget_pool.limits(max_tokens, thinking)
                if mt <= 0:
                    self.result.fallbacks.append(f"{step}:budget_exhausted")
                    break
            r = await self.llm.chat(
                msgs,
                temperature=temperature,
                max_tokens=mt,
                step=step if attempt == 1 else f"{step}_retry",
                run_key=self.run_key,
                log_extra=self.log_extra,
                thinking=thinking,
                thinking_budget=tb,
            )
            self._account(r, budget_pool)
            text = r.text
            parsed = parse(text)
            self.result.steps.append({
                "step": step,
                "attempt": attempt,
                "ok": parsed is not None,
                "finish_reason": getattr(r, "finish_reason", None),
                "prompt_tokens": int(getattr(r, "prompt_tokens", 0) or 0),
                "completion_tokens": getattr(r, "completion_tokens", 0),
                "reasoning_tokens": int(getattr(r, "reasoning_tokens", 0) or 0),
                "thinking_leak": bool(getattr(r, "thinking_leak", False)),
                "text": text,
            })
            if parsed is not None:
                break
            truncated = budget_pool is not None and thinking and getattr(r, "finish_reason", None) == "length"
            if attempt == 1:
                self.result.format_failures.append(step)
                if truncated:
                    self.result.fallbacks.append(f"{step}:thinking_truncated")
                    if not retry_truncated:
                        break
                    thinking = False
                    continue
                msgs = msgs + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": self.prompts.texts[FORMAT_RETRY_PROMPT]},
                ]
        if parsed is None:
            self.result.format_unrecovered.append(step)
        return parsed, text

    def _account(self, r: Any, pool: "BudgetPool | None") -> None:
        res = self.result
        res.n_calls += 1
        res.prompt_tokens += int(getattr(r, "prompt_tokens", 0) or 0)
        ct = int(getattr(r, "completion_tokens", 0) or 0)
        res.completion_tokens += ct
        res.reasoning_tokens += int(getattr(r, "reasoning_tokens", 0) or 0)
        res.thinking_leaks += int(bool(getattr(r, "thinking_leak", False)))
        served = getattr(r, "served_provider", None)
        if served and served not in res.served_providers:
            res.served_providers.append(served)
        if pool is not None:
            pool.spend(ct)

    def finish(self, answer: str | None) -> StructureResult:
        res = self.result
        res.answer = answer
        res.correct = None if self.run.answer_type == "free" else (answer is not None and answer == res.gold_answer)
        return res


@dataclass
class BudgetPool:
    """S1-B · S2-B: 구조 전체 생성 출력(thinking 포함)을 total 이하로 묶음."""
    total: int
    answer_reserve: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.used)

    def spend(self, n: int) -> None:
        self.used += n

    def can_think(self) -> bool:
        """답 몫을 빼고도 thinking 에 쓸 만큼(답 몫 이상) 남았는지."""
        return self.remaining >= 2 * self.answer_reserve

    def limits(self, step_max: int, thinking: bool = True) -> tuple[int, int | None]:
        """이번 호출의 (max_tokens, thinking 예산).

        - thinking 을 켠 호출: 남은 예산에서 답 몫(answer_reserve)을 뺀 만큼만 씀. 제공자가 thinking 예산을
          지키지 않아도 (DeepInfra, 결정 007) 잘린 뒤 답을 쓸 몫이 남음
        - thinking 을 끈 호출: 단계별 상한과 남은 예산 중 작은 쪽
        """
        if not thinking:
            return min(step_max, self.remaining), None
        mt = max(0, self.remaining - self.answer_reserve)
        tb = mt - self.answer_reserve
        return mt, (tb if tb > 0 else None)

    def to_dict(self) -> dict[str, int]:
        return {"total": self.total, "used": self.used, "remaining": self.remaining}


class EvidencePool:
    """여러 번 검색한 근거를 pid 로 중복 제거하고 고정 번호를 붙임.

    번호는 처음 들어온 순서대로 1, 2, 3 ... 이고 이후 바뀌지 않음 (모델이 인용한 번호가 유지되게).
    """

    def __init__(self) -> None:
        self.hits: list = []
        self.number: dict[str, int] = {}
        self.round_of: dict[str, int] = {}

    def add(self, hits: list, round_no: int) -> list[int]:
        nums = []
        for h in hits:
            if h.pid not in self.number:
                self.hits.append(h)
                self.number[h.pid] = len(self.hits)
                self.round_of[h.pid] = round_no
            nums.append(self.number[h.pid])
        return nums

    def by_numbers(self, nums: list[int]) -> list:
        """번호 목록 → 조각 (없는 번호는 버리고, 번호 순으로 정렬)."""
        valid = sorted({n for n in nums if 1 <= n <= len(self.hits)})
        return [self.hits[n - 1] for n in valid]

    def capped(self, hits: list, max_chars: int, keep_round: int | None = None) -> tuple[list, list[str]]:
        """총량이 max_chars 를 넘으면 오래된 검색 결과부터 뺌. keep_round 회차 조각은 항상 남김.

        반환: (남은 조각 - 번호 순, 뺀 pid 목록)
        """
        hits = list(hits)
        total = sum(len(h.text) for h in hits)
        dropped: list[str] = []
        if total > max_chars:
            order = sorted(
                (h for h in hits if self.round_of.get(h.pid) != keep_round),
                key=lambda h: (self.round_of.get(h.pid, 0), -self.number[h.pid]),
            )
            for h in order:
                if total <= max_chars:
                    break
                hits.remove(h)
                dropped.append(h.pid)
                total -= len(h.text)
        hits.sort(key=lambda h: self.number[h.pid])
        return hits, dropped

    def format(self, hits: list) -> str:
        return format_numbered(hits, self.number)


def format_numbered(hits: list, number: dict[str, int] | None = None) -> str:
    """'[1] 본문' 형식. 문서 ID · 사건번호는 보여 주지 않음."""
    if not hits:
        return "(검색 결과 없음)"
    out = []
    for i, h in enumerate(hits, start=1):
        n = number[h.pid] if number else i
        out.append(f"[{n}] {h.text.strip()}")
    return "\n\n".join(out)
