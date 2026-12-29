"""실행기용 모의 응답기: 프롬프트 템플릿으로 단계를 알아내 형식에 맞는 응답을 돌려줌.

- API 호출 · 비용 없이 실행기 · 로그 · 채점을 끝까지 돌려 보는 용도 (--mock, 기본값)
- 단계 판별: 각 프롬프트 파일에서 다른 파일에 없는 고정 문장 1줄을 골라, 마지막 user 메시지에 있는지 봄
  → 프롬프트 버전이 바뀌어도 그대로 동작
- 답 기호: (모델 이름, 문제 본문) 해시로 정함 → 같은 입력이면 항상 같은 답
  gold_by_question + accuracy 를 주면 그 비율로 정답을 고름 (채점 경로 시험용)
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..structures.prompts import PromptSet

CHOICES = "ABCDE"
_STEP_PROMPTS = ("s0_answer", "s1_answer", "s2_query", "s2_decide", "s2_final", "s3_plan", "s3_draft",
                 "s3_select", "s3_synth", "s3_verify")


def _h(*parts: str) -> int:
    return int(hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12], 16)


def step_markers(prompts: PromptSet) -> dict[str, str]:
    """단계 이름 → 그 프롬프트에만 있는 고정 문장 1줄 (가장 긴 것)."""
    lines = {
        name: [ln.strip() for ln in prompts.texts[name].splitlines()
               if ln.strip() and "{" not in ln and "}" not in ln]
        for name in _STEP_PROMPTS
    }
    markers = {}
    for name, own in lines.items():
        others = {ln for o, ls in lines.items() if o != name for ln in ls}
        unique = [ln for ln in own if ln not in others and not any(ln in o for o in others)]
        if not unique:
            raise ValueError(f"프롬프트 {name} 에서 단계를 구분할 고정 문장을 찾지 못함")
        markers[name] = max(unique, key=len)
    return markers


def _n_queries(content: str) -> int:
    """S2 판단 프롬프트의 [지금까지 쓴 검색어] 줄 수."""
    head = "[지금까지 쓴 검색어]"
    if head not in content:
        return 0
    block = content.split(head, 1)[1].lstrip("\n").split("\n\n", 1)[0]
    return sum(1 for ln in block.splitlines() if ln.strip())


class PromptAwareResponder:
    def __init__(self, prompts: PromptSet, *, gold_by_question: dict[str, str] | None = None,
                 accuracy: dict[str, float] | float | None = None, salt: str = "mock",
                 answer_type: str = "mcqa", n_subs: int = 2):
        self.markers = step_markers(prompts)
        self.retry_text = prompts.texts["format_retry"].strip()
        self.gold = gold_by_question or {}
        self.accuracy = accuracy
        self.salt = salt
        self.answer_type = answer_type     # "free" 면 "답변: ..." 형식으로 답함
        self.n_subs = n_subs               # S3 하위 질문 수 (비용 추정용 모의 실행은 상한 3)
        self.seen: list[str] = []

    # ------------------------------------------------------------------
    def step_of(self, content: str) -> str:
        if content.strip() == self.retry_text:
            return "format_retry"
        for name, marker in self.markers.items():
            if marker in content:
                return name
        raise ValueError(f"모의 응답기: 단계를 알 수 없는 요청 ({content[:60]!r})")

    def _question(self, content: str) -> str | None:
        for q in self.gold:
            if q in content:
                return q
        return None

    def _free(self, model: str, request: dict) -> str:
        """서술형 모의 답: 질문을 알면 정답 또는 틀린 답 문장, 모르면 고정 문장."""
        first = next((str(m["content"]) for m in request["messages"] if m["role"] == "user"), "")
        q = self._question(first)
        p = self.accuracy.get(model, 0.0) if isinstance(self.accuracy, dict) else float(self.accuracy or 0.0)
        if q is not None and (_h(self.salt, model, q, "acc") % 10000) / 10000 < p:
            return self.gold[q]
        return "모의 답변이라 실제 내용이 아닙니다."

    def _letter(self, model: str, request: dict) -> str:
        user_msgs = [m["content"] for m in request["messages"] if m["role"] == "user"]
        first = str(user_msgs[0]) if user_msgs else ""
        q = self._question(first)
        key = q or first
        if q is not None and self.accuracy is not None:
            p = self.accuracy.get(model, 0.0) if isinstance(self.accuracy, dict) else float(self.accuracy)
            if (_h(self.salt, model, key, "acc") % 10000) / 10000 < p:
                return self.gold[q]
            wrong = [c for c in CHOICES if c != self.gold[q]]
            return wrong[_h(self.salt, model, key, "wrong") % len(wrong)]
        return CHOICES[_h(self.salt, model, key) % len(CHOICES)]

    def __call__(self, request: dict) -> Any:
        model = request["model"]
        content = str(request["messages"][-1]["content"])
        step = self.step_of(content)
        self.seen.append(step)
        free = self.answer_type == "free"
        x = self._free(model, request) if free else self._letter(model, request)
        tail = f"답변: {x}" if free else f"정답: {x}"
        thinking = bool(((request.get("extra_body") or {}).get("reasoning") or {}).get("enabled")) or bool(
            ((request.get("extra_body") or {}).get("chat_template_kwargs") or {}).get("enable_thinking"))
        if step in ("s0_answer", "s1_answer", "s2_final", "s3_synth", "format_retry"):
            out = f"근거 [1]을 보면 {'다음과 같다' if free else x + '가 맞다'}.\n{tail}"
        elif step == "s2_query":
            out = "검색어: 요건과 효과"
        elif step == "s2_decide":
            # 문항마다 한 번 더 검색할지 고정 (반복 검색 경로도 지나가게)
            if _n_queries(content) == 1 and _h(self.salt, model, content[:200]) % 2 == 0:
                out = "검색어: 판례의 예외 사유"
            else:
                out = f"풀이: [1]에 따름.\n{tail}"
        elif step == "s3_plan":
            subs = ["요건은 무엇인가", "예외는 무엇인가", "적용 범위는 무엇인가"][: self.n_subs]
            out = json.dumps({"sub_questions": subs}, ensure_ascii=False)
        elif step == "s3_draft":
            out = "근거 [1]에 따르면 요건을 갖춘다."
        elif step == "s3_select":
            out = json.dumps({"drafts": [1, 2], "evidence": [1, 2]})
        elif step == "s3_verify":
            out = json.dumps({"verdict": "유지", "answer": x, "reason": "근거와 맞음"}, ensure_ascii=False)
        else:  # pragma: no cover
            raise ValueError(step)
        if thinking:
            # 예산 구조: 추론 토큰 일부를 usage 에 넣어 예산 계산 경로를 지나가게 함
            pt = sum(len(str(m["content"])) for m in request["messages"]) // 2
            return {"content": out, "reasoning": "(모의 추론)",
                    "usage": {"prompt_tokens": pt, "completion_tokens": len(out) // 2 + 200, "reasoning_tokens": 200}}
        return out
