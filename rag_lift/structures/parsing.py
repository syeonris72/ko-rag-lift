"""모델 출력 해석: 정답 기호(객관식) · 답변 본문(서술형), S2 판단(답 / 추가 검색어), JSON 객체."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

CHOICES = ("A", "B", "C", "D", "E")
# 답 해석 규칙의 버전. 바꾸면 올릴 것 → 다른 규칙으로 낸 결과와 같은 폴더에 섞이지 않음 (runner 의 manifest 비교)
# 1: 나열한 답도 첫 기호로 읽음 (1차 파일럿 ~ T1 첫 실행), 2: 나열은 형식 실패 · 굵은 글씨 인정 (결정 011)
PARSER_VERSION = 2
# 기호 뒤에 영문자만 아니면 됨 ("정답: C입니다", "정답: C번"도 인정, "정답: Close" 는 아님)
# 굵은 글씨 허용 ("**정답:** B", "정답: **(B)**"). 여러 보기를 나열한 답은 답으로 보지 않음 (결정 011)
_ANSWER = re.compile(r"정답[ \t]*\**\s*[:：]\s*\**\s*[(\[]?\s*\**\s*([A-E])(?![A-Za-z])")
# 답 뒤에 다른 보기가 이어지는 경우: "A, B", "(B), (D)", "A와 C", "A~E", 줄 끝까지 보기만 있는 "B D"
_CLOSE = r"[ \t]*\**[)\]]?\**"
_MORE = re.compile(
    _CLOSE + r"[ \t]*(?:[,，、/·&~∼]|와|과|및|또는|혹은|그리고|or\b|and\b)[ \t]*\**[(\[]?\**[ \t]*"
    r"[A-E](?=번|중|입니다|이다|[^A-Za-z가-힣]|$)"
    r"|" + _CLOSE + r"(?:[ \t]+[(\[]?[A-E][)\]]?)+\**[ \t.)\]]*(?=\n|$)", re.IGNORECASE)
# 프롬프트의 형식 문구를 그대로 옮긴 부분. 지우고 나서 뒤에 쓴 답을 읽음 ("정답: (A, B, C, D, E 중 하나) C" → C)
_TEMPLATE = re.compile(r"[(\[]?[ \t]*A[ \t]*,[ \t]*B[ \t]*,[ \t]*C[ \t]*,[ \t]*D[ \t]*,[ \t]*E[ \t]*중[ \t]*하나[ \t]*[)\]]?")
_VERDICT_ANSWER = re.compile(r"\s*\**\s*[(\[]?\s*([A-E])(?![A-Za-z])", re.IGNORECASE)
_QUERY = re.compile(r"검색어\s*[:：]\s*(.+)")
# 서술형: 줄 맨 앞의 "답변:" 뒤 전부 (굵은 글씨 표시 허용)
# "최종 답변:", "(최종 답변) ...", "답변: (최종 답변) ..." 도 인정 (free_v1 스모크에서 답은 있는데 형식 실패가 된 경우)
_FREE_ANSWER = re.compile(
    r"^[ \t]*\**[ \t]*(?:(?:최종[ \t]*)?답변[ \t]*\**[ \t]*[:：]|[(\[]최종[ \t]*답변[)\]][ \t]*[:：]?)[ \t]*\**[ \t]*"
    r"(?:[(\[]최종[ \t]*답변[)\]][ \t]*[:：]?[ \t]*)?", re.MULTILINE)
_CITE = re.compile(r"\[(\d+)\]")


def _lists_more(text: str, end: int) -> bool:
    return _MORE.match(text, end) is not None


def parse_answer(text: str) -> str | None:
    """'정답: X' 형식의 마지막 기호. 없거나 여러 보기를 나열했으면 None (형식 실패 → 재시도)."""
    text = _TEMPLATE.sub("", text or "")
    found = list(_ANSWER.finditer(text))
    if not found or _lists_more(text, found[-1].end()):
        return None
    return found[-1].group(1)


def parse_query(text: str) -> str | None:
    """'검색어: ...' 한 줄. 없거나 비었으면 None."""
    m = _QUERY.search(text or "")
    if not m:
        return None
    q = m.group(1).strip().strip("\"'“”()（）").strip()
    return q or None


def parse_s2_decision(text: str) -> tuple[str, str] | None:
    """S2 판단 단계 → ("answer", 기호) 또는 ("search", 검색어). 둘 다 없으면 None.

    두 형식이 함께 나오면 답을 우선 (이미 답을 정했다고 봄).
    """
    ans = parse_answer(text)
    if ans:
        return ("answer", ans)
    q = parse_query(text)
    if q:
        return ("search", q)
    return None


def parse_json_object(text: str) -> dict[str, Any] | None:
    """출력에서 첫 '{' ~ 마지막 '}' 를 JSON 으로 읽음 (```json 울타리 허용). 실패하면 None."""
    if not text:
        return None
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        obj = json.loads(text[s : e + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_plan(text: str, max_sub: int = 3) -> list[str] | None:
    obj = parse_json_object(text)
    if not obj or not isinstance(obj.get("sub_questions"), list):
        return None
    subs = [str(q).strip() for q in obj["sub_questions"] if str(q).strip()]
    return subs[:max_sub] or None


def _int_list(v: Any) -> list[int] | None:
    if not isinstance(v, list):
        return None
    out = []
    for x in v:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            return None
    return out


def parse_selection(text: str) -> tuple[list[int], list[int]] | None:
    obj = parse_json_object(text)
    if not obj:
        return None
    drafts, evidence = _int_list(obj.get("drafts")), _int_list(obj.get("evidence"))
    if drafts is None or evidence is None:
        return None
    return drafts, evidence


def parse_verdict(text: str) -> dict[str, str] | None:
    obj = parse_json_object(text)
    if not obj:
        return None
    verdict = str(obj.get("verdict", "")).strip()
    raw = str(obj.get("answer", "")).upper()
    m = _VERDICT_ANSWER.match(raw)
    if verdict not in ("유지", "수정") or not m or _lists_more(raw, m.end()):
        return None
    answer = m.group(1)
    return {"verdict": verdict, "answer": answer, "reason": str(obj.get("reason", "")).strip()}


def cited_numbers(text: str) -> list[int]:
    """본문의 [3] 같은 근거 번호 (등장 순서, 중복 제거)."""
    seen: list[int] = []
    for n in _CITE.findall(text or ""):
        if int(n) not in seen:
            seen.append(int(n))
    return seen


# ---------------------------------------------------------------------- 서술형 (answer_type = "free")
def parse_free_answer(text: str) -> str | None:
    """마지막 '답변:' 뒤의 본문. 없거나 비었으면 None (형식 실패)."""
    found = list(_FREE_ANSWER.finditer(text or ""))
    if not found:
        return None
    return text[found[-1].end():].strip() or None


def parse_free_s2_decision(text: str) -> tuple[str, str] | None:
    ans = parse_free_answer(text)
    if ans:
        return ("answer", ans)
    q = parse_query(text)
    return ("search", q) if q else None


def parse_free_verdict(text: str) -> dict[str, str] | None:
    """유지면 answer 는 없어도 됨 (종합 답을 그대로 씀). 수정이면 고친 답이 있어야 함."""
    obj = parse_json_object(text)
    if not obj:
        return None
    verdict = str(obj.get("verdict", "")).strip()
    answer = str(obj.get("answer") or "").strip()
    if verdict not in ("유지", "수정") or (verdict == "수정" and not answer):
        return None
    return {"verdict": verdict, "answer": answer, "reason": str(obj.get("reason", "")).strip()}


@dataclass(frozen=True)
class AnswerParsers:
    """문항의 answer_type 에 맞는 해석 함수 묶음. 구조 코드는 답 형식을 몰라도 됨."""
    answer: Callable[[str], str | None]
    s2_decision: Callable[[str], tuple[str, str] | None]
    verdict: Callable[[str], dict[str, str] | None]


PARSERS = {
    "mcqa": AnswerParsers(parse_answer, parse_s2_decision, parse_verdict),
    "free": AnswerParsers(parse_free_answer, parse_free_s2_decision, parse_free_verdict),
}
