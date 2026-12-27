"""판례 → 검색 조각(chunk).

규칙
- 조각 길이 상한 size(기본 1,400자), 앞 조각 끝 overlap(기본 200자)을 다음 조각 앞에 붙임
- 본문 부분은 size - overlap 이하로 채우므로 겹침을 붙여도 size를 넘지 않음
- 문단(줄바꿈) 경계 우선 → 문단이 너무 길면 문장 경계 → 그래도 길면 글자 수로 자름
"""

from __future__ import annotations

import re
from typing import Iterable

DEFAULT_SIZE = 1400
DEFAULT_OVERLAP = 200

# 한국어 판례 문장 끝: '다.', '함.', '음.' 등 + 공백, 또는 일반 종결 부호 + 공백
_SENT_SPLIT = re.compile(r"(?<=[.?!。])\s+")


def _split_long(text: str, limit: int) -> list[str]:
    """limit보다 긴 문단을 문장 경계 → 글자 수 순으로 자름."""
    if len(text) <= limit:
        return [text]
    out: list[str] = []
    buf = ""
    for sent in _SENT_SPLIT.split(text):
        while len(sent) > limit:  # 문장 하나가 limit보다 김 → 글자 수로 자름
            if buf:
                out.append(buf)
                buf = ""
            out.append(sent[:limit])
            sent = sent[limit:]
        if not sent:
            continue
        cand = f"{buf} {sent}" if buf else sent
        if len(cand) <= limit:
            buf = cand
        else:
            out.append(buf)
            buf = sent
    if buf:
        out.append(buf)
    return out


def _tail(text: str, n: int) -> str:
    """끝에서 n자 이내, 가능하면 공백 경계에서 시작."""
    if len(text) <= n:
        return text
    t = text[-n:]
    sp = t.find(" ")
    if 0 <= sp < n // 2:
        t = t[sp + 1:]
    return t


def chunk_text(text: str, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("0 <= overlap < size 이어야 함")
    body_limit = size - overlap - 1  # 겹침과 본문 사이 줄바꿈 1자
    units: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            units.extend(_split_long(para, body_limit))

    bodies: list[str] = []
    buf = ""
    for u in units:
        cand = f"{buf}\n{u}" if buf else u
        if len(cand) <= body_limit:
            buf = cand
        else:
            bodies.append(buf)
            buf = u
    if buf:
        bodies.append(buf)

    chunks: list[str] = []
    for i, body in enumerate(bodies):
        if i > 0 and overlap > 0:
            body = _tail(bodies[i - 1], overlap) + "\n" + body
        chunks.append(body)
    return chunks


def chunk_passages(
    passages: Iterable[dict], size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP,
    usable_only: bool = True,
) -> list[dict]:
    """Passage(판례 단위) → 조각 단위 Passage. pid = '{doc_id}#c{번호:03d}'."""
    out: list[dict] = []
    for p in passages:
        if usable_only and not p.get("usable", True):
            continue
        for j, t in enumerate(chunk_text(p["text"], size, overlap)):
            out.append({
                "pid": f"{p['doc_id']}#c{j:03d}",
                "doc_id": p["doc_id"],
                "text": t,
                "source": p.get("source", ""),
                "chunk_idx": j,
                **{k: p[k] for k in ("parent", "page") if k in p},   # 쪽 단위 문서 (Allganize)
            })
    return out
