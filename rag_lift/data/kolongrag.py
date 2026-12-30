"""Ko-LongRAG (LGAI-EXAONE/Ko-LongRAG) multidocQA 로더 → 공통 스키마 (Item, Passage). 결정 012 검증 데이터.

논문 기준 구조 (EMNLP 2025 Findings, 그림 7): 문항마다 위키 문서 쌍(context: [{title, text}]) · question · answer.
답할 수 없는 문항은 답이 정해진 문장("제공된 문서에 ... 충분한 정보가 없습니다" 류)

- 실제 필드 이름은 내려받기 전이라 확인하지 못함 → configs/kolongrag.yaml 의 fields 로 맞추고,
  scripts/prepare_kolongrag.py --inspect 로 첫 문항을 본 뒤 고침. 필드가 없으면 변환하지 않고 멈춤
- 검색 말뭉치 = 모든 문항의 문서를 (제목, 본문) 기준으로 중복 제거한 것. 문서 하나 = doc_id 하나, 조각은 build_index 가 자름
- 정답 근거 = 그 문항에 딸린 문서 쌍 (문서 단위. 정답 문단 표시는 없음)
- 답할 수 없는 문항은 meta.excluded (전체 문서를 합쳐 검색하면 답이 있을 수 있어 판정에서 뺌, 결정 012)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

DATASET_NAME = "kolongrag_multi"
PASSAGE_SOURCE = "kolongrag_wiki"


class SchemaError(ValueError):
    """원본 필드가 설정(fields)과 맞지 않음."""


@dataclass(frozen=True)
class Fields:
    question: str = "question"
    answer: str = "answer"
    context: str = "context"
    title: str = "title"          # context 원소(dict)의 제목 키 (대소문자 무시)
    text: str = "text"            # context 원소(dict)의 본문 키 (대소문자 무시)
    qtype: str | None = None      # 비교 · 연결 등 문항 유형 열 (없으면 None)
    answerable: str | None = None  # 답할 수 있는지 나타내는 열이 있으면 그 이름
    unanswerable_markers: tuple[str, ...] = ("충분한 정보", "답변할 수 없", "포함되어 있지 않", "찾을 수 없")
    multi_filter: dict | None = None  # {column, value}: single · multi 가 한 파일에 섞여 있을 때 multi 만


@dataclass(frozen=True)
class SourceConfig:
    repo: str
    revision: str | None
    config: str | None
    split: str
    fields: Fields = field(default_factory=Fields)


def load_config(raw: dict) -> SourceConfig:
    f = dict(raw.get("fields") or {})
    if "unanswerable_markers" in f:
        f["unanswerable_markers"] = tuple(f["unanswerable_markers"])
    return SourceConfig(**{k: v for k, v in raw["dataset"].items()}, fields=Fields(**f))


def _get(d: dict, key: str) -> Any:
    if key in d:
        return d[key]
    low = {k.lower(): v for k, v in d.items()}
    if key.lower() in low:
        return low[key.lower()]
    raise KeyError(key)


def parse_context(raw: Any, f: Fields) -> list[tuple[str, str]]:
    """context 열 → [(제목, 본문)]. dict 목록 · 문자열 목록 · JSON 문자열 · 문자열 하나를 받음."""
    if isinstance(raw, str):
        s = raw.strip()
        if s[:1] in "[{":
            try:
                return parse_context(json.loads(s), f)
            except json.JSONDecodeError:
                pass
        return [("", s)] if s else []
    if isinstance(raw, dict):
        try:
            col = _get(raw, f.text)
        except KeyError:
            raise SchemaError(f"context 에 {f.text} 키가 없음 (있는 키: {sorted(raw)})") from None
        if isinstance(col, (list, tuple)):                                  # 열 방향 {title: [...], text: [...]}
            titles = _get(raw, f.title) if f.title.lower() in {k.lower() for k in raw} else [""] * len(col)
            raw = [{f.title: t, f.text: x} for t, x in zip(titles, col)]
        else:                                                               # 문서 하나
            raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise SchemaError(f"context 형식을 알 수 없음: {type(raw).__name__}")
    out = []
    for x in raw:
        if isinstance(x, str):
            out.append(("", x.strip()))
        elif isinstance(x, dict):
            try:
                out.append((str(_get(x, f.title) or "").strip(), str(_get(x, f.text) or "").strip()))
            except KeyError as e:
                raise SchemaError(f"context 원소에 {e} 키가 없음 (있는 키: {sorted(x)})") from None
        else:
            raise SchemaError(f"context 원소 형식을 알 수 없음: {type(x).__name__}")
    return [(t, x) for t, x in out if x]


def is_answerable(row: dict, answer: str, f: Fields) -> bool:
    if f.answerable:
        v = _get(row, f.answerable)
        return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "answerable")
    return not any(m in answer for m in f.unanswerable_markers)


def select_multi(rows: Iterable[dict], f: Fields) -> list[dict]:
    rows = list(rows)
    if not f.multi_filter:
        return rows
    col, val = f.multi_filter["column"], str(f.multi_filter["value"])
    return [r for r in rows if str(_get(r, col)) == val]


def check_fields(row: dict, f: Fields) -> list[str]:
    """설정의 필드 중 원본에 없는 것."""
    want = [f.question, f.answer, f.context] + [x for x in (f.qtype, f.answerable) if x]
    low = {k.lower() for k in row}
    return [k for k in want if k not in row and k.lower() not in low]


def doc_key(title: str, text: str) -> str:
    return hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:16]


def convert(rows: Iterable[dict], f: Fields) -> tuple[list[dict], list[dict]]:
    """원본 행 → (items, passages)."""
    rows = list(rows)
    if not rows:
        raise SchemaError("문항이 없음")
    miss = check_fields(rows[0], f)
    if miss:
        raise SchemaError(f"원본에 없는 필드 {miss} (있는 필드: {sorted(rows[0])}) → configs/kolongrag.yaml 의 fields 를 고칠 것")
    docs: dict[str, dict] = {}
    items = []
    for i, r in enumerate(rows, start=1):
        ctx = parse_context(_get(r, f.context), f)
        ids = []
        for title, text in ctx:
            k = doc_key(title, text)
            if k not in docs:
                did = f"klr{len(docs) + 1:05d}"
                docs[k] = {"pid": did, "doc_id": did, "text": f"{title}\n{text}" if title else text,
                           "source": PASSAGE_SOURCE, "title": title, "n_chars": len(text), "usable": True}
            ids.append(docs[k]["doc_id"])
        answer = str(_get(r, f.answer)).strip()
        ok = is_answerable(r, answer, f)
        reason = None if ok else "unanswerable"
        if ok and len(ids) < 2:
            reason = "fewer_than_two_documents"
        meta = {"n_docs": len(ids), "excluded": reason is not None,
                "qtype": str(_get(r, f.qtype)) if f.qtype else None}
        if reason:
            meta["exclude_reason"] = reason
        items.append({
            "dataset": DATASET_NAME, "qid": f"{DATASET_NAME}_{i:04d}", "question": str(_get(r, f.question)).strip(),
            "answer_type": "free", "gold_answer": answer, "gold_evidence_ids": ids, "answerable": ok, "meta": meta,
        })
    return items, list(docs.values())
