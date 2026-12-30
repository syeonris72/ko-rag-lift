"""Ko-LongRAG (LGAI-EXAONE/Ko-LongRAG) multidocQA 로더 → 공통 스키마 (Item, Passage). 결정 012 검증 데이터.

원본 구조 (2026-12-30 --inspect 로 확인, 커밋 300e8a1): 설정 ko_longrag · split test 600행
- 열: id, task(singledocQA · multidocQA), question, answer, titles(제목 목록), prompt, context
- context = "Title: 제목 Text:본문" 이 이어 붙은 문자열 하나. 정답 문서 외에 다른 위키 문단이 함께 들어 있음 (제목 수십 개)
- 답할 수 없는 문항은 답이 정해진 문장("제공된 문서에 ... 충분한 정보가 없습니다" 류)

- 필드 이름은 configs/kolongrag.yaml 의 fields. 필드가 없으면 변환하지 않고 멈춤
- 검색 말뭉치 = multidocQA 문항 context 의 위키 문단을 (제목, 본문) 기준으로 중복 제거한 것. 문단 하나 = doc_id 하나
- 정답 근거: 어느 문단이 정답 문서인지 표시가 없어 비워 둠 (gold_evidence_ids = []).
  그 문항 context 에 들어 있던 문단은 meta.context_doc_ids 에 남김 (N1 만 쓰므로 실행에는 영향 없음)
- 답할 수 없는 문항은 meta.excluded (전체 문서를 합쳐 검색하면 답이 있을 수 있어 판정에서 뺌, 결정 012)
"""
from __future__ import annotations

import hashlib
import json
import re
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
    titles: str | None = None     # 제목 목록 열 ("Title: 제목 Text:" 문자열을 나눌 때 기준)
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


_TT = re.compile(r"Title:\s*(.*?)\s*Text:\s*", re.S)


def split_title_text(s: str, titles: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """ "Title: 가 Text:본문 Title: 나 Text:..." → [(가, 본문), (나, ...)].

    titles 가 있으면 그 제목 앞에서만 자름 (본문 안의 "Title:" 글자에 잘리지 않게).
    """
    if titles:
        heads = "|".join(re.escape(str(t).strip()) for t in sorted(set(titles), key=len, reverse=True))
        pat = re.compile(rf"Title:\s*({heads})\s*Text:\s*")
    else:
        pat = _TT
    marks = list(pat.finditer(s))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(s)
        out.append((m.group(1).strip(), s[m.end():end].strip()))
    return out


def parse_context(raw: Any, f: Fields, titles: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """context 열 → [(제목, 본문)]. "Title: Text:" 문자열 · dict 목록 · 문자열 목록 · JSON 문자열을 받음."""
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("Title:"):
            return [(t, x) for t, x in split_title_text(s, titles) if x]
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
    out = [r for r in rows if str(_get(r, col)) == val]
    if not out:
        raise SchemaError(f"{col} = {val!r} 인 문항이 없음 (있는 값: {sorted({str(_get(r, col)) for r in rows})})")
    return out


def check_fields(row: dict, f: Fields) -> list[str]:
    """설정의 필드 중 원본에 없는 것."""
    want = [f.question, f.answer, f.context] + [x for x in (f.qtype, f.answerable, f.titles) if x]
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
        ctx = parse_context(_get(r, f.context), f, _get(r, f.titles) if f.titles else None)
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
        meta = {"n_docs": len(ids), "context_doc_ids": ids, "source_id": str(r.get("id", "")),
                "excluded": reason is not None,
                "qtype": str(_get(r, f.qtype)) if f.qtype else None}
        if reason:
            meta["exclude_reason"] = reason
        items.append({
            "dataset": DATASET_NAME, "qid": f"{DATASET_NAME}_{i:04d}", "question": str(_get(r, f.question)).strip(),
            "answer_type": "free", "gold_answer": answer, "gold_evidence_ids": [], "answerable": ok, "meta": meta,
        })
    return items, list(docs.values())
