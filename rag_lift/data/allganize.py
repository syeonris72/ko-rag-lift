"""Allganize RAG-Evaluation-Dataset-KO 공공 도메인 로더 → 공통 스키마 (Item, Passage).

- 문서(doc_id) = PDF 한 쪽. 정답 근거가 (파일, 쪽)으로 주어지기 때문. parent = 원문 PDF, page = PDF 쪽 번호
- 이미지 근거 문항 제외 (실행 계획), 원문을 구하지 못했거나 정답 쪽에 글자가 없는 문항도 제외
  제외 문항은 items 에 남기고 meta.excluded · exclude_reason 으로 표시 (KCL 로더와 같은 방식)
- 파일 이름은 NFC 로 맞춰 비교
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

DATASET_NAME = "allganize_public"
PASSAGE_SOURCE = "allganize_public"
IMAGE_CONTEXT = "image"
MIN_PAGE_CHARS = 50     # 이보다 글자가 적은 쪽은 이미지 쪽으로 보고 근거로 쓰지 않음


@dataclass(frozen=True)
class SourceDoc:
    id: str
    file_name: str
    pages: int
    page: str                 # 게시판 주소
    url: str | None = None    # PDF 직접 주소
    sha256: str | None = None
    page_offset: int = 0
    note: str = ""


@dataclass(frozen=True)
class SourceConfig:
    repo: str
    revision: str
    domain: str
    files: dict[str, str]
    documents: list[SourceDoc]


def load_sources(path: str | Path) -> SourceConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SourceConfig(**raw["dataset"], documents=[SourceDoc(**d) for d in raw["documents"]])


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def clean_page(text: str) -> str:
    """줄 끝 공백 · 빈 줄 정리. 문장 부호나 낱말은 바꾸지 않음."""
    lines = [re.sub(r"[ \t\u00a0\u200b]+", " ", ln).strip() for ln in text.replace("\x00", "").splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_pages(pdf: str | Path) -> list[str]:
    import pymupdf

    with pymupdf.open(pdf) as d:
        return [clean_page(p.get_text()) for p in d]


def read_questions(path: str | Path, domain: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["domain"] == domain]


def page_id(doc: str, page: int) -> str:
    return f"{doc}_p{page:03d}"


def convert(rows: Iterable[dict[str, str]], sources: list[SourceDoc],
            pages: dict[str, list[str]]) -> tuple[list[dict], list[dict]]:
    """(문항 행, 원문 목록, 원문 ID → 쪽별 글자) → (items, passages)."""
    by_name = {nfc(s.file_name): s for s in sources}
    passages = [{
        "pid": page_id(s.id, n), "doc_id": page_id(s.id, n), "text": text, "source": PASSAGE_SOURCE,
        "parent": s.id, "page": n, "n_chars": len(text), "usable": len(text) >= MIN_PAGE_CHARS,
    } for s in sources for n, text in enumerate(pages.get(s.id, []), start=1)]
    usable = {p["doc_id"] for p in passages if p["usable"]}

    items = []
    for i, r in enumerate(rows, start=1):
        src = by_name.get(nfc(r["target_file_name"]))
        page = int(r["target_page_no"])
        gold = [page_id(src.id, page + src.page_offset)] if src else []
        if r["context_type"] == IMAGE_CONTEXT:
            reason = "image_evidence"
        elif src is None or src.id not in pages:
            reason = "source_missing"
        elif gold[0] not in usable:
            reason = "gold_page_without_text"
        else:
            reason = None
        meta: dict[str, Any] = {
            "stem": r["question"].strip(), "context_type": r["context_type"],
            "file_name": nfc(r["target_file_name"]), "target_page_no": page,
            "gold_usable_ids": [g for g in gold if g in usable], "excluded": reason is not None,
        }
        if reason:
            meta["exclude_reason"] = reason
        items.append({
            "dataset": DATASET_NAME, "qid": f"{DATASET_NAME}_{i:04d}", "question": r["question"].strip(),
            "answer_type": "free", "gold_answer": r["target_answer"].strip(), "gold_evidence_ids": gold,
            "answerable": True, "meta": meta,
        })
    return items, passages


_WORD = re.compile(r"\d[\d,.]*\d|\d|[가-힣]{2,}")


def answer_overlap(answer: str, text: str) -> float:
    """정답의 숫자 · 한글 낱말 중 쪽 본문에 그대로 있는 비율 (쪽 번호가 맞는지 점검용)."""
    words = set(_WORD.findall(answer))
    return sum(w in text for w in words) / len(words) if words else 0.0


def page_check(items: list[dict], passages: list[dict]) -> list[dict]:
    """정답 쪽보다 같은 원문의 다른 쪽이 정답과 더 겹치는 문항 → 사람이 확인할 목록 (자동으로 빼지 않음)."""
    text = {p["doc_id"]: p for p in passages}
    out = []
    for it in items:
        if it["meta"]["excluded"]:
            continue
        gold = text[it["gold_evidence_ids"][0]]
        here = answer_overlap(it["gold_answer"], gold["text"])
        best = max((p for p in passages if p["parent"] == gold["parent"]),
                   key=lambda p: answer_overlap(it["gold_answer"], p["text"]))
        top = answer_overlap(it["gold_answer"], best["text"])
        if top > here or here < 0.2:
            out.append({"qid": it["qid"], "gold": gold["doc_id"], "overlap": round(here, 2),
                        "best": best["doc_id"], "best_overlap": round(top, 2)})
    return out
