"""KoBLEX (daehuikim/KoBLEX) 로더 → 공통 스키마 (Item, Passage). 결정 012 검증 데이터.

원본 (GitHub experiments/source/)
- koblex.jsonl: id, question, answer, background, contexts, n_hops (+ 영어 번역)
  contexts = 정답 조문 목록 [{index, hierarchy, content, ...}]
- statute.jsonl: 항(項) 단위 조문 233,544건 {index, hierarchy, content}

변환
- 문서(doc_id) = 조문 한 줄. 본문 = "hierarchy\\ncontent" (법령 이름 · 조 번호가 content 에 없어서 붙임)
- 정답 조문 = contexts 의 (hierarchy, content) 가 같은 조문. hierarchy 만으로는 겹치는 줄이 있어 본문까지 비교
  말뭉치는 호(號)를 줄마다 나눴지만 contexts 는 항 본문과 호를 합쳐 둔 것이 있음 (2026-12-30 확인, 33건)
  → 같지 않으면 같은 hierarchy 와 그 아래 호 줄 중 본문이 contexts 에 그대로 들어 있는 줄을 모두 정답으로 봄
  → 그래도 없고 같은 hierarchy 줄이 하나뿐이면 그 줄 (말뭉치 본문에 이미지 태그가 섞인 1건)
- 문항 = [상황] 배경 + [질문] 질문. 답은 서술형 (judge 채점)
- 정답 조문을 말뭉치에서 하나라도 찾지 못한 문항은 meta.excluded (KCL 로더와 같은 방식)
"""
from __future__ import annotations

import bisect
import re
from typing import Iterable

DATASET_NAME = "koblex"
PASSAGE_SOURCE = "koblex_statute"
SOURCE_REPO = "https://github.com/daehuikim/KoBLEX"


def clean(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def statute_id(n: int) -> str:
    return f"kbx{n:06d}"


def statute_key(row: dict) -> tuple[str, str]:
    return clean(row["hierarchy"]), clean(row["content"])


def format_question(background: str, question: str) -> str:
    return f"[상황]\n{clean(background)}\n\n[질문]\n{clean(question)}"


def convert(qa_rows: Iterable[dict], statute_rows: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """(koblex.jsonl 행, statute.jsonl 행) → (items, passages)."""
    passages, by_key = [], {}
    for n, r in enumerate(statute_rows, start=1):
        h, c = statute_key(r)
        pid = statute_id(n)
        passages.append({"pid": pid, "doc_id": pid, "text": f"{h}\n{c}", "source": PASSAGE_SOURCE,
                         "hierarchy": h, "n_chars": len(c), "usable": bool(c)})
        by_key.setdefault((h, c), []).append(pid)

    hier = sorted({h for h, _ in by_key})
    by_hier: dict[str, list[tuple[str, str]]] = {}
    for (h, c), ids in by_key.items():
        by_hier.setdefault(h, []).extend((pid, c) for pid in ids)

    def split_match(h: str, content: str) -> list[str]:
        """같은 hierarchy 또는 그 아래 호 · 목 줄 중 본문이 정답 본문 안에 그대로 있는 줄 (공백 차이는 무시)."""
        out, whole = [], _nospace(content)
        i = bisect.bisect_left(hier, h)
        while i < len(hier) and (hier[i] == h or hier[i].startswith(h + " ")):
            out.extend(pid for pid, c in by_hier[hier[i]] if c and _nospace(c) in whole)
            i += 1
        if not out and len(by_hier.get(h, [])) == 1:   # 본문 표기만 다른 줄 (말뭉치 쪽에 이미지 태그 등, 1건)
            out = [by_hier[h][0][0]]
        return sorted(out)

    items = []
    for i, r in enumerate(qa_rows, start=1):
        gold, missing = [], []
        for ctx in r["contexts"]:
            ids = by_key.get(statute_key(ctx)) or split_match(*statute_key(ctx))
            if ids:
                gold.extend(x for x in ids if x not in gold)
            else:
                missing.append(clean(ctx["hierarchy"]))
        meta = {"source_id": r["id"], "n_hops": r.get("n_hops"), "question_only": clean(r["question"]),
                "gold_hierarchy": [clean(c["hierarchy"]) for c in r["contexts"]], "excluded": bool(missing)}
        if missing:
            meta["exclude_reason"] = "gold_statute_missing"
            meta["gold_missing"] = missing
        items.append({
            "dataset": DATASET_NAME, "qid": f"{DATASET_NAME}_{i:04d}",
            "question": format_question(r.get("background", ""), r["question"]),
            "answer_type": "free", "gold_answer": clean(r["answer"]), "gold_evidence_ids": gold,
            "answerable": True, "meta": meta,
        })
    return items, passages


_SENT = re.compile(r"(?<=[다요음함]\.)\s+|(?<=[?!])\s+")   # "2023. 6. 1." 같은 날짜에서는 나누지 않음


def draft_checklist(answer: str) -> list[str]:
    """정답 문장 → 확인 항목 초안 (문장 하나 = 항목 하나). 사람이 고친 뒤 고정해서 씀."""
    return [s.strip() for s in _SENT.split(clean(answer).replace("\n", " ")) if s.strip()]
