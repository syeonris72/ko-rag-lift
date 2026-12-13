"""KCL MCQA (lbox/kcl, kcl_mcqa) 로더 → 공통 스키마 (Item, Passage).

원본 구조
- 문항: meta, question, A~E, label, supporting_precedents
- supporting_precedents: 문자열 목록, 각 문자열은 JSON 객체 1개 {"[사건번호]": "판례 본문"}
- 본문 줄바꿈이 문자 그대로의 백슬래시-n("\\n")으로 저장된 경우가 있어 실제 줄바꿈으로 복원

판례 풀
- 전체 문항의 supporting_precedents를 사건번호 기준으로 중복 제거해 하나의 검색 코퍼스로 사용
- 본문이 비었거나 주문 한 줄뿐인 판례는 usable=False로 표시 (풀에는 남겨 둠)
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

DATASET_NAME = "kcl_mcqa"
HF_PATH = "lbox/kcl"
HF_CONFIG = "kcl_mcqa"
CHOICE_KEYS = ("A", "B", "C", "D", "E")
PASSAGE_SOURCE = "kcl_precedent"

# 이 길이(글자 수) 미만이면 판결 이유가 없는 판례로 보고 usable=False
MIN_USABLE_CHARS = 300

_META_RE = re.compile(r"(\d+)회차\s+(\S+)\s+선택형\s+문\s*(\d+)")


def clean_text(text: str) -> str:
    """문자 그대로의 '\\n'·'\\t'를 실제 문자로 바꾸고 앞뒤 공백 제거."""
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    text = text.replace("\r\n", "\n")
    return text.strip()


def parse_case_no(key: str) -> str:
    """'[2003다16238]' → '2003다16238'."""
    return key.strip().strip("[]").strip()


def parse_precedent(raw: str) -> tuple[str, str]:
    """supporting_precedents 원소 1개 → (사건번호, 정리된 본문)."""
    obj = json.loads(raw)
    if not isinstance(obj, dict) or len(obj) != 1:
        raise ValueError(f"판례 항목은 키 1개짜리 JSON 객체여야 함: {raw[:80]!r}")
    (key, text), = obj.items()
    return parse_case_no(key), clean_text(text or "")


def parse_meta(meta: str) -> dict[str, Any]:
    """'변호사 시험 13회차 민사법 선택형 문  1.' → 회차·과목·문항 번호."""
    m = _META_RE.search(meta)
    if not m:
        return {"raw": meta}
    return {
        "raw": meta,
        "exam_round": int(m.group(1)),
        "subject": m.group(2),
        "number": int(m.group(3)),
    }


def format_question(stem: str, choices: dict[str, str]) -> str:
    """모델에게 보여 줄 질문: 발문 + 보기 A~E."""
    lines = [stem.strip(), ""]
    lines += [f"{k}. {choices[k].strip()}" for k in CHOICE_KEYS]
    return "\n".join(lines)


def is_usable(text: str) -> bool:
    return len(text) >= MIN_USABLE_CHARS


def convert(rows: Iterable[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """원본 행 목록 → (items, passages).

    - doc_id는 사건번호가 처음 등장한 순서대로 prec_0001, prec_0002, ...
    - 같은 사건번호에 다른 본문이 있으면 오류 (현재 데이터에는 없음)
    """
    case_to_doc: dict[str, str] = {}
    passages: dict[str, dict] = {}
    items: list[dict] = []

    for i, row in enumerate(rows, start=1):
        choices = {k: row[k].strip() for k in CHOICE_KEYS}
        label = row["label"].strip()
        if label not in CHOICE_KEYS:
            raise ValueError(f"{i}번째 문항의 정답 기호가 A~E가 아님: {label!r}")

        gold_ids: list[str] = []
        for raw in row["supporting_precedents"]:
            case_no, text = parse_precedent(raw)
            doc_id = case_to_doc.get(case_no)
            if doc_id is None:
                doc_id = f"prec_{len(case_to_doc) + 1:04d}"
                case_to_doc[case_no] = doc_id
                passages[doc_id] = {
                    "pid": doc_id,
                    "doc_id": doc_id,
                    "text": text,
                    "source": PASSAGE_SOURCE,
                    "case_no": case_no,
                    "n_chars": len(text),
                    "usable": is_usable(text),
                }
            elif passages[doc_id]["text"] != text:
                raise ValueError(f"같은 사건번호에 다른 본문: {case_no}")
            if doc_id not in gold_ids:
                gold_ids.append(doc_id)

        qid = f"{DATASET_NAME}_{i:04d}"
        items.append({
            "dataset": DATASET_NAME,
            "qid": qid,
            "question": format_question(row["question"], choices),
            "answer_type": "mcqa",
            "choices": choices,
            "gold_answer": label,
            "gold_evidence_ids": gold_ids,
            "answerable": True,
            "meta": {
                **parse_meta(row.get("meta", "")),
                "stem": row["question"].strip(),
                "gold_usable_ids": [d for d in gold_ids if passages[d]["usable"]],
            },
        })

    # 사용 가능한 정답 판례가 없으면 N0 조건을 만들 수 없음 → 모든 조건에서 제외
    # (조건마다 분석 문항이 달라지지 않게 하기 위함, 2026-12-13 사용자 결정)
    for it in items:
        excluded = not it["meta"]["gold_usable_ids"]
        it["meta"]["excluded"] = excluded
        if excluded:
            it["meta"]["exclude_reason"] = "no_usable_gold_evidence"

    return items, list(passages.values())


def active_items(items: list[dict]) -> list[dict]:
    """실험 대상 문항만 (meta.excluded=True 제외)."""
    return [it for it in items if not it["meta"].get("excluded", False)]


def load_raw(cache_dir: str | None = None):
    """Hugging Face에서 원본 test split 로드."""
    from datasets import load_dataset

    return load_dataset(HF_PATH, HF_CONFIG, split="test", cache_dir=cache_dir)


def write_jsonl(path, records: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
