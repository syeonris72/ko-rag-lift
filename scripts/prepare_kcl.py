"""KCL MCQA → data/processed/kcl_mcqa_items.jsonl, kcl_passages.jsonl, kcl_stats.json

실행: .venv\\Scripts\\python scripts\\prepare_kcl.py
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.data import kcl  # noqa: E402

CHUNK_SIZE, CHUNK_OVERLAP = 1400, 200  # 2단계 청킹 가정 (조각 수 추정용)


def pct(values, ps=(0, 10, 25, 50, 75, 90, 95, 100)) -> dict:
    a = np.asarray(values)
    return {f"p{p}": int(np.percentile(a, p)) for p in ps} | {"mean": int(a.mean())}


def est_chunks(n: int) -> int:
    if n == 0:
        return 0
    return max(1, math.ceil((n - CHUNK_OVERLAP) / (CHUNK_SIZE - CHUNK_OVERLAP)))


def build_stats(items: list[dict], passages: list[dict]) -> dict:
    by_id = {p["doc_id"]: p for p in passages}
    usable = [p for p in passages if p["usable"]]
    n_gold = [len(it["gold_evidence_ids"]) for it in items]
    n_gold_usable = [len(it["meta"]["gold_usable_ids"]) for it in items]
    return {
        "n_items": len(items),
        "n_items_active": len(kcl.active_items(items)),
        "excluded_items": [it["qid"] for it in items if it["meta"]["excluded"]],
        "items_by_subject": dict(collections.Counter(it["meta"].get("subject") for it in items)),
        "items_by_round": dict(collections.Counter(it["meta"].get("exam_round") for it in items)),
        "label_dist": dict(sorted(collections.Counter(it["gold_answer"] for it in items).items())),
        "n_passages": len(passages),
        "n_passages_usable": len(usable),
        "n_passages_unusable": len(passages) - len(usable),
        "unusable_examples": [
            {"case_no": p["case_no"], "text": p["text"][:60]}
            for p in passages if not p["usable"]
        ][:8],
        "passage_chars_all": pct([p["n_chars"] for p in passages]),
        "passage_chars_usable": pct([p["n_chars"] for p in usable]),
        "total_chars_usable": int(sum(p["n_chars"] for p in usable)),
        "est_chunks_usable": int(sum(est_chunks(p["n_chars"]) for p in usable)),
        "gold_per_item": dict(sorted(collections.Counter(n_gold).items())),
        "gold_usable_per_item": dict(sorted(collections.Counter(n_gold_usable).items())),
        "items_without_gold": [it["qid"] for it in items if not it["gold_evidence_ids"]],
        "items_without_usable_gold": [it["qid"] for it in items if not it["meta"]["gold_usable_ids"]],
        "passages_shared_by_items": int(sum(
            1 for c in collections.Counter(d for it in items for d in it["gold_evidence_ids"]).values() if c > 1
        )),
        "question_chars": pct([len(it["question"]) for it in items]),
        "_check_all_gold_in_pool": all(d in by_id for it in items for d in it["gold_evidence_ids"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--hf-cache", default=os.environ.get("HF_DATASETS_CACHE", str(ROOT / "data" / "hf_cache")))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = kcl.load_raw(cache_dir=args.hf_cache)
    items, passages = kcl.convert(rows)

    kcl.write_jsonl(out / "kcl_mcqa_items.jsonl", items)
    kcl.write_jsonl(out / "kcl_passages.jsonl", passages)
    stats = build_stats(items, passages)
    (out / "kcl_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
