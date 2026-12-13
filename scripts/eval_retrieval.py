"""검색 품질 · 잡음 조건 문맥 크기 점검.

- Recall@k: 정답 판례 조각이 상위 k개에 1개 이상 포함된 문항 비율 (실험 대상 문항 기준)
  dense@8, dense@40(리랭크 후보 상한), rerank@8(= N1)
- N0 · N1 · N2 문맥 글자 수, 상한(12,000자) 초과 문항 수
- 결과: outputs/retrieval_eval/summary.json, per_item.jsonl

실행: .venv\\Scripts\\python scripts\\eval_retrieval.py [--limit 20]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from tqdm import tqdm  # noqa: E402

from rag_lift.data.kcl import active_items, read_jsonl  # noqa: E402
from rag_lift.retrieval.index import (  # noqa: E402
    EMBED_MODEL, RERANK_MODEL, CEReranker, DenseIndex, RerankCache, Retriever, STEncoder,
)
from rag_lift.retrieval.noise import ContextBuilder, NoiseConfig  # noqa: E402


def hit_any(hits, gold: set[str]) -> bool:
    return any(h.doc_id in gold for h in hits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(ROOT / "data" / "processed" / "kcl_mcqa_items.jsonl"))
    ap.add_argument("--index", default=str(ROOT / "data" / "index" / "kcl_bge-m3"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "retrieval_eval"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-chars", type=int, default=12000)
    args = ap.parse_args()

    items = active_items(read_jsonl(args.items))
    if args.limit:
        items = items[: args.limit]
    index = DenseIndex.load(Path(args.index))
    retriever = Retriever(
        index, STEncoder(EMBED_MODEL, device=args.device),
        CEReranker(RERANK_MODEL, device=args.device),
        RerankCache(Path(args.index) / "rerank_cache.jsonl"),
    )
    builder = ContextBuilder(retriever, NoiseConfig(max_chars=args.max_chars, n2_cap_mode="base_only"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for it in tqdm(items, desc="items"):
        q, gold = it["question"], set(it["meta"]["gold_usable_ids"])
        dense40 = retriever.dense(q, 40)
        reranked = retriever.rerank(q, list(dense40))
        n0 = builder.build("N0", q, gold, it["qid"])
        n1 = builder.build("N1", q, gold, it["qid"])
        n2 = builder.build("N2", q, gold, it["qid"])
        rows.append({
            "qid": it["qid"],
            "subject": it["meta"].get("subject"),
            "n_gold_docs": len(gold),
            "dense@8": hit_any(dense40[:8], gold),
            "dense@40": hit_any(dense40, gold),
            "rerank@8": hit_any(reranked[:8], gold),
            "gold_docs_in_n1": len({h.doc_id for h in n1} & gold),
            "n1_pids": [h.pid for h in n1],
            "chars_n0": sum(len(h.text) for h in n0), "k_n0": len(n0),
            "chars_n1": sum(len(h.text) for h in n1), "k_n1": len(n1),
            "chars_n2": sum(len(h.text) for h in n2), "k_n2": len(n2),
            "n2_distractors": sum(h.role == "distractor" for h in n2),
            "n2_gold_in_distractors": any(h.role == "distractor" and h.doc_id in gold for h in n2),
        })
    elapsed = time.time() - t0

    with open(out / "per_item.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def rate(key, rs=rows):
        return round(float(np.mean([r[key] for r in rs])), 4) if rs else None

    by_subj = collections.defaultdict(list)
    for r in rows:
        by_subj[r["subject"]].append(r)

    def dist(key):
        a = np.array([r[key] for r in rows])
        return {"mean": int(a.mean()), "p50": int(np.median(a)), "p90": int(np.percentile(a, 90)), "max": int(a.max())}

    summary = {
        "n_items": len(rows),
        "recall": {k: rate(k) for k in ("dense@8", "dense@40", "rerank@8")},
        "recall_by_subject": {s: {"n": len(rs), **{k: rate(k, rs) for k in ("dense@8", "rerank@8")}}
                              for s, rs in by_subj.items()},
        "mean_gold_docs_in_n1": round(float(np.mean([r["gold_docs_in_n1"] for r in rows])), 2),
        "context_chars": {c: dist(f"chars_{c}") for c in ("n0", "n1", "n2")},
        "k": {c: dist(f"k_{c}") for c in ("n0", "n1", "n2")},
        "n2_over_max_chars": int(sum(r["chars_n2"] > args.max_chars for r in rows)),
        "n2_all_have_5_distractors": all(r["n2_distractors"] == 5 for r in rows),
        "n2_any_gold_in_distractors": any(r["n2_gold_in_distractors"] for r in rows),
        "elapsed_s": round(elapsed, 1),
        "s_per_item": round(elapsed / max(1, len(rows)), 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
