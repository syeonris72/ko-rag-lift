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
    ap.add_argument("--rerank-sample", type=int, default=None,
                    help="리랭크(N1 · N2)는 시드 고정 표본 n문항에만 적용 (CPU 시간 절약). dense 지표는 전체 문항")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--rerank-max-len", type=int, default=1024)
    ap.add_argument("--rerank-cache", default=None,
                    help="리랭크 점수 캐시 파일 (기본: 인덱스 폴더/rerank_cache.jsonl, max_len이 1024가 아니면 rerank_cache_ml{N}.jsonl)")
    args = ap.parse_args()

    items = active_items(read_jsonl(args.items))
    if args.limit:
        items = items[: args.limit]
    rerank_qids = {it["qid"] for it in items}
    if args.rerank_sample and args.rerank_sample < len(items):
        rng = np.random.default_rng(args.seed)
        rerank_qids = {items[i]["qid"] for i in rng.choice(len(items), args.rerank_sample, replace=False)}
    index = DenseIndex.load(Path(args.index))
    retriever = Retriever(
        index, STEncoder(EMBED_MODEL, device=args.device),
        CEReranker(RERANK_MODEL, device=args.device, max_length=args.rerank_max_len),
        RerankCache(Path(args.rerank_cache) if args.rerank_cache else
                    Path(args.index) / ("rerank_cache.jsonl" if args.rerank_max_len == 1024
                                        else f"rerank_cache_ml{args.rerank_max_len}.jsonl")),
    )
    builder = ContextBuilder(retriever, NoiseConfig(max_chars=args.max_chars, n2_cap_mode="base_only"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for it in tqdm(items, desc="items"):
        q, gold = it["question"], set(it["meta"]["gold_usable_ids"])
        dense40 = retriever.dense(q, 40)
        n0 = builder.build("N0", q, gold, it["qid"])
        row = {
            "qid": it["qid"],
            "subject": it["meta"].get("subject"),
            "n_gold_docs": len(gold),
            "dense@8": hit_any(dense40[:8], gold),
            "dense@40": hit_any(dense40, gold),
            "chars_n0": sum(len(h.text) for h in n0), "k_n0": len(n0),
            "n0_all_gold": all(h.doc_id in gold for h in n0),
            "reranked": it["qid"] in rerank_qids,
        }
        if row["reranked"]:
            reranked = retriever.rerank(q, list(dense40))
            n1 = builder.build("N1", q, gold, it["qid"])
            n2 = builder.build("N2", q, gold, it["qid"])
            row.update({
                "rerank@8": hit_any(reranked[:8], gold),
                "gold_docs_in_n1": len({h.doc_id for h in n1} & gold),
                "n1_pids": [h.pid for h in n1],
                "chars_n1": sum(len(h.text) for h in n1), "k_n1": len(n1),
                "chars_n2": sum(len(h.text) for h in n2), "k_n2": len(n2),
                "n2_distractors": sum(h.role == "distractor" for h in n2),
                "n2_gold_in_distractors": any(h.role == "distractor" and h.doc_id in gold for h in n2),
            })
        rows.append(row)
    elapsed = time.time() - t0
    rr_rows = [r for r in rows if r["reranked"]]

    with open(out / "per_item.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def rate(key, rs=rows):
        return round(float(np.mean([r[key] for r in rs])), 4) if rs else None

    by_subj = collections.defaultdict(list)
    for r in rows:
        by_subj[r["subject"]].append(r)

    def dist(key, rs):
        a = np.array([r[key] for r in rs])
        return {"mean": int(a.mean()), "p50": int(np.median(a)), "p90": int(np.percentile(a, 90)),
                "max": int(a.max())} if len(a) else None

    summary = {
        "n_items": len(rows),
        "n_items_reranked": len(rr_rows),
        "recall_all_items": {k: rate(k) for k in ("dense@8", "dense@40")},
        "recall_rerank_sample": {k: rate(k, rr_rows) for k in ("dense@8", "dense@40", "rerank@8")},
        "recall_by_subject": {s: {"n": len(rs), "dense@8": rate("dense@8", rs), "dense@40": rate("dense@40", rs)}
                              for s, rs in by_subj.items()},
        "n0_all_gold": all(r["n0_all_gold"] for r in rows),
        "context_chars": {"n0": dist("chars_n0", rows), "n1": dist("chars_n1", rr_rows),
                          "n2": dist("chars_n2", rr_rows)},
        "k": {"n0": dist("k_n0", rows), "n1": dist("k_n1", rr_rows), "n2": dist("k_n2", rr_rows)},
        "elapsed_s": round(elapsed, 1),
        "s_per_item": round(elapsed / max(1, len(rows)), 2),
    }
    if rr_rows:
        summary.update({
            "mean_gold_docs_in_n1": round(float(np.mean([r["gold_docs_in_n1"] for r in rr_rows])), 2),
            "n2_over_max_chars": int(sum(r["chars_n2"] > args.max_chars for r in rr_rows)),
            "n2_all_have_5_distractors": all(r["n2_distractors"] == 5 for r in rr_rows),
            "n2_any_gold_in_distractors": any(r["n2_gold_in_distractors"] for r in rr_rows),
        })
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
