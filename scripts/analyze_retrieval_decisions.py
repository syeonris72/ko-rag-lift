"""결정 근거 분석: (1) 리랭커 사용 여부, (2) N2 문맥 상한 적용 방식.

입력
- data/processed/kcl_mcqa_items.jsonl, data/index/kcl_bge-m3/ (조각 · 임베딩 · rerank_cache.jsonl)
- 리랭커 모델은 다시 돌리지 않고 캐시 점수만 사용 → 캐시가 dense 상위 40개를 모두 덮는 문항만 분석

(1) 리랭커: 같은 문항에서 dense 순위 vs 리랭크 순위 대응 비교
    hit@k (k=1,3,5,8), 상위 8개 안 정답 판례 수 · 정답 조각 수, MRR(상위 40 안)
    대응 차이의 문항 bootstrap 95% CI (10,000회), hit@8은 McNemar 정확 검정, 개수 지표는 Wilcoxon 부호순위 검정
(2) N2 상한: N1 정의(dense · rerank)별로 N0 · N1 · N2 문맥 글자 수 · Qwen3 토큰 수
    상한 12,000자를 N2 전체에 적용("total")하면 N1 조각 · 방해 조각이 몇 개 잘리는지, 정답 포함률이 어떻게 바뀌는지

출력: outputs/decisions/retrieval_decisions.json, per_item.csv
실행: .venv\\Scripts\\python scripts\\analyze_retrieval_decisions.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rag_lift.data.kcl import active_items, read_jsonl  # noqa: E402
from rag_lift.retrieval.index import RERANK_MODEL, DenseIndex, RerankCache, Retriever  # noqa: E402
from rag_lift.retrieval.noise import ContextBuilder, NoiseConfig  # noqa: E402

KS = (1, 3, 5, 8)
K_DENSE = 40
N_BOOT = 10_000
SEED = 20261214


class CacheOnlyScorer:
    """리랭커 대신 캐시만 사용. 캐시에 없는 쌍이 요청되면 오류."""

    def score(self, query, texts):
        raise RuntimeError("리랭크 캐시에 없는 쌍이 요청됨")


class PrecomputedEncoder:
    """문항 질의 임베딩을 미리 계산해 두고 사용."""

    def __init__(self, table: dict[str, np.ndarray]):
        self.table = table

    def encode(self, texts):
        return np.stack([self.table[t] for t in texts])


def query_embeddings(items: list[dict], cache_path: Path) -> dict[str, np.ndarray]:
    qs = [it["question"] for it in items]
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if len(z) == len(qs):
            return dict(zip(qs, z))
    from rag_lift.retrieval.index import STEncoder

    emb = STEncoder().encode(qs, show_progress=True)
    np.save(cache_path, emb)
    return dict(zip(qs, emb))


def rank_metrics(order: list[int], index: DenseIndex, gold: set[str]) -> dict:
    docs = [index.chunks[i]["doc_id"] for i in order]
    first = next((r for r, d in enumerate(docs, 1) if d in gold), None)
    top8 = docs[:8]
    m = {f"hit@{k}": int(any(d in gold for d in docs[:k])) for k in KS}
    m["gold_docs@8"] = len(set(top8) & gold)
    m["gold_chunks@8"] = sum(d in gold for d in top8)
    m["rr@40"] = 1.0 / first if first else 0.0
    return m


def boot_ci(diff: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    n = only_a + only_b
    p = float(stats.binomtest(only_a, n, 0.5).pvalue) if n else 1.0
    return {"dense_only": only_a, "rerank_only": only_b, "p_value": round(p, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(ROOT / "data" / "processed" / "kcl_mcqa_items.jsonl"))
    ap.add_argument("--index", default=str(ROOT / "data" / "index" / "kcl_bge-m3"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "decisions"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--model-max-len", type=int, default=16384)
    ap.add_argument("--rerank-max-len", type=int, default=1024,
                    help="리랭크 캐시를 만들 때 쓴 max_length (잘림 분석 · 캐시 파일 선택에 사용)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_dir = Path(args.index)
    items = active_items(read_jsonl(args.items))
    index = DenseIndex.load(index_dir)
    cache_name = ("rerank_cache.jsonl" if args.rerank_max_len == 1024
                  else f"rerank_cache_ml{args.rerank_max_len}.jsonl")
    cache = RerankCache(index_dir / cache_name)
    enc = PrecomputedEncoder(query_embeddings(items, index_dir / "query_emb_items.npy"))

    r_dense = Retriever(index, enc, None, k_dense=K_DENSE, k_final=8)
    r_rerank = Retriever(index, enc, CacheOnlyScorer(), cache, k_dense=K_DENSE, k_final=8)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rr_tok = AutoTokenizer.from_pretrained(RERANK_MODEL)  # 리랭커 입력 잘림 확인용

    def ntok(hits) -> int:
        return len(tok("\n\n".join(h.text for h in hits), add_special_tokens=False)["input_ids"])

    rows = []
    for it in items:
        q, gold, qid = it["question"], set(it["meta"]["gold_usable_ids"]), it["qid"]
        dense40 = r_dense.dense(q, K_DENSE)
        covered = all(cache.get(q, h.pid) is not None for h in dense40)
        row = {"qid": qid, "subject": it["meta"].get("subject"), "n_gold_docs": len(gold),
               "rerank_covered": covered, "q_tokens": len(tok(q, add_special_tokens=False)["input_ids"])}
        row.update({f"dense_{k}": v for k, v in rank_metrics([h.idx for h in dense40], index, gold).items()})

        # 리랭커 입력(질의 + 조각) 토큰 수: max_length를 넘으면 조각 뒷부분이 잘림
        q_rr = len(rr_tok(q, add_special_tokens=False)["input_ids"])
        pair_len = np.array([q_rr + len(rr_tok(h.text, add_special_tokens=False)["input_ids"]) + 4
                             for h in dense40])
        row.update({
            "rr_q_tokens": q_rr,
            "rr_pairs_truncated": float((pair_len > args.rerank_max_len).mean()),
            "rr_chunk_kept_ratio": float(np.mean(np.clip(
                (args.rerank_max_len - q_rr - 4) / (pair_len - q_rr - 4), 0, 1))),
        })

        n0 = ContextBuilder(r_dense, NoiseConfig(max_chars=args.max_chars)).build("N0", q, gold, qid)
        row.update({"n0_chars": sum(len(h.text) for h in n0), "n0_tokens": ntok(n0)})

        variants = [("dense", r_dense)] + ([("rerank", r_rerank)] if covered else [])
        for name, r in variants:
            if name == "rerank":
                order = [h.idx for h in r.rerank(q, list(dense40))]
                row.update({f"rerank_{k}": v for k, v in rank_metrics(order, index, gold).items()})
            base_only = ContextBuilder(r, NoiseConfig(max_chars=args.max_chars, n2_cap_mode="base_only"))
            total = ContextBuilder(r, NoiseConfig(max_chars=args.max_chars, n2_cap_mode="total"))
            n1 = base_only.build("N1", q, gold, qid)
            n2a = base_only.build("N2", q, gold, qid)
            n2b = total.build("N2", q, gold, qid)
            row.update({
                f"{name}_n1_chars": sum(len(h.text) for h in n1), f"{name}_n1_tokens": ntok(n1),
                f"{name}_n2_chars": sum(len(h.text) for h in n2a), f"{name}_n2_tokens": ntok(n2a),
                f"{name}_n2total_chars": sum(len(h.text) for h in n2b), f"{name}_n2total_tokens": ntok(n2b),
                f"{name}_n2total_kept_n1": sum(h.role != "distractor" for h in n2b),
                f"{name}_n2total_kept_dis": sum(h.role == "distractor" for h in n2b),
                f"{name}_n1_hit": int(any(h.doc_id in gold for h in n1)),
                f"{name}_n2total_hit": int(any(h.doc_id in gold and h.role != "distractor" for h in n2b)),
            })
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_item.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(SEED)
    res: dict = {"n_items": len(df), "n_rerank_covered": int(df.rerank_covered.sum()),
                 "rerank_cache": cache_name, "rerank_max_len": args.rerank_max_len}

    # (1) 리랭커 대응 비교
    cov = df[df.rerank_covered]
    metrics = [f"hit@{k}" for k in KS] + ["gold_docs@8", "gold_chunks@8", "rr@40"]
    rr = {}
    for m in metrics:
        a, b = cov[f"dense_{m}"].to_numpy(float), cov[f"rerank_{m}"].to_numpy(float)
        d = b - a
        lo, hi = boot_ci(d, rng) if len(d) else (np.nan, np.nan)
        entry = {"dense": round(a.mean(), 4), "rerank": round(b.mean(), 4),
                 "diff_rerank_minus_dense": round(d.mean(), 4), "ci95": [round(lo, 4), round(hi, 4)]}
        if m.startswith("hit@"):
            entry["mcnemar"] = mcnemar_exact(a, b)
        elif np.any(d != 0):
            entry["wilcoxon_p"] = round(float(stats.wilcoxon(b, a).pvalue), 4)
        rr[m] = entry
    res["reranker"] = rr
    res["reranker_by_subject"] = {
        s: {"n": len(g), "dense_hit@8": round(g["dense_hit@8"].mean(), 4),
            "rerank_hit@8": round(g["rerank_hit@8"].mean(), 4),
            "dense_gold_docs@8": round(g["dense_gold_docs@8"].mean(), 3),
            "rerank_gold_docs@8": round(g["rerank_gold_docs@8"].mean(), 3)}
        for s, g in cov.groupby("subject")
    }
    res["reranker_input_truncation"] = {
        "rerank_max_len": args.rerank_max_len,
        "query_tokens_mean": round(df.rr_q_tokens.mean(), 1),
        "query_tokens_max": int(df.rr_q_tokens.max()),
        "pairs_truncated_ratio_mean": round(df.rr_pairs_truncated.mean(), 4),
        "chunk_kept_ratio_mean": round(df.rr_chunk_kept_ratio.mean(), 4),
    }
    res["dense_all_items"] ={m: round(df[f"dense_{m}"].mean(), 4) for m in metrics}

    # (2) N2 상한
    def d(col, frame=df):
        a = frame[col].to_numpy()
        return {"mean": int(a.mean()), "p50": int(np.median(a)), "p90": int(np.percentile(a, 90)),
                "max": int(a.max())}

    n2 = {"q_tokens": d("q_tokens"), "n0_chars": d("n0_chars"), "n0_tokens": d("n0_tokens")}
    for name, frame in (("dense", df), ("rerank", cov)):
        if not len(frame):
            continue
        n2[name] = {
            "n": len(frame),
            **{c: d(f"{name}_{c}", frame) for c in
               ("n1_chars", "n1_tokens", "n2_chars", "n2_tokens", "n2total_chars", "n2total_tokens")},
            "n2_over_max_chars": int((frame[f"{name}_n2_chars"] > args.max_chars).sum()),
            "n2_max_input_tokens_incl_question": int((frame[f"{name}_n2_tokens"] + frame["q_tokens"]).max()),
            "total_mode_kept_n1_dist": frame[f"{name}_n2total_kept_n1"].astype(int).value_counts().sort_index().to_dict(),
            "total_mode_kept_distractors_dist": frame[f"{name}_n2total_kept_dis"].astype(int).value_counts().sort_index().to_dict(),
            "n1_hit": round(frame[f"{name}_n1_hit"].mean(), 4),
            "total_mode_hit": round(frame[f"{name}_n2total_hit"].mean(), 4),
        }
    n2["model_max_len"] = args.model_max_len
    n2["tokenizer"] = args.tokenizer
    res["n2_cap"] = n2

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    (out / "retrieval_decisions.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=default), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2, default=default))


if __name__ == "__main__":
    main()
