"""판례 조각 → BGE-M3 임베딩 → data/index/kcl_bge-m3/

실행: .venv\\Scripts\\python scripts\\build_index.py
"""

from __future__ import annotations

import argparse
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

from rag_lift.data.kcl import read_jsonl  # noqa: E402
from rag_lift.retrieval.chunking import chunk_passages  # noqa: E402
from rag_lift.retrieval.index import EMBED_MODEL, DenseIndex, STEncoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", default=str(ROOT / "data" / "processed" / "kcl_passages.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "index" / "kcl_bge-m3"))
    ap.add_argument("--size", type=int, default=1400)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="디버그용: 조각 수 제한")
    args = ap.parse_args()

    passages = read_jsonl(args.passages)
    chunks = chunk_passages(passages, args.size, args.overlap, usable_only=True)
    if args.limit:
        chunks = chunks[: args.limit]
    lens = np.array([len(c["text"]) for c in chunks])
    print(f"조각 {len(chunks)}개 (판례 {len({c['doc_id'] for c in chunks})}건), "
          f"길이 평균 {lens.mean():.0f} · 중앙값 {np.median(lens):.0f} · 최대 {lens.max()}", flush=True)

    t0 = time.time()
    enc = STEncoder(EMBED_MODEL, device=args.device, batch_size=args.batch_size)
    t_load = time.time() - t0

    # 긴 조각끼리 묶으면 패딩 낭비가 줄어듦 → 길이순 인코딩 후 원래 순서로 복원
    order = np.argsort(-lens)
    t1 = time.time()
    emb_sorted = enc.encode([chunks[i]["text"] for i in order], show_progress=True)
    t_enc = time.time() - t1
    emb = np.empty_like(emb_sorted)
    emb[order] = emb_sorted

    meta = {
        "embed_model": EMBED_MODEL,
        "device": args.device,
        "chunk_size": args.size,
        "chunk_overlap": args.overlap,
        "n_chunks": len(chunks),
        "n_docs": len({c["doc_id"] for c in chunks}),
        "chunk_chars_mean": float(lens.mean()),
        "chunk_chars_median": float(np.median(lens)),
        "chunk_chars_max": int(lens.max()),
        "model_load_s": round(t_load, 1),
        "encode_s": round(t_enc, 1),
        "encode_s_per_chunk": round(t_enc / len(chunks), 3),
    }
    DenseIndex(chunks, emb).save(Path(args.out), meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
