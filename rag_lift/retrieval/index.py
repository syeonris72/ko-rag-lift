"""임베딩(BGE-M3 dense) · FAISS 내적 인덱스 · 리랭커(bge-reranker-v2-m3).

- 임베딩은 L2 정규화 → 내적 = 코사인 유사도
- 리랭커 점수는 디스크 캐시 (질의 해시 · pid 기준)로 재실행 시 재계산하지 않음
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class PairScorer(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> np.ndarray: ...


class STEncoder:
    """sentence-transformers 기반 dense 임베딩."""

    def __init__(self, model_name: str = EMBED_MODEL, device: str = "cpu",
                 max_seq_length: int = 1024, batch_size: int = 8):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.model_name = model_name

    def encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        v = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=show_progress)
        return v.astype("float32")


class CEReranker:
    """CrossEncoder 기반 리랭커."""

    def __init__(self, model_name: str = RERANK_MODEL, device: str = "cpu",
                 max_length: int = 1024, batch_size: int = 8):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.batch_size = batch_size
        self.model_name = model_name

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype="float32")
        s = self.model.predict([(query, t) for t in texts], batch_size=self.batch_size,
                               show_progress_bar=False)
        return np.asarray(s, dtype="float32")


class DenseIndex:
    """조각 목록 + 정규화 임베딩 + FAISS IndexFlatIP."""

    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        import faiss

        if len(chunks) != len(embeddings):
            raise ValueError("조각 수와 임베딩 수가 다름")
        self.chunks = chunks
        self.emb = np.ascontiguousarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.pid_to_idx = {c["pid"]: i for i, c in enumerate(chunks)}
        self.by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            self.by_doc.setdefault(c["doc_id"], []).append(i)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        D, I = self.index.search(qvec.reshape(1, -1).astype("float32"), min(k, len(self)))
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]

    def all_scores(self, qvec: np.ndarray) -> np.ndarray:
        """모든 조각과의 코사인 유사도 (조각 수가 수천 개라 전수 계산)."""
        return self.emb @ qvec.astype("float32")

    def save(self, out_dir: Path, meta: dict | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(out_dir / "embeddings.npy", self.emb)
        (out_dir / "meta.json").write_text(json.dumps(meta or {}, ensure_ascii=False, indent=2),
                                           encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path) -> "DenseIndex":
        in_dir = Path(in_dir)
        with open(in_dir / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [json.loads(l) for l in f if l.strip()]
        return cls(chunks, np.load(in_dir / "embeddings.npy"))


def _qhash(query: str) -> str:
    return hashlib.sha1(query.encode("utf-8")).hexdigest()[:16]


class RerankCache:
    """(질의 해시, pid) → 리랭커 점수. JSONL에 덧붙여 저장."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.data: dict[tuple[str, str], float] = {}
        if self.path and self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.data[(r["q"], r["pid"])] = r["s"]

    def get(self, q: str, pid: str) -> float | None:
        return self.data.get((_qhash(q), pid))

    def put_many(self, q: str, pids: Sequence[str], scores: Sequence[float]) -> None:
        h = _qhash(q)
        rows = []
        for pid, s in zip(pids, scores):
            self.data[(h, pid)] = float(s)
            rows.append(json.dumps({"q": h, "pid": pid, "s": round(float(s), 6)}))
        if self.path and rows:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(rows) + "\n")


@dataclass
class Hit:
    idx: int
    pid: str
    doc_id: str
    text: str
    dense_score: float
    rerank_score: float | None = None
    role: str = "retrieved"  # retrieved | gold | adjacent | distractor

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("pid", "doc_id", "text", "dense_score", "rerank_score", "role")}


class Retriever:
    """dense 상위 k_dense → 리랭크 → 상위 k_final."""

    def __init__(self, index: DenseIndex, encoder: TextEncoder, reranker: PairScorer | None = None,
                 rerank_cache: RerankCache | None = None, k_dense: int = 40, k_final: int = 8):
        self.index = index
        self.encoder = encoder
        self.reranker = reranker
        self.cache = rerank_cache or RerankCache(None)
        self.k_dense = k_dense
        self.k_final = k_final
        self._qvec_cache: dict[str, np.ndarray] = {}

    def embed_query(self, query: str) -> np.ndarray:
        v = self._qvec_cache.get(query)
        if v is None:
            v = self.encoder.encode([query])[0]
            self._qvec_cache[query] = v
        return v

    def _hit(self, i: int, dense: float, role: str = "retrieved") -> Hit:
        c = self.index.chunks[i]
        return Hit(i, c["pid"], c["doc_id"], c["text"], dense, None, role)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if self.reranker is None:
            return hits
        missing = [h for h in hits if self.cache.get(query, h.pid) is None]
        if missing:
            s = self.reranker.score(query, [h.text for h in missing])
            self.cache.put_many(query, [h.pid for h in missing], s)
        for h in hits:
            h.rerank_score = self.cache.get(query, h.pid)
        return sorted(hits, key=lambda h: -h.rerank_score)

    def dense(self, query: str, k: int | None = None) -> list[Hit]:
        qv = self.embed_query(query)
        return [self._hit(i, s) for i, s in self.index.search(qv, k or self.k_dense)]

    def retrieve(self, query: str, k_final: int | None = None) -> list[Hit]:
        return self.rerank(query, self.dense(query))[: (k_final or self.k_final)]
