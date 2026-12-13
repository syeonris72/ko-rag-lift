import numpy as np
import pytest

from rag_lift.retrieval.chunking import chunk_passages, chunk_text
from rag_lift.retrieval.index import DenseIndex, RerankCache, Retriever
from rag_lift.retrieval.noise import ContextBuilder, NoiseConfig, apply_char_cap, insert_at_random


# --- 청킹 ---------------------------------------------------------------

def test_chunk_length_and_overlap():
    text = "\n".join(f"{i}번 문단입니다. " + "가나다라마 " * 60 for i in range(20))
    chunks = chunk_text(text, size=1400, overlap=200)
    assert len(chunks) > 1
    assert all(len(c) <= 1400 for c in chunks)
    for prev, cur in zip(chunks, chunks[1:]):
        head = cur.split("\n", 1)[0]
        assert head and prev.endswith(head)  # 앞 조각 끝부분이 겹침으로 붙음


def test_chunk_prefers_paragraph_boundary():
    paras = ["가" * 500, "나" * 500, "다" * 500]
    chunks = chunk_text("\n".join(paras), size=1400, overlap=0)
    assert chunks == ["가" * 500 + "\n" + "나" * 500, "다" * 500]


def test_chunk_splits_very_long_paragraph():
    chunks = chunk_text("가" * 5000, size=1400, overlap=200)
    assert all(len(c) <= 1400 for c in chunks)
    assert "".join(c.split("\n")[-1] for c in chunks) == "가" * 5000


def test_chunk_passages_skips_unusable_and_ids():
    ps = [
        {"doc_id": "prec_0001", "text": "짧음", "usable": False},
        {"doc_id": "prec_0002", "text": "가" * 3000, "usable": True},
    ]
    cs = chunk_passages(ps)
    assert {c["doc_id"] for c in cs} == {"prec_0002"}
    assert cs[0]["pid"] == "prec_0002#c000"


# --- 가짜 인코더 · 리랭커 ------------------------------------------------

VOCAB = list("가나다라마바사아자차")


class FakeEncoder:
    """글자 빈도 벡터 (정규화)."""

    def encode(self, texts):
        v = np.array([[t.count(ch) for ch in VOCAB] for t in texts], dtype="float32") + 1e-3
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeReranker:
    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += len(texts)
        q = FakeEncoder().encode([query])[0]
        return FakeEncoder().encode(texts) @ q


def _make_index():
    # 문서 d0~d9: 각자 한 글자 위주, 문서당 조각 3개
    chunks = []
    for d, ch in enumerate(VOCAB):
        for j in range(3):
            chunks.append({"pid": f"d{d}#c{j}", "doc_id": f"d{d}", "text": ch * (10 - j) + "가" * j})
    enc = FakeEncoder()
    return DenseIndex(chunks, enc.encode([c["text"] for c in chunks])), enc


@pytest.fixture
def builder():
    idx, enc = _make_index()
    r = Retriever(idx, enc, FakeReranker(), k_dense=40, k_final=8)
    return ContextBuilder(r, NoiseConfig(k_final=8, n_distractors=5, max_chars=None))


def test_n0_contains_only_gold(builder):
    hits = builder.build("N0", "나나나", gold_doc_ids=["d1", "d2"])
    assert hits and {h.doc_id for h in hits} <= {"d1", "d2"}
    assert {"d1", "d2"} <= {h.doc_id for h in hits}  # 정답 판례마다 1개 이상
    assert len(hits) == 6  # 정답 조각이 8개보다 적으면 있는 만큼만


def test_n0_caps_at_k_final(builder):
    hits = builder.build("N0", "나", gold_doc_ids=["d1", "d2", "d3", "d4"])
    assert len(hits) == 8
    assert {"d1", "d2", "d3", "d4"} <= {h.doc_id for h in hits}


def test_n1_reranked_top8(builder):
    hits = builder.build("N1", "다다다")
    assert len(hits) == 8
    assert hits[0].doc_id == "d2"
    scores = [h.rerank_score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_n2_has_5_distractors_without_gold(builder):
    gold = ["d2", "d3"]
    n1 = builder.build("N1", "다다다라")
    n2 = builder.build("N2", "다다다라", gold_doc_ids=gold, seed_key="q1")
    dis = [h for h in n2 if h.role == "distractor"]
    assert len(dis) == 5
    assert not {h.doc_id for h in dis} & set(gold)
    assert not {h.pid for h in dis} & {h.pid for h in n1}
    assert [h.pid for h in n2 if h.role != "distractor"] == [h.pid for h in n1]  # N1 순서 유지


def test_n2_is_deterministic(builder):
    a = builder.build("N2", "다다", gold_doc_ids=["d2"], seed_key="q1")
    b = builder.build("N2", "다다", gold_doc_ids=["d2"], seed_key="q1")
    assert [h.pid for h in a] == [h.pid for h in b]


def test_char_cap():
    idx, enc = _make_index()
    r = Retriever(idx, enc, None)
    hits = r.dense("가", k=5)
    capped = apply_char_cap(hits, max_chars=len(hits[0].text) + len(hits[1].text))
    assert len(capped) == 2
    assert len(apply_char_cap(hits, max_chars=1)) == 1  # 최소 1개


def test_n2_cap_modes():
    idx, enc = _make_index()
    r = Retriever(idx, enc, FakeReranker())
    base_only = ContextBuilder(r, NoiseConfig(max_chars=50, n2_cap_mode="base_only"))
    total = ContextBuilder(r, NoiseConfig(max_chars=50, n2_cap_mode="total"))
    a = base_only.build("N2", "다", ["d2"], "q")
    b = total.build("N2", "다", ["d2"], "q")
    assert sum(h.role == "distractor" for h in a) == 5
    assert sum(len(h.text) for h in b) <= 50


def test_insert_at_random_keeps_order():
    from rag_lift.retrieval.index import Hit
    base = [Hit(i, f"b{i}", "d", "", 0.0) for i in range(8)]
    extra = [Hit(i, f"e{i}", "x", "", 0.0) for i in range(5)]
    out = insert_at_random(base, extra, seed=7)
    assert [h.pid for h in out if h.pid.startswith("b")] == [f"b{i}" for i in range(8)]
    assert len(out) == 13


def test_rerank_cache_reused(tmp_path):
    idx, enc = _make_index()
    rr = FakeReranker()
    path = tmp_path / "rr.jsonl"
    Retriever(idx, enc, rr, RerankCache(path)).retrieve("다다")
    first = rr.calls
    rr2 = FakeReranker()
    Retriever(idx, enc, rr2, RerankCache(path)).retrieve("다다")
    assert first > 0 and rr2.calls == 0
