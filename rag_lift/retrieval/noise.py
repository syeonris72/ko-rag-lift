"""잡음 조건별 근거 구성 (N0 · N1 · N2).

- N0: 정답 판례 조각만. 정답 판례마다 질의와 가장 유사한 조각 1개씩 먼저 넣고,
      남는 자리는 정답 판례의 나머지 조각을 유사도 순으로 채움 (최대 k_final개)
- N1: 실제 검색 (dense 상위 40 → 리랭크 → 상위 k_final)
- N2: N1 + 방해 조각 n_distractors개
      방해 조각 = 이 문항의 정답 판례가 아닌 조각 중 질의와 dense 유사도가 가장 높은 것
      (판례 풀 전체가 다른 문항들의 정답 판례이므로 "다른 문항의 정답 판례 조각"과 같음)
      N1 순서는 유지한 채 방해 조각을 시드 고정 무작위 위치에 끼워 넣음
- 문맥 총량 상한 max_chars: 앞에서부터 담다가 넘으면 중단 (최소 1개)
  N2의 상한 적용 방식(n2_cap_mode)
    "base_only": N1 부분에만 상한 적용 후 방해 조각을 더함 (방해 조각 수 보장, 총량은 상한 초과 가능)
    "total":     방해 조각을 끼운 뒤 전체에 상한 적용 (총량 보장, 방해 조각 수가 줄 수 있음)

S2 · S3의 추가 검색도 같은 builder.build(condition, 새 질의, ...)를 호출해 같은 잡음 정책을 적용
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable

from .index import Hit, Retriever

NOISE_CONDITIONS = ("N0", "N1", "N2")


@dataclass
class NoiseConfig:
    k_final: int = 8
    n_distractors: int = 5
    max_chars: int | None = 12000
    n2_cap_mode: str = "base_only"  # "base_only" | "total"
    # N0 에서 정답 조각이 k_final 보다 적을 때 (결정 009)
    #   "gold_only": 정답 문서 조각만 (KCL, 판례 하나가 문서 하나)
    #   "adjacent": 같은 원문(parent)의 가까운 쪽 조각으로 채움 (Allganize, 쪽 하나가 문서 하나 · 설계서 3.4)
    n0_fill: str = "gold_only"

    def __post_init__(self):
        if self.n0_fill not in ("gold_only", "adjacent"):
            raise ValueError(f"n0_fill 은 gold_only 또는 adjacent (받은 값: {self.n0_fill})")


def apply_char_cap(hits: list[Hit], max_chars: int | None) -> list[Hit]:
    if max_chars is None:
        return list(hits)
    out, total = [], 0
    for h in hits:
        if out and total + len(h.text) > max_chars:
            break
        out.append(h)
        total += len(h.text)
    return out


def _seed(*parts: str) -> int:
    return int(hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12], 16)


def insert_at_random(base: list[Hit], extra: list[Hit], seed: int) -> list[Hit]:
    """base 순서를 유지하며 extra를 무작위 위치에 끼움 (시드 고정)."""
    rng = random.Random(seed)
    slots = ["b"] * len(base) + ["e"] * len(extra)
    rng.shuffle(slots)
    bi, ei, out = iter(base), iter(extra), []
    for s in slots:
        out.append(next(bi) if s == "b" else next(ei))
    return out


class ContextBuilder:
    def __init__(self, retriever: Retriever, cfg: NoiseConfig | None = None):
        self.r = retriever
        self.cfg = cfg or NoiseConfig()

    # --- 조건별 ---
    def n0(self, query: str, gold_doc_ids: Iterable[str]) -> list[Hit]:
        idx = self.r.index
        scores = idx.all_scores(self.r.embed_query(query))
        per_doc = []
        for d in gold_doc_ids:
            ids = sorted(idx.by_doc.get(d, []), key=lambda i: -scores[i])
            if ids:
                per_doc.append(ids)
        firsts = sorted((ids[0] for ids in per_doc), key=lambda i: -scores[i])
        rest = sorted((i for ids in per_doc for i in ids[1:]), key=lambda i: -scores[i])
        chosen = (firsts + rest)[: self.cfg.k_final]
        hits = [self.r._hit(i, float(scores[i]), role="gold") for i in chosen]
        if self.cfg.n0_fill == "adjacent" and len(hits) < self.cfg.k_final:
            near = self._adjacent(chosen, scores)[: self.cfg.k_final - len(hits)]
            hits += [self.r._hit(i, float(scores[i]), role="adjacent") for i in near]
        return hits

    def _adjacent(self, gold_idx: list[int], scores) -> list[int]:
        """정답 조각과 같은 원문의 나머지 조각: 쪽 거리 → 유사도 순."""
        chunks = self.r.index.chunks
        gold_pages: dict[str, set[int]] = {}
        for i in gold_idx:
            gold_pages.setdefault(chunks[i]["parent"], set()).add(chunks[i]["page"])
        out = []
        for i, c in enumerate(chunks):
            pages = gold_pages.get(c.get("parent"))
            if pages and c["page"] not in pages:
                out.append((min(abs(c["page"] - p) for p in pages), -scores[i], i))
        return [i for *_, i in sorted(out)]

    def n1(self, query: str) -> list[Hit]:
        return self.r.retrieve(query, self.cfg.k_final)

    def distractors(self, query: str, gold_doc_ids: Iterable[str], exclude_pids: set[str]) -> list[Hit]:
        idx = self.r.index
        gold = set(gold_doc_ids)
        scores = idx.all_scores(self.r.embed_query(query))
        out = []
        for i in scores.argsort()[::-1]:
            c = idx.chunks[int(i)]
            if c["doc_id"] in gold or c["pid"] in exclude_pids:
                continue
            out.append(self.r._hit(int(i), float(scores[i]), role="distractor"))
            if len(out) == self.cfg.n_distractors:
                break
        return out

    def build(self, condition: str, query: str, gold_doc_ids: Iterable[str] = (),
              seed_key: str = "") -> list[Hit]:
        gold_doc_ids = list(gold_doc_ids)
        if condition in ("N0", "N2") and not gold_doc_ids:
            raise ValueError(f"{condition} 조건에는 정답 판례 ID가 필요함")
        cap = self.cfg.max_chars
        if condition == "N0":
            return apply_char_cap(self.n0(query, gold_doc_ids), cap)
        if condition == "N1":
            return apply_char_cap(self.n1(query), cap)
        if condition == "N2":
            base = self.n1(query)
            if self.cfg.n2_cap_mode == "base_only":
                base = apply_char_cap(base, cap)
            dis = self.distractors(query, gold_doc_ids, {h.pid for h in base})
            mixed = insert_at_random(base, dis, _seed(seed_key, query))
            if self.cfg.n2_cap_mode == "total":
                mixed = apply_char_cap(mixed, cap)
            return mixed
        raise ValueError(f"알 수 없는 잡음 조건: {condition}")
