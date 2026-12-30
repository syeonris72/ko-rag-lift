"""개발용 문항 분리 (결정 012): 데이터마다 30문항을 떼어 프롬프트 · 채점 확인에만 쓰고 판정에는 쓰지 않음.

- 실험 대상 문항(meta.excluded 아님) 중 시드 고정 무작위 n개 → meta.split = "dev", 나머지 → "test"
- 제외 문항은 split 을 두지 않음
- 준비 스크립트를 다시 돌려도 같은 문항이 뽑히도록 qid 순서 기준으로 뽑음
"""
from __future__ import annotations

import random

DEV_SIZE = 30
DEV_SEED = 20261229
SPLITS = ("dev", "test")


def mark_split(items: list[dict], n: int = DEV_SIZE, seed: int = DEV_SEED) -> list[dict]:
    active = sorted((it for it in items if not it["meta"].get("excluded")), key=lambda it: it["qid"])
    if n > len(active):
        raise ValueError(f"개발용 {n}문항을 뽑기에 문항이 모자람 ({len(active)}개)")
    dev = {it["qid"] for it in random.Random(seed).sample(active, n)}
    for it in items:
        it["meta"].pop("split", None)
        if not it["meta"].get("excluded"):
            it["meta"]["split"] = "dev" if it["qid"] in dev else "test"
    return items
