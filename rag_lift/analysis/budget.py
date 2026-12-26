"""S1-B · S2-B 출력 상한을 S3 실제 평균 출력에 맞추기 (결정 007).

스모크 테스트 결과에서 모델별 S3 평균 출력 토큰을 계산 → 실험 설정 budget_output 에 붙일 값.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

S3 = "S3"


def s3_mean_output(records: Iterable[dict[str, Any]], noise: str | None = None) -> dict[str, dict[str, float]]:
    """모델별 S3 출력 토큰(completion_tokens, 단계 전부 합) 평균.

    noise 를 주면 그 잡음 조건만. 반환: {모델: {"mean": 평균, "n": 실행 수}}
    """
    sums: dict[str, list[int]] = {}
    for r in records:
        if r.get("structure") != S3:
            continue
        if noise is not None and r.get("noise") != noise:
            continue
        sums.setdefault(r["model"], []).append(int(r.get("completion_tokens") or 0))
    return {m: {"mean": sum(v) / len(v), "n": len(v)} for m, v in sorted(sums.items()) if v}


def budget_output_from_s3(stats: dict[str, dict[str, float]], models: Iterable[str] | None = None,
                          round_to: int = 10) -> dict[str, int]:
    """평균을 round_to 단위로 올림해 budget_output 값으로. models 를 주면 그 모델만 (예: thinking 되는 모델)."""
    keep = set(models) if models is not None else None
    out = {}
    for m, s in stats.items():
        if keep is not None and m not in keep:
            continue
        out[m] = int(math.ceil(s["mean"] / round_to) * round_to)
    return out
