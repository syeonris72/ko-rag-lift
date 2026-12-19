"""문항 대응(paired) 비교 통계.

- bootstrap: 문항을 복원 추출해 평균 차이를 다시 계산 (기본 10,000회, 백분위 95% 구간)
  결정 001 · 002 의 검색 비교와 같은 방식 · 같은 기본 시드
- McNemar 정확 검정: 두 조건 모두 0/1 점수(반복 1회)일 때만, 엇갈린 문항 수로 이항 검정 (양측)
"""
from __future__ import annotations

from math import comb

import numpy as np

N_BOOT = 10_000
SEED = 20261213
ALPHA = 0.05


def bootstrap_mean_ci(diff: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED,
                      alpha: float = ALPHA) -> tuple[float, float]:
    """문항별 차이 diff 의 평균에 대한 백분위 bootstrap 구간. 문항이 없으면 (nan, nan)."""
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, 2_000_000 // n)          # 메모리: 한 번에 약 2백만 개씩
    for s in range(0, n_boot, step):
        k = min(step, n_boot - s)
        idx = rng.integers(0, n, size=(k, n))
        means[s:s + k] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """a · b: 같은 문항의 0/1 점수. b_only = b 만 맞힘, a_only = a 만 맞힘."""
    a = np.asarray(a)
    b = np.asarray(b)
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        return {"a_only": None, "b_only": None, "p": None}
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(a_only, b_only)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return {"a_only": a_only, "b_only": b_only, "p": min(1.0, float(p))}


def sign_of(est: float, lo: float, hi: float) -> str:
    """신뢰구간 기준 부호: '+' (구간 > 0), '-' (구간 < 0), '0' (0 포함)."""
    if np.isnan(lo) or np.isnan(hi):
        return "?"
    if lo > 0:
        return "+"
    if hi < 0:
        return "-"
    return "0"
