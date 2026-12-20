"""구조 기여도(lift)와 가설 검정용 비교표.

lift(m, S, n) = Acc(m, S, n) − Acc(m, S1, n)   (README · 실험설계서)
- 같은 모델 · 같은 잡음 조건의 S1 과 문항 대응 비교, 문항 bootstrap 95% 구간
- S0 은 검색이 없어 noise="none" 으로 한 번만 돌림 → N0 · N1 · N2 각각의 S1 과 비교할 때 같은 S0 을 씀
- 토큰당 lift = lift ÷ (S 토큰 − S1 토큰) × 1,000 (문항 평균 토큰). 토큰 차이가 0 이하이면 계산하지 않음
  총 토큰(입력 + 출력) 기준과 출력 토큰 기준을 둘 다 냄

표
- lift_table    : 모든 (모델, 구조, 잡음)의 lift                      → Q1 · H3 (S1 정확도 열과 같이 봄)
- noise_trend   : 같은 구조의 lift 가 잡음 조건 사이에서 바뀐 양           → H4
- budget_table  : S3 vs 예산 변형(S1-B · S2-B), S2 vs S2-B              → H5
- model_contrast: 같은 구조 · 잡음에서 두 모델의 lift 차이               → H2 (계열이 다르면 뒤집힘)
- sign_stability: 계열 안 크기 사다리에서 lift 부호가 유지되는 비율       → H1
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd

from .stats import N_BOOT, SEED, bootstrap_mean_ci, mcnemar_exact, sign_of

BASELINE = "S1"
NO_NOISE = "none"   # runner.config.NO_NOISE 와 같음 (분석은 openai 없이도 돌게 실행기를 불러오지 않음)
NOISE_STEPS = (("N0", "N1"), ("N1", "N2"), ("N0", "N2"))
BUDGET_PAIRS = (("S3", "S1-B"), ("S3", "S2-B"), ("S2", "S2-B"))


def broadcast_s0(items: pd.DataFrame) -> pd.DataFrame:
    """noise='none' 인 구조(S0)를 데이터에 있는 잡음 조건마다 복사."""
    none = items[items["noise"] == NO_NOISE]
    if none.empty:
        return items
    noises = sorted(n for n in items["noise"].unique() if n != NO_NOISE)
    rest = items[items["noise"] != NO_NOISE]
    return pd.concat([rest] + [none.assign(noise=n) for n in noises], ignore_index=True)


def _series(items: pd.DataFrame, model: str, structure: str, noise: str, col: str) -> pd.Series:
    sub = items[(items["model"] == model) & (items["structure"] == structure) & (items["noise"] == noise)]
    return sub.set_index("qid")[col]


def _paired(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, list[str]]:
    common = sorted(set(a.index) & set(b.index))
    return a.loc[common].to_numpy(float), b.loc[common].to_numpy(float), common


def _per_1k(lift: float, dtok: float) -> float:
    return float(lift / dtok * 1000) if dtok > 0 else float("nan")


def lift_table(items: pd.DataFrame, *, baseline: str = BASELINE, n_boot: int = N_BOOT,
               seed: int = SEED) -> pd.DataFrame:
    items = broadcast_s0(items)
    rows = []
    conds = items[["model", "structure", "noise"]].drop_duplicates().sort_values(["model", "structure", "noise"])
    for model, structure, noise in conds.itertuples(index=False):
        if structure == baseline:
            continue
        base = _series(items, model, baseline, noise, "correct")
        if base.empty:
            continue
        s = _series(items, model, structure, noise, "correct")
        b, x, qids = _paired(base, s)
        if not qids:
            continue
        diff = x - b
        lift = float(diff.mean())
        lo, hi = bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
        mc = mcnemar_exact(b, x)
        tok_b, tok_x, _ = _paired(_series(items, model, baseline, noise, "total_tokens"),
                                  _series(items, model, structure, noise, "total_tokens"))
        out_b, out_x, _ = _paired(_series(items, model, baseline, noise, "completion_tokens"),
                                  _series(items, model, structure, noise, "completion_tokens"))
        call_b, call_x, _ = _paired(_series(items, model, baseline, noise, "n_calls"),
                                    _series(items, model, structure, noise, "n_calls"))
        rows.append({
            "model": model, "structure": structure, "noise": noise, "n_items": len(qids),
            "acc_s1": float(b.mean()), "acc": float(x.mean()), "lift": lift, "ci_lo": lo, "ci_hi": hi,
            "sign": sign_of(lift, lo, hi),
            "only_structure_correct": mc["b_only"], "only_s1_correct": mc["a_only"], "mcnemar_p": mc["p"],
            "tokens_s1": float(tok_b.mean()), "tokens": float(tok_x.mean()),
            "lift_per_1k_tokens": _per_1k(lift, float(tok_x.mean() - tok_b.mean())),
            "out_tokens_s1": float(out_b.mean()), "out_tokens": float(out_x.mean()),
            "lift_per_1k_out_tokens": _per_1k(lift, float(out_x.mean() - out_b.mean())),
            "calls_s1": float(call_b.mean()), "calls": float(call_x.mean()),
        })
    return pd.DataFrame(rows)


def _lift_vec(items, model, structure, noise, baseline=BASELINE) -> pd.Series:
    s = _series(items, model, structure, noise, "correct")
    b = _series(items, model, baseline, noise, "correct")
    common = sorted(set(s.index) & set(b.index))
    return (s.loc[common] - b.loc[common]).astype(float)


def noise_trend(items: pd.DataFrame, *, baseline: str = BASELINE, steps: Iterable[tuple[str, str]] = NOISE_STEPS,
                n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Δ = lift(S, 뒤 잡음) − lift(S, 앞 잡음). 문항별 lift 차이로 bootstrap."""
    items = broadcast_s0(items)
    rows = []
    pairs = items[["model", "structure"]].drop_duplicates().sort_values(["model", "structure"])
    for model, structure in pairs.itertuples(index=False):
        if structure == baseline:
            continue
        for lo_n, hi_n in steps:
            a = _lift_vec(items, model, structure, lo_n, baseline)
            b = _lift_vec(items, model, structure, hi_n, baseline)
            va, vb, qids = _paired(a, b)
            if not qids:
                continue
            d = vb - va
            lo, hi = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
            rows.append({"model": model, "structure": structure, "from": lo_n, "to": hi_n, "n_items": len(qids),
                         "lift_from": float(va.mean()), "lift_to": float(vb.mean()), "delta": float(d.mean()),
                         "ci_lo": lo, "ci_hi": hi, "sign": sign_of(float(d.mean()), lo, hi)})
    return pd.DataFrame(rows)


def budget_table(items: pd.DataFrame, *, pairs: Iterable[tuple[str, str]] = BUDGET_PAIRS,
                 n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """diff = Acc(a) − Acc(b), 같은 모델 · 같은 잡음 · 같은 문항."""
    rows = []
    conds = items[["model", "noise"]].drop_duplicates().sort_values(["model", "noise"])
    for model, noise in conds.itertuples(index=False):
        for sa, sb in pairs:
            a = _series(items, model, sa, noise, "correct")
            b = _series(items, model, sb, noise, "correct")
            va, vb, qids = _paired(a, b)
            if not qids:
                continue
            d = va - vb
            lo, hi = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
            mc = mcnemar_exact(vb, va)
            ta, tb, _ = _paired(_series(items, model, sa, noise, "completion_tokens"),
                                _series(items, model, sb, noise, "completion_tokens"))
            rows.append({"model": model, "noise": noise, "a": sa, "b": sb, "n_items": len(qids),
                         "acc_a": float(va.mean()), "acc_b": float(vb.mean()), "diff": float(d.mean()),
                         "ci_lo": lo, "ci_hi": hi, "sign": sign_of(float(d.mean()), lo, hi), "mcnemar_p": mc["p"],
                         "out_tokens_a": float(ta.mean()), "out_tokens_b": float(tb.mean())})
    return pd.DataFrame(rows)


def model_contrast(items: pd.DataFrame, model_meta: dict | None = None, *, baseline: str = BASELINE,
                   n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """같은 구조 · 잡음에서 lift(모델 A) − lift(모델 B), 두 모델이 모두 푼 문항만."""
    items = broadcast_s0(items)
    meta = model_meta or {}
    rows = []
    models = sorted(items["model"].unique())
    conds = items[["structure", "noise"]].drop_duplicates().sort_values(["structure", "noise"])
    for structure, noise in conds.itertuples(index=False):
        if structure == baseline:
            continue
        for ma, mb in combinations(models, 2):
            a = _lift_vec(items, ma, structure, noise, baseline)
            b = _lift_vec(items, mb, structure, noise, baseline)
            va, vb, qids = _paired(a, b)
            if not qids:
                continue
            d = va - vb
            lo, hi = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
            fa, fb = _meta(meta, ma), _meta(meta, mb)
            rows.append({"structure": structure, "noise": noise, "model_a": ma, "model_b": mb,
                         "family_a": fa.get("family"), "family_b": fb.get("family"),
                         "size_a": fa.get("size_b"), "size_b": fb.get("size_b"),
                         "same_family": fa.get("family") is not None and fa.get("family") == fb.get("family"),
                         "n_items": len(qids), "lift_a": float(va.mean()), "lift_b": float(vb.mean()),
                         "diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "sign": sign_of(float(d.mean()), lo, hi)})
    return pd.DataFrame(rows)


def _meta(meta: dict, model: str) -> dict:
    m = meta.get(model) or {}
    return m if isinstance(m, dict) else getattr(m, "__dict__", {})


def sign_stability(lifts: pd.DataFrame, model_meta: dict | None = None) -> pd.DataFrame:
    """계열 × 구조 × 잡음마다 크기 사다리의 lift 부호.

    - stability: 점추정 부호(+ / − / 0)가 가장 많은 부호와 같은 모델 비율
    - significant_reversal: 신뢰구간 기준 '+' 인 모델과 '-' 인 모델이 함께 있음 → H1 기각 조건
    계열 정보(model_meta)가 없는 모델은 빼고, 모델이 2개 미만인 계열은 stability 를 비움
    """
    meta = model_meta or {}
    if lifts.empty:
        return pd.DataFrame()
    df = lifts.copy()
    df["family"] = [_meta(meta, m).get("family") for m in df["model"]]
    df["size_b"] = [_meta(meta, m).get("size_b") for m in df["model"]]
    df = df[df["family"].notna()]
    rows = []
    for (fam, structure, noise), g in df.groupby(["family", "structure", "noise"]):
        g = g.sort_values("size_b")
        point = np.sign(g["lift"].to_numpy())
        vals, counts = np.unique(point, return_counts=True)
        majority = vals[np.argmax(counts)] if len(vals) else 0
        n = len(g)
        rows.append({
            "family": fam, "structure": structure, "noise": noise, "n_models": n,
            "ladder": " · ".join(f"{m}({s}) {l:+.3f}[{sg}]" for m, s, l, sg in
                                 zip(g["model"], g["size_b"], g["lift"], g["sign"])),
            "majority_sign": {1.0: "+", -1.0: "-", 0.0: "0"}[float(majority)],
            "stability": float((point == majority).mean()) if n >= 2 else float("nan"),
            "significant_reversal": bool(("+" in set(g["sign"])) and ("-" in set(g["sign"]))),
        })
    return pd.DataFrame(rows)
