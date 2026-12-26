"""S3 확인 실험 채점 (결정 008): 네 변형과 S1 을 문항별로 짝지어 비교.

| 변형 | 근거 | 검증 | 출처 |
|---|---|---|---|
| A | 선택된 것 | 있음 | 원본 S3 최종 답 |
| B | 선택된 것 | 없음 | 원본 S3 종합 답 |
| C | 유지 | 없음 | 확인 실험 종합 답 |
| D | 유지 | 있음 | 확인 실험 최종 답 |

"평균" 행: 문항마다 잡음 3조건 차이를 평균한 뒤 문항 단위로 bootstrap (같은 문항의 조건들은 서로 독립이 아님).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..runner.runner import MANIFEST, RESULTS, read_jsonl
from .stats import N_BOOT, SEED, bootstrap_mean_ci, sign_of

VARIANTS = ("S1", "A", "B", "C", "D")
PAIRS = (                      # (이름, 높은 쪽, 기준, 확인하는 것)
    ("C-B", "C", "B", "근거 유지 효과"),
    ("B-A", "B", "A", "검증 제거 효과 (선택된 근거)"),
    ("C-D", "C", "D", "검증 제거 효과 (근거 유지)"),
    ("A-S1", "A", "S1", "현재 S3 lift"),
    ("B-S1", "B", "S1", "검증 제거 lift"),
    ("C-S1", "C", "S1", "근거 유지 · 검증 제거 lift"),
    ("D-S1", "D", "S1", "근거 유지 · 검증 lift"),
)
KEYS = ["model", "noise", "qid", "rep"]


def _final(rec: dict) -> dict:
    return next(s for s in rec["steps"] if s["step"] == "s3_final")


def _key(rec: dict) -> tuple:
    return tuple(rec[k] for k in KEYS)


def to_scores(source: list[dict], replay: list[dict]) -> pd.DataFrame:
    """문항 × 모델 × 잡음마다 S1 · A · B · C · D 의 0/1 점수. 확인 실험이 끝난 것만."""
    s1 = {_key(r): r for r in source if r["structure"] == "S1"}
    s3 = {_key(r): r for r in source if r["structure"] == "S3"}
    rows = []
    for r in replay:
        k = _key(r)
        if k not in s1 or k not in s3:
            raise ValueError(f"원본에 짝이 없는 결과: {k}")
        gold = r["gold_answer"]
        if gold != s3[k]["gold_answer"]:
            raise ValueError(f"정답이 원본과 다름: {k}")
        old, new = _final(s3[k]), _final(r)
        ans = {"S1": s1[k]["answer"], "A": old["final"], "B": old["synth"], "C": new["synth"], "D": new["final"]}
        rows.append({**dict(zip(KEYS, k)), **{v: int(a is not None and a == gold) for v, a in ans.items()},
                     "changed": new["synth"] != new["final"],
                     "n_shown_old": len(old["evidence_shown"]), "n_shown_new": len(new["evidence_shown"]),
                     "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                     "format_unrecovered": len(r["format_unrecovered"])})
    df = pd.DataFrame(rows)
    if df.duplicated(KEYS).any():
        raise ValueError("확인 실험 결과에 중복 실행이 있음")
    return df


def compare(df: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    rows = []
    noises = sorted(df["noise"].unique())
    for m, g in df.groupby("model", sort=True):
        per_noise = [(n, gg.groupby("qid")[list(VARIANTS)].mean()) for n, gg in g.groupby("noise", sort=True)]
        counts = g.groupby("qid")["noise"].nunique()
        full = g[g["qid"].isin(counts[counts == len(noises)].index)]
        avg = full.groupby(["qid", "noise"])[list(VARIANTS)].mean().groupby("qid").mean()
        for noise, t in per_noise + ([("평균", avg)] if len(noises) > 1 else []):
            for name, hi, lo, what in PAIRS:
                d = (t[hi] - t[lo]).to_numpy()
                est = float(d.mean()) if len(d) else float("nan")
                a, b = bootstrap_mean_ci(d, n_boot=n_boot, seed=seed)
                rows.append({"model": m, "noise": noise, "pair": name, "what": what, "n_items": len(d),
                             "diff": est, "ci_lo": a, "ci_hi": b, "sign": sign_of(est, a, b)})
    return pd.DataFrame(rows)


def accuracy(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["model", "noise"]).agg(
        n_items=("qid", "size"), **{v: (v, "mean") for v in VARIANTS},
        n_shown_old=("n_shown_old", "mean"), n_shown_new=("n_shown_new", "mean"),
        prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
        format_unrecovered=("format_unrecovered", "sum"),
    ).reset_index()


def verify_effect(df: pd.DataFrame) -> pd.DataFrame:
    """근거를 유지했을 때 검증이 답을 바꾼 건: 고침 / 망침."""
    d = df.assign(fixed=(df["C"] == 0) & (df["D"] == 1), broken=(df["C"] == 1) & (df["D"] == 0))
    return d.groupby(["model", "noise"])[["changed", "fixed", "broken"]].sum().astype(int).reset_index()


def _md(df: pd.DataFrame) -> str:
    f = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)])


def analyze_replay(run_dir: str | Path, source_dir: str | Path, out_dir: str | Path | None = None, *,
                   n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, pd.DataFrame]:
    run_dir, source_dir = Path(run_dir), Path(source_dir)
    man = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    if man["replay"]["source"] != source_dir.name:
        raise ValueError(f"이 결과의 원본은 {man['replay']['source']} (받은 값: {source_dir.name})")
    df = to_scores(read_jsonl(source_dir / RESULTS), read_jsonl(run_dir / RESULTS))
    planned = man["n_items"] * len(man["models"]) * len(man["config"]["conditions"]["S3"]) * man["config"]["reps"]
    tables = {"accuracy": accuracy(df), "compare": compare(df, n_boot=n_boot, seed=seed),
              "verify": verify_effect(df)}
    out = Path(out_dir) if out_dir else run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    head = ["# S3 확인 실험 채점", ""]
    if man["mode"] == "mock":
        head += ["**모의 모델 결과: C · D 의 정확도와 비교 수치는 의미 없음 (동작 확인용)**", ""]
    head += [f"- 원본: {source_dir.name} · 결과 {len(df)} / 계획 {planned}건"
             + (" (**미완료**)" if len(df) < planned else ""),
             "- A 현재 S3 · B 검증 제거 · C 근거 유지 + 검증 제거 · D 근거 유지 + 검증",
             f"- 95% 구간: 문항 bootstrap {n_boot:,}회 (시드 {seed}), 다중 비교 보정 없음", ""]
    body = []
    for title, name in (("정확도 · 근거 수 · 토큰", "accuracy"), ("변형 비교", "compare"),
                        ("검증이 답을 바꾼 건 (근거 유지)", "verify")):
        body += [f"## {title}", "", _md(tables[name]), ""]
    (out / "report.md").write_text("\n".join(head + body), encoding="utf-8")
    return tables
