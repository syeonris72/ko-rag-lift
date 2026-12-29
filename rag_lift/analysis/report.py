"""실행 폴더 → 채점 · 분석 결과 (CSV + report.md + summary.json).

outputs/runs/<이름>/analysis/
- accuracy.csv        조건별 정확도 · 형식 실패율 · 호출 수 · 토큰
- lift.csv            lift · 95% CI · McNemar · 토큰당 lift
- noise_trend.csv     잡음 조건 사이 lift 변화 (H4)
- budget.csv          S3 vs 예산 변형 (H5)
- model_contrast.csv  모델 쌍 lift 차이 (H2)
- sign_stability.csv  계열 안 lift 부호 (H1)
- report.md           위 표 요약
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..scoring import accuracy_table, item_scores, load_results, to_frame
from ..scoring.judge import load_scores
from .lift import budget_table, lift_table, model_contrast, noise_trend, sign_stability
from .stats import N_BOOT, SEED

TABLES = ("accuracy", "lift", "noise_trend", "budget", "model_contrast", "sign_stability")


def analyze_frame(df: pd.DataFrame, model_meta: dict | None = None, *, n_boot: int = N_BOOT,
                  seed: int = SEED) -> dict[str, pd.DataFrame]:
    items = item_scores(df)
    lifts = lift_table(items, n_boot=n_boot, seed=seed)
    return {
        "accuracy": accuracy_table(df),
        "lift": lifts,
        "noise_trend": noise_trend(items, n_boot=n_boot, seed=seed),
        "budget": budget_table(items, n_boot=n_boot, seed=seed),
        "model_contrast": model_contrast(items, model_meta, n_boot=n_boot, seed=seed),
        "sign_stability": sign_stability(lifts, model_meta),
    }


def analyze_run(run_dir: str | Path, out_dir: str | Path | None = None, *, n_boot: int = N_BOOT,
                seed: int = SEED) -> dict[str, pd.DataFrame]:
    run_dir = Path(run_dir)
    records, manifest = load_results(run_dir)
    meta = (manifest.get("config") or {}).get("model_meta") or {}
    tables = analyze_frame(to_frame(records, load_scores(run_dir)), meta, n_boot=n_boot, seed=seed)
    out = Path(out_dir) if out_dir else run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    summary = {
        "run_dir": str(run_dir), "experiment": manifest.get("experiment"), "mode": manifest.get("mode"),
        "prompt_fingerprint": manifest.get("prompt_fingerprint"), "n_results": len(records),
        "n_boot": n_boot, "seed": seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(tables, summary), encoding="utf-8")
    return tables


# ---------------------------------------------------------------------- markdown
def _fmt(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _ci(row, est="lift") -> str:
    return f"{row[est]:+.3f} [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]"


def _md(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "(해당 없음)\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def render_markdown(t: dict[str, pd.DataFrame], summary: dict) -> str:
    parts = [f"# 분석 결과: {summary.get('experiment')} ({summary.get('mode')})\n",
             f"- 결과 {summary.get('n_results')}건, 프롬프트 {summary.get('prompt_fingerprint')}, "
             f"bootstrap {summary.get('n_boot'):,}회 (시드 {summary.get('seed')})\n"]
    if summary.get("mode") == "mock":
        parts.append("- **모의 모델 결과**: 실제 모델 성능이 아님 (실행기 · 채점 점검용)\n")

    a = t["accuracy"]
    parts.append("\n## 1. 조건별 정확도 · 형식 실패 · 비용\n")
    parts.append(_md(
        ["모델", "구조", "잡음", "문항", "정확도", "답 없음", "대체 규칙", "호출", "입력 토큰", "출력 토큰"],
        [[r.model, r.structure, r.noise, str(r.n_items), _fmt(r.acc), _fmt(r.answer_unrecovered), _fmt(r.fallback),
          _fmt(r.calls, 2), _fmt(r.prompt_tokens, 0), _fmt(r.completion_tokens, 0)] for r in a.itertuples()]
        if not a.empty else []))

    lf = t["lift"]
    parts.append("\n## 2. lift = Acc(구조) − Acc(S1), 95% CI\n")
    parts.append("- 부호: `+` · `-` = 신뢰구간이 0을 포함하지 않음, `0` = 포함\n\n")
    parts.append(_md(
        ["모델", "구조", "잡음", "S1 정확도", "lift [95% CI]", "부호", "McNemar p", "토큰당 lift (1k)"],
        [[r["model"], r["structure"], r["noise"], _fmt(r["acc_s1"]), _ci(r), r["sign"], _fmt(r["mcnemar_p"]),
          _fmt(r["lift_per_1k_tokens"], 4)] for _, r in lf.iterrows()]))

    nt = t["noise_trend"]
    parts.append("\n## 3. 잡음에 따른 lift 변화 (H4)\n")
    parts.append(_md(
        ["모델", "구조", "잡음", "lift 앞 → 뒤", "변화 [95% CI]", "부호"],
        [[r["model"], r["structure"], f"{r['from']} → {r['to']}", f"{r['lift_from']:+.3f} → {r['lift_to']:+.3f}",
          _ci(r, "delta"), r["sign"]] for _, r in nt.iterrows()]))

    bt = t["budget"]
    parts.append("\n## 4. 예산 맞춤 비교 (H5)\n")
    parts.append(_md(
        ["모델", "잡음", "비교", "정확도", "차이 [95% CI]", "부호", "출력 토큰"],
        [[r["model"], r["noise"], f"{r['a']} − {r['b']}", f"{r['acc_a']:.3f} / {r['acc_b']:.3f}", _ci(r, "diff"),
          r["sign"], f"{r['out_tokens_a']:.0f} / {r['out_tokens_b']:.0f}"] for _, r in bt.iterrows()]))

    mc = t["model_contrast"]
    parts.append("\n## 5. 모델 간 lift 차이 (H2)\n")
    parts.append(_md(
        ["구조", "잡음", "모델 A − B", "같은 계열", "lift A / B", "차이 [95% CI]", "부호"],
        [[r["structure"], r["noise"], f"{r['model_a']} − {r['model_b']}", "예" if r["same_family"] else "아니오",
          f"{r['lift_a']:+.3f} / {r['lift_b']:+.3f}", _ci(r, "diff"), r["sign"]] for _, r in mc.iterrows()]))

    ss = t["sign_stability"]
    parts.append("\n## 6. 계열 안 lift 부호 안정성 (H1)\n")
    parts.append(_md(
        ["계열", "구조", "잡음", "모델 수", "크기순 lift [부호]", "안정성", "유의한 부호 반전"],
        [[r["family"], r["structure"], r["noise"], str(r["n_models"]), r["ladder"], _fmt(r["stability"], 2),
          "있음" if r["significant_reversal"] else "없음"] for _, r in ss.iterrows()]))
    return "".join(parts)
