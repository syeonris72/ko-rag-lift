"""실행 결과(results.jsonl) → 채점표.

- 객관식: 모델 답 기호 == 정답 기호 (구조 단계에서 이미 계산한 correct 를 다시 확인)
- 답 없음(형식 실패가 재시도 후에도 남음) = 오답 (결정 003 5절)
- 서술형(answer_type=free): 채점 모델 점수(0~2) ÷ 2 를 correct 로 씀 → lift 는 0~1 척도. 점수가 없으면 오류
- 반복(rep)이 여러 번이면 문항 점수 = 반복 평균 → 분석의 단위는 문항
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

KEYS = ["dataset", "model", "structure", "noise", "qid"]
COND = ["model", "structure", "noise"]
MAX_SCORE = 2          # 서술형 채점 만점


def load_results(run_dir: str | Path) -> tuple[list[dict], dict]:
    """(결과 레코드, manifest). 같은 run_key 가 여러 번 있으면 마지막 것만 씀."""
    run_dir = Path(run_dir)
    recs: dict[str, dict] = {}
    path = run_dir / "results.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                recs[r.get("run_key") or json.dumps([r.get(k) for k in KEYS + ["rep"]])] = r
    mpath = run_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    return list(recs.values()), manifest


def is_free(rec: dict) -> bool:
    return rec.get("answer_type", "mcqa") == "free"


def _correct(r: dict, judge: dict[str, int]) -> float:
    ans, gold = r.get("answer"), r.get("gold_answer")
    if not is_free(r):
        return int(ans is not None and gold is not None and ans == gold)
    if ans is None:
        return 0.0          # 답 없음 = 0점 (채점 모델에 보내지 않음)
    if r["run_key"] not in judge:
        raise ValueError(f"채점 점수 없음: {r['run_key']} → scripts/judge_run.py 로 먼저 채점할 것")
    return judge[r["run_key"]] / MAX_SCORE


def to_frame(records: Iterable[dict], judge: dict[str, int] | None = None) -> pd.DataFrame:
    """실행 1건 = 1행. judge: 서술형 run_key → 0~2점."""
    judge = judge or {}
    rows = []
    for r in records:
        ans, gold = r.get("answer"), r.get("gold_answer")
        pt, ct = int(r.get("prompt_tokens") or 0), int(r.get("completion_tokens") or 0)
        rows.append({
            "dataset": r.get("dataset", ""),
            "qid": r["qid"],
            "model": r["model"],
            "structure": r["structure"],
            "noise": r["noise"],
            "rep": int(r.get("rep", 1)),
            "answer": ans,
            "gold_answer": gold,
            "correct": _correct(r, judge),
            "answered": int(ans is not None),
            "format_failed": int(bool(r.get("format_failures"))),
            "format_unrecovered": int(bool(r.get("format_unrecovered"))),
            "answer_unrecovered": int(ans is None),
            "fallback": int(bool(r.get("fallbacks"))),
            "thinking_leak": int((r.get("thinking_leaks") or 0) > 0),
            "n_calls": int(r.get("n_calls") or 0),
            "n_searches": len(r.get("searches") or []),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "total_tokens": pt + ct,
        })
    cols = ["dataset", "qid", "model", "structure", "noise", "rep", "answer", "gold_answer", "correct",
            "answered", "format_failed", "format_unrecovered", "answer_unrecovered", "fallback", "thinking_leak",
            "n_calls", "n_searches", "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"]
    return pd.DataFrame(rows, columns=cols)


NUMERIC = ["correct", "answered", "format_failed", "format_unrecovered", "answer_unrecovered", "fallback",
           "thinking_leak", "n_calls", "n_searches", "prompt_tokens", "completion_tokens", "reasoning_tokens",
           "total_tokens"]


def item_scores(df: pd.DataFrame) -> pd.DataFrame:
    """(모델, 구조, 잡음, 문항)별 반복 평균. n_reps 열 추가."""
    if df.empty:
        return pd.DataFrame(columns=KEYS + NUMERIC + ["n_reps"])
    g = df.groupby(KEYS, as_index=False)
    out = g[NUMERIC].mean()
    out["n_reps"] = g.size()["size"].to_numpy()
    return out


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """조건별 정확도 · 형식 실패율 · 비용 (문항 평균 기준)."""
    items = item_scores(df)
    if items.empty:
        return pd.DataFrame()
    g = items.groupby(COND)
    out = g.agg(
        n_items=("qid", "nunique"),
        reps=("n_reps", "max"),
        acc=("correct", "mean"),
        answered=("answered", "mean"),
        format_failed=("format_failed", "mean"),
        format_unrecovered=("format_unrecovered", "mean"),
        answer_unrecovered=("answer_unrecovered", "mean"),
        fallback=("fallback", "mean"),
        thinking_leak=("thinking_leak", "mean"),
        calls=("n_calls", "mean"),
        searches=("n_searches", "mean"),
        prompt_tokens=("prompt_tokens", "mean"),
        completion_tokens=("completion_tokens", "mean"),
        reasoning_tokens=("reasoning_tokens", "mean"),
        total_tokens=("total_tokens", "mean"),
    ).reset_index()
    return out
