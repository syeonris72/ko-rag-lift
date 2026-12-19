"""5단계: 채점 · lift · bootstrap (가짜 결과 레코드, API 호출 없음)."""
import json

import numpy as np
import pandas as pd
import pytest

from rag_lift.analysis import (
    analyze_frame, analyze_run, bootstrap_mean_ci, broadcast_s0, budget_table, lift_table, mcnemar_exact,
    model_contrast, noise_trend, sign_of, sign_stability,
)
from rag_lift.scoring import accuracy_table, item_scores, load_results, to_frame

N = 100
QIDS = [f"q{i:03d}" for i in range(N)]


def rec(model, structure, noise, qid, correct, *, rep=1, pt=1000, ct=100, answered=True, **kw):
    gold = "A"
    ans = (gold if correct else "B") if answered else None
    r = {"dataset": "kcl_mcqa", "qid": qid, "model": model, "structure": structure, "noise": noise, "rep": rep,
         "answer": ans, "gold_answer": gold, "correct": bool(correct and answered), "n_calls": 1,
         "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": 0, "format_failures": [],
         "format_unrecovered": [] if answered else ["s1_answer"], "fallbacks": [], "thinking_leaks": 0,
         "searches": [], "run_key": f"kcl_mcqa|{qid}|{model}|{structure}|{noise}|r{rep}"}
    r.update(kw)
    return r


def frame(records):
    return to_frame(records)


def s1_mask():
    return np.array([i % 2 == 0 for i in range(N)])          # S1: 50%


# ------------------------------------------------------------------ 통계
def test_bootstrap_ci_properties():
    assert bootstrap_mean_ci(np.full(50, 0.2)) == pytest.approx((0.2, 0.2))
    d = np.r_[np.ones(30), np.zeros(70)]
    lo, hi = bootstrap_mean_ci(d, n_boot=2000, seed=1)
    assert lo < 0.3 < hi and (lo, hi) == bootstrap_mean_ci(d, n_boot=2000, seed=1)
    assert (lo, hi) != bootstrap_mean_ci(d, n_boot=2000, seed=2)
    assert all(np.isnan(bootstrap_mean_ci(np.array([]))))


def test_mcnemar_exact():
    a = np.array([0] * 5 + [1] * 10)
    b = np.array([1] * 5 + [1] * 10)
    m = mcnemar_exact(a, b)
    assert m == {"a_only": 0, "b_only": 5, "p": pytest.approx(2 / 32)}
    assert mcnemar_exact(a, a)["p"] == 1.0
    assert mcnemar_exact(np.array([0.5]), np.array([1]))["p"] is None   # 반복 평균이면 검정 안 함


def test_sign_of():
    assert sign_of(0.1, 0.01, 0.2) == "+" and sign_of(-0.1, -0.2, -0.01) == "-"
    assert sign_of(0.1, -0.01, 0.2) == "0" and sign_of(0.0, float("nan"), float("nan")) == "?"


# ------------------------------------------------------------------ 채점
def test_to_frame_scores_and_unanswered():
    df = frame([rec("m", "S1", "N1", "q1", True), rec("m", "S1", "N1", "q2", False),
                rec("m", "S1", "N1", "q3", True, answered=False)])
    assert df["correct"].tolist() == [1, 0, 0]
    assert df["answer_unrecovered"].tolist() == [0, 0, 1]
    assert df["total_tokens"].tolist() == [1100] * 3


def test_load_results_keeps_last_duplicate(tmp_path):
    p = tmp_path / "results.jsonl"
    rows = [rec("m", "S1", "N1", "q1", False), rec("m", "S1", "N1", "q1", True)]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n{잘린 줄", encoding="utf-8")
    recs, manifest = load_results(tmp_path)
    assert len(recs) == 1 and recs[0]["correct"] is True and manifest == {}


def test_item_scores_average_reps():
    df = frame([rec("m", "S1", "N1", "q1", True, rep=1), rec("m", "S1", "N1", "q1", False, rep=2),
                rec("m", "S1", "N1", "q1", True, rep=3)])
    it = item_scores(df)
    assert len(it) == 1 and it["correct"].iloc[0] == pytest.approx(2 / 3) and it["n_reps"].iloc[0] == 3
    acc = accuracy_table(df)
    assert acc["acc"].iloc[0] == pytest.approx(2 / 3) and acc["reps"].iloc[0] == 3


# ------------------------------------------------------------------ lift
def build_records():
    """모델 m1: S1 50%, S3 = S1 + 20문항 더 맞힘 (lift +0.2), S0 30% (noise=none)."""
    recs = []
    s1 = s1_mask()
    for noise in ("N0", "N1", "N2"):
        extra = {"N0": 10, "N1": 20, "N2": 30}[noise]          # 잡음이 클수록 S3 lift 큼
        wrong = [i for i in range(N) if not s1[i]]
        s3 = s1.copy()
        s3[wrong[:extra]] = True
        for i, q in enumerate(QIDS):
            recs.append(rec("m1", "S1", noise, q, s1[i]))
            recs.append(rec("m1", "S3", noise, q, s3[i], pt=4000, ct=600, n_calls=6))
    for i, q in enumerate(QIDS):
        recs.append(rec("m1", "S0", "none", q, i % 10 < 3, pt=300))
        recs.append(rec("m1", "S1-B", "N1", q, s1[i], ct=1500))
    return recs


def test_lift_table_values():
    items = item_scores(frame(build_records()))
    lf = lift_table(items, n_boot=2000)
    row = lf[(lf.structure == "S3") & (lf.noise == "N1")].iloc[0]
    assert row["n_items"] == N and row["acc_s1"] == pytest.approx(0.5) and row["acc"] == pytest.approx(0.7)
    assert row["lift"] == pytest.approx(0.2) and row["ci_lo"] > 0 and row["sign"] == "+"
    assert row["only_structure_correct"] == 20 and row["only_s1_correct"] == 0 and row["mcnemar_p"] < 0.001
    # 토큰당 lift: 0.2 ÷ (4600 − 1100) × 1000
    assert row["lift_per_1k_tokens"] == pytest.approx(0.2 / 3500 * 1000)
    assert row["lift_per_1k_out_tokens"] == pytest.approx(0.2 / 500 * 1000)
    # S0 은 한 번만 돌려도 잡음 조건마다 같은 S0 와 비교
    s0 = lf[lf.structure == "S0"]
    assert sorted(s0["noise"]) == ["N0", "N1", "N2"] and s0["acc"].nunique() == 1
    assert s0["lift"].iloc[0] == pytest.approx(0.3 - 0.5)
    # 예산 변형: 같은 정답, 출력 토큰만 늘어남 → lift 0, 출력 토큰당 lift 0
    sb = lf[lf.structure == "S1-B"].iloc[0]
    assert sb["lift"] == 0 and sb["sign"] == "0" and sb["lift_per_1k_out_tokens"] == 0
    assert sb["lift_per_1k_tokens"] == 0
    assert "none" not in set(lf["noise"]) and "S1" not in set(lf["structure"])


def test_lift_uses_common_items_only():
    recs = [r for r in build_records() if not (r["structure"] == "S3" and r["noise"] == "N1" and r["qid"] in QIDS[:10])]
    lf = lift_table(item_scores(frame(recs)), n_boot=500)
    assert lf[(lf.structure == "S3") & (lf.noise == "N1")]["n_items"].iloc[0] == N - 10


def test_per_token_lift_undefined_when_no_extra_tokens():
    recs = [rec("m", "S1", "N1", q, i % 2 == 0) for i, q in enumerate(QIDS)]
    recs += [rec("m", "S2", "N1", q, i % 3 == 0) for i, q in enumerate(QIDS)]      # 토큰 같음
    lf = lift_table(item_scores(frame(recs)), n_boot=200)
    assert np.isnan(lf["lift_per_1k_tokens"].iloc[0])


def test_noise_trend_h4():
    nt = noise_trend(item_scores(frame(build_records())), n_boot=2000)
    s3 = nt[nt.structure == "S3"].set_index(["from", "to"])
    assert s3.loc[("N0", "N2"), "delta"] == pytest.approx(0.2)
    assert s3.loc[("N0", "N1"), "delta"] == pytest.approx(0.1)
    assert s3.loc[("N0", "N2"), "sign"] == "+"
    # S0 는 같은 S0 를 쓰므로 변화 = −(S1 변화) = 0
    assert nt[nt.structure == "S0"]["delta"].abs().max() == pytest.approx(0)


def test_budget_table_h5():
    bt = budget_table(item_scores(frame(build_records())), n_boot=2000)
    row = bt[(bt.a == "S3") & (bt.b == "S1-B")].iloc[0]
    assert row["noise"] == "N1" and row["diff"] == pytest.approx(0.2) and row["sign"] == "+"
    assert set(bt["noise"]) == {"N1"}                  # 예산 변형은 N1 에만 있음


def model_records():
    """같은 계열 두 모델(lift +0.2, +0.1)과 다른 계열 한 모델(lift −0.2)."""
    recs = []
    s1 = s1_mask()
    for model, change in (("qa", 20), ("qb", 10), ("ga", -20)):
        s3 = s1.copy()
        idx = [i for i in range(N) if (not s1[i] if change > 0 else s1[i])][:abs(change)]
        s3[idx] = change > 0
        for i, q in enumerate(QIDS):
            recs.append(rec(model, "S1", "N1", q, s1[i]))
            recs.append(rec(model, "S3", "N1", q, s3[i]))
    return recs


META = {"qa": {"family": "qwen3", "size_b": 14}, "qb": {"family": "qwen3", "size_b": 32},
        "ga": {"family": "gemma3", "size_b": 12}}


def test_model_contrast_h2():
    mc = model_contrast(item_scores(frame(model_records())), META, n_boot=2000)
    row = mc[(mc.model_a == "ga") & (mc.model_b == "qa")].iloc[0]
    assert row["diff"] == pytest.approx(-0.4) and row["sign"] == "-" and not row["same_family"]
    same = mc[(mc.model_a == "qa") & (mc.model_b == "qb")].iloc[0]
    assert same["same_family"] and same["diff"] == pytest.approx(0.1)


def test_sign_stability_h1():
    items = item_scores(frame(model_records()))
    lf = lift_table(items, n_boot=2000)
    ss = sign_stability(lf, META).set_index("family")
    assert ss.loc["qwen3", "stability"] == 1.0 and not ss.loc["qwen3", "significant_reversal"]
    assert ss.loc["qwen3", "ladder"].startswith("qa(14)")
    assert np.isnan(ss.loc["gemma3", "stability"])          # 모델 1개
    # 계열 표시를 바꿔 같은 계열 안에서 부호가 뒤집히게 하면 기각 조건이 잡힘
    meta2 = {**META, "ga": {"family": "qwen3", "size_b": 8}}
    ss2 = sign_stability(lf, meta2).set_index("family")
    assert ss2.loc["qwen3", "significant_reversal"] and ss2.loc["qwen3", "stability"] == pytest.approx(2 / 3)


def test_broadcast_s0_noop_without_none():
    df = item_scores(frame([rec("m", "S0", "N1", "q1", True), rec("m", "S1", "N1", "q1", True)]))
    assert len(broadcast_s0(df)) == 2


def test_analyze_frame_and_run_write_reports(tmp_path):
    tables = analyze_frame(frame(build_records() + model_records()), META, n_boot=300)
    assert set(tables) == {"accuracy", "lift", "noise_trend", "budget", "model_contrast", "sign_stability"}
    run = tmp_path / "run"
    run.mkdir()
    with open(run / "results.jsonl", "w", encoding="utf-8") as f:
        for r in build_records():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run / "manifest.json").write_text(json.dumps({"experiment": "t", "mode": "mock", "prompt_fingerprint": "x",
                                                   "config": {"model_meta": {"m1": {"family": "qwen3", "size_b": 14}}}}),
                                       encoding="utf-8")
    analyze_run(run, n_boot=300)
    out = run / "analysis"
    for name in ("accuracy", "lift", "noise_trend", "budget", "model_contrast", "sign_stability"):
        assert (out / f"{name}.csv").exists()
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "모의 모델 결과" in md and "## 2. lift" in md and "+0.200" in md
    assert pd.read_csv(out / "lift.csv")["lift"].notna().all()
