"""5단계: 실행기 (모의 백엔드 + 가짜 검색기, API 호출 없음)."""
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, parse_models_config, read_calls
from rag_lift.retrieval.index import Hit
from rag_lift.runner import (
    ERRORS, MANIFEST, RESULTS, ExperimentRunner, ItemSelection, ManifestMismatch, PromptAwareResponder, RunAborted,
    load_experiment_config, parse_experiment_config, read_jsonl, step_markers,
)
from rag_lift.structures import STRUCTURES, PromptSet

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = PromptSet.load("v1")


def make_items(n=3):
    out = []
    for i in range(1, n + 1):
        out.append({
            "dataset": "kcl_mcqa", "qid": f"kcl_mcqa_{i:04d}",
            "question": f"문제 {i}: 갑의 청구는 인용되는가?\n\nA. 가\nB. 나\nC. 다\nD. 라\nE. 마",
            "choices": {k: k for k in "ABCDE"}, "gold_answer": "ABCDE"[i % 5],
            "gold_evidence_ids": [f"prec_{i:04d}"],
            "meta": {"stem": f"문제 {i}", "gold_usable_ids": [f"prec_{i:04d}"], "excluded": False},
        })
    return out


class FakeBuilder:
    def __init__(self):
        self.calls = []

    def build(self, condition, query, gold_doc_ids=(), seed_key=""):
        self.calls.append((condition, query, seed_key))
        n = len(self.calls)
        return [Hit(idx=i, pid=f"p{n}_{i}", doc_id=f"prec_{n:04d}", text=f"판례 {n}-{i} 본문", dense_score=0.9,
                    role="retrieved") for i in range(3)]


MODELS = parse_models_config({
    "backends": {"openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "X"}},
    "defaults": {"concurrency": 4, "max_retries": 0, "retry_base_s": 0.0},
    "models": {
        "qwen-a": {"backend": "openrouter", "name": "qwen/qwen3-14b", "thinking_control": "openrouter_reasoning"},
        "qwen-b": {"backend": "openrouter", "name": "qwen/qwen3-32b", "thinking_control": "openrouter_reasoning"},
        "gemma": {"backend": "openrouter", "name": "google/gemma-3-12b-it", "thinking_control": "none"},
    },
})

CFG_RAW = {
    "name": "t", "models": ["qwen-a", "gemma"], "reps": 1,
    "conditions": {"S0": ["none"], "S1": ["N0", "N1", "N2"], "S2": ["N0", "N1", "N2"], "S3": ["N0", "N1", "N2"],
                   "S1-B": ["N1"], "S2-B": ["N1"]},
    "model_meta": {"qwen-a": {"family": "qwen3", "size_b": 14}, "gemma": {"family": "gemma3", "size_b": 12}},
    "max_inflight_runs": 4, "max_consecutive_errors": 5,
}


def make_runner(tmp_path, *, cfg=None, items=None, responder=None, mode="mock", models=MODELS, out="run"):
    cfg = cfg or parse_experiment_config(CFG_RAW)
    items = items or make_items()
    out_dir = tmp_path / out
    mock = MockAsyncOpenAI(responder or PromptAwareResponder(PROMPTS))
    factory = LLMFactory(models, CallLogger(out_dir / "calls.jsonl"), openai_client_factory=lambda b: mock)
    runner = ExperimentRunner(cfg, items, factory, FakeBuilder(), PROMPTS, out_dir, mode=mode)
    return runner, mock, out_dir


# ------------------------------------------------------------------ 설정 · 계획
def test_repo_experiment_configs_load():
    pilot = load_experiment_config(ROOT / "configs/experiments/pilot1_kcl.yaml")
    smoke = load_experiment_config(ROOT / "configs/experiments/smoke_kcl.yaml")
    assert pilot.conditions["S0"] == ["none"]
    assert all(pilot.conditions[s] == ["N0", "N1", "N2"] for s in ("S1", "S2", "S3", "S1-B", "S2-B"))
    assert pilot.noise.n2_cap_mode == "base_only" and pilot.reranker is False
    assert smoke.items.sample == 10 and set(smoke.conditions) == {"S0", "S1", "S2", "S3"}
    from rag_lift.llm import load_models_config
    known = load_models_config(ROOT / "configs/models.yaml").models
    assert set(pilot.models) <= set(known) and set(pilot.model_meta) <= set(known)


def test_plan_counts_and_skips_budget_for_gemma(tmp_path):
    runner, *_ = make_runner(tmp_path)
    plan = runner.plan()
    # 모델당 조건: S0 1 + (S1 · S2 · S3) × 3 + 예산 변형 2 = 12, gemma 는 예산 변형 없이 10
    assert len(plan.runs) == (12 + 10) * 3
    assert {(s["model"], s["structure"]) for s in plan.skipped} == {("gemma", "S1-B"), ("gemma", "S2-B")}
    assert {r.noise for r in plan.runs if r.structure == "S0"} == {"none"}
    assert len({r.run_key for r in plan.runs}) == len(plan.runs)
    # 순서: 모델 → 구조(STRUCTURES 순) → 잡음 → 반복 → 문항
    order = [r.structure for r in plan.runs if r.model == "qwen-a"]
    assert order == sorted(order, key=STRUCTURES.index)


@pytest.mark.parametrize("bad", [
    {"conditions": {"S0": ["N1"]}},
    {"conditions": {"S1": ["none"]}},
    {"conditions": {"S9": ["N1"]}},
    {"conditions": {"S1": []}},
    {"reps": 0},
    {"models": []},
])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        parse_experiment_config({**CFG_RAW, **bad})


def test_item_selection():
    items = make_items(20)
    sel = ItemSelection(sample=5, seed=7).apply(items)
    assert len(sel) == 5 and sel == ItemSelection(sample=5, seed=7).apply(items)
    assert [it["qid"] for it in sel] == sorted(it["qid"] for it in sel)        # 원래 순서 유지
    assert sel != ItemSelection(sample=5, seed=8).apply(items)
    assert [it["qid"] for it in ItemSelection(limit=2).apply(items)] == ["kcl_mcqa_0001", "kcl_mcqa_0002"]
    with pytest.raises(ValueError):
        ItemSelection(qids=["nope"]).apply(items)


def test_fingerprint_ignores_speed_and_model_list():
    a = parse_experiment_config(CFG_RAW)
    b = parse_experiment_config({**CFG_RAW, "max_inflight_runs": 99, "models": ["qwen-a"]})
    c = parse_experiment_config({**CFG_RAW, "noise": {"k_final": 5}})
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()


# ------------------------------------------------------------------ 모의 응답기
def test_step_markers_cover_every_step():
    markers = step_markers(PROMPTS)
    responder = PromptAwareResponder(PROMPTS)
    for name, marker in markers.items():
        assert responder.step_of(PROMPTS.texts[name]) == name
        assert sum(marker in PROMPTS.texts[o] for o in markers) == 1


def test_mock_accuracy_mode_answers_gold():
    items = make_items(5)
    gold = {it["question"]: it["gold_answer"] for it in items}
    always = PromptAwareResponder(PROMPTS, gold_by_question=gold, accuracy=1.0)
    never = PromptAwareResponder(PROMPTS, gold_by_question=gold, accuracy=0.0)
    for it in items:
        req = {"model": "m", "messages": [{"role": "system", "content": "s"},
                                          {"role": "user", "content": PROMPTS.render("s0_answer", question=it["question"])}]}
        assert always(req).endswith(f"정답: {it['gold_answer']}")
        assert not never(req).endswith(f"정답: {it['gold_answer']}")


# ------------------------------------------------------------------ 실행
def test_mock_run_end_to_end(tmp_path):
    runner, mock, out = make_runner(tmp_path)
    res = asyncio.run(runner.run())
    plan = runner.plan()
    assert res.ok == len(plan.runs) == 66 and res.errors == 0 and res.already_done == 0
    recs = read_jsonl(out / RESULTS)
    assert {r["run_key"] for r in recs} == {r.run_key for r in plan.runs}
    assert all(r["answer"] in tuple("ABCDE") for r in recs)
    assert all(r["prompt_version"] == "v1" for r in recs)
    # 구조별 호출 수가 설계 범위 안
    calls = {r["structure"]: set() for r in recs}
    for r in recs:
        calls[r["structure"]].add(r["n_calls"])
    assert calls["S0"] == {1} and calls["S1"] == {1} and calls["S1-B"] == {1}
    assert calls["S2"] <= {2, 3, 4} and calls["S3"] <= {5, 6, 7}
    # S0 는 검색 없음, 예산 구조는 thinking 켬
    assert all(r["searches"] == [] for r in recs if r["structure"] == "S0")
    assert all(r["budget"]["used"] <= 2000 for r in recs if r["structure"] in ("S1-B", "S2-B"))
    # 호출 로그의 run_key 가 결과와 같음
    call_keys = {c["run_key"] for c in read_calls(out / "calls.jsonl")}
    assert call_keys == {r["run_key"] for r in recs}
    man = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    assert man["mode"] == "mock" and man["prompt_fingerprint"] == PROMPTS.fingerprint()
    assert set(man["models"]) == {"qwen-a", "gemma"}


def test_resume_skips_done_and_reruns_missing(tmp_path):
    runner, mock, out = make_runner(tmp_path)
    asyncio.run(runner.run())
    n_req = len(mock.requests)
    again = asyncio.run(runner.run())
    assert again.attempted == 0 and len(mock.requests) == n_req
    # 마지막 5줄을 지우고, 강제 종료로 잘린 줄을 하나 남김
    lines = (out / RESULTS).read_text(encoding="utf-8").splitlines()
    (out / RESULTS).write_text("\n".join(lines[:-5]) + "\n" + lines[-5][:40], encoding="utf-8")
    third = asyncio.run(runner.run())
    assert third.attempted == 5 and third.ok == 5
    assert len({r["run_key"] for r in read_jsonl(out / RESULTS)}) == 66


def test_max_runs_limits_one_invocation(tmp_path):
    runner, *_ = make_runner(tmp_path)
    r1 = asyncio.run(runner.run(max_runs=10))
    assert r1.attempted == 10
    r2 = asyncio.run(runner.run())
    assert r2.already_done == 10 and r2.ok == 56


def test_manifest_mismatch_blocks_mixing(tmp_path):
    runner, *_ = make_runner(tmp_path)
    asyncio.run(runner.run(max_runs=3))
    # 같은 폴더에 live 결과를 섞지 않음
    live, *_ = make_runner(tmp_path, mode="live")
    with pytest.raises(ManifestMismatch):
        asyncio.run(live.run())
    # 결과에 영향을 주는 설정이 바뀜
    other, *_ = make_runner(tmp_path, cfg=parse_experiment_config({**CFG_RAW, "noise": {"k_final": 5}}))
    with pytest.raises(ManifestMismatch):
        asyncio.run(other.run())
    # 같은 별칭이 다른 실제 모델을 가리킴
    swapped = parse_models_config({
        "backends": {"openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "X"}},
        "models": {"qwen-a": {"backend": "openrouter", "name": "qwen/qwen3-8b", "thinking_control": "openrouter_reasoning"},
                   "gemma": {"backend": "openrouter", "name": "google/gemma-3-12b-it", "thinking_control": "none"}},
    })
    s, *_ = make_runner(tmp_path, models=swapped)
    with pytest.raises(ManifestMismatch, match="models.qwen-a"):
        asyncio.run(s.run())


def test_models_can_be_added_to_existing_run(tmp_path):
    cfg = parse_experiment_config({**CFG_RAW, "models": ["qwen-a"]})
    first, *_ = make_runner(tmp_path, cfg=cfg)
    asyncio.run(first.run())
    cfg2 = parse_experiment_config({**CFG_RAW, "models": ["qwen-a", "qwen-b"]})
    second, *_ = make_runner(tmp_path, cfg=cfg2)
    res = asyncio.run(second.run())
    assert res.already_done == 36 and res.ok == 36
    man = json.loads((tmp_path / "run" / MANIFEST).read_text(encoding="utf-8"))
    assert set(man["models"]) == {"qwen-a", "qwen-b"} and man["resumed_at"]


def test_prompt_check_runs_before_anything(tmp_path):
    runner, mock, out = make_runner(tmp_path)
    runner.prompts = replace(PROMPTS, texts={**PROMPTS.texts, "system": "바뀐 지시문"},
                             file_hashes={**PROMPTS.file_hashes, "system": "0" * 64})
    with pytest.raises(RuntimeError, match="고정본과 다름"):
        asyncio.run(runner.run())
    assert mock.requests == [] and not (out / RESULTS).exists()


def test_errors_are_logged_and_rerun(tmp_path):
    base = PromptAwareResponder(PROMPTS)
    state = {"fail": True}

    def flaky(request):
        if state["fail"] and request["model"] == "google/gemma-3-12b-it":
            raise ValueError("모의 오류 (재시도 대상 아님)")
        return base(request)

    cfg = parse_experiment_config({**CFG_RAW, "max_consecutive_errors": 1000, "max_inflight_runs": 1})
    runner, mock, out = make_runner(tmp_path, cfg=cfg, responder=flaky)
    res = asyncio.run(runner.run())
    n_gemma = sum(1 for r in runner.plan().runs if r.model == "gemma")
    assert res.errors == n_gemma and res.ok == 66 - n_gemma
    errs = read_jsonl(out / ERRORS)
    assert len(errs) == n_gemma and errs[0]["error_type"] == "ValueError"
    state["fail"] = False
    res2 = asyncio.run(runner.run())
    assert res2.attempted == n_gemma and res2.ok == n_gemma


def test_consecutive_errors_abort(tmp_path):
    def broken(request):
        raise ValueError("키 오류 흉내")

    cfg = parse_experiment_config({**CFG_RAW, "max_consecutive_errors": 3, "max_inflight_runs": 1})
    runner, mock, out = make_runner(tmp_path, cfg=cfg, responder=broken)
    with pytest.raises(RunAborted, match="연속 오류 3건"):
        asyncio.run(runner.run())
    assert len(read_jsonl(out / ERRORS)) == 3 and len(mock.requests) == 3


def test_mock_run_feeds_scoring(tmp_path):
    from rag_lift.analysis import analyze_run

    items = make_items(6)
    gold = {it["question"]: it["gold_answer"] for it in items}
    responder = PromptAwareResponder(PROMPTS, gold_by_question=gold, accuracy={"qwen/qwen3-14b": 1.0})
    runner, mock, out = make_runner(tmp_path, items=items, responder=responder)
    asyncio.run(runner.run())
    tables = analyze_run(out, n_boot=200)
    acc = tables["accuracy"].set_index(["model", "structure", "noise"])["acc"]
    assert (acc.loc["qwen-a"] == 1.0).all()                # 정답 비율 1.0 → 모든 구조 정답
    lf = tables["lift"]
    assert set(lf["structure"]) == {"S0", "S2", "S3", "S1-B", "S2-B"}
    assert set(lf[lf.model == "gemma"]["structure"]) == {"S0", "S2", "S3"}
    assert (out / "analysis" / "report.md").exists()


# ------------------------------------------------------------------ 제공자 고정 (결정 006)
PIN = {"order": ["deepinfra"], "quantizations": ["fp8"], "allow_fallbacks": False}


def _models_with_pin(pin):
    qwen = {"backend": "openrouter", "name": "qwen/qwen3-14b", "thinking_control": "openrouter_reasoning"}
    if pin is not None:
        qwen["provider"] = pin
    return parse_models_config({
        "backends": {"openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "X"}},
        "defaults": {"concurrency": 4, "max_retries": 0, "retry_base_s": 0.0},
        "models": {"qwen-a": qwen,
                   "gemma": {"backend": "openrouter", "name": "google/gemma-3-12b-it", "thinking_control": "none"}},
    })


def test_served_provider_recorded_per_run(tmp_path):
    base = PromptAwareResponder(PROMPTS)

    def responder(req):
        out = base(req)
        out = {"content": out} if isinstance(out, str) else dict(out)
        out["provider"] = "DeepInfra" if req["model"].startswith("qwen/") else "Google"
        return out

    runner, mock, out = make_runner(tmp_path, responder=responder, models=_models_with_pin(PIN))
    asyncio.run(runner.run())
    recs = read_jsonl(out / RESULTS)
    assert all(r["served_providers"] == (["DeepInfra"] if r["model"] == "qwen-a" else ["Google"]) for r in recs)
    qwen_reqs = [r for r in mock.requests if r["model"] == "qwen/qwen3-14b"]
    assert qwen_reqs and all(r["extra_body"]["provider"] == PIN for r in qwen_reqs)
    assert all("provider" not in r.get("extra_body", {}) for r in mock.requests if r["model"].startswith("google/"))
    man = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    assert man["models"]["qwen-a"]["provider"] == PIN and man["models"]["gemma"]["provider"] is None


def test_provider_change_blocks_mixing(tmp_path):
    first, *_ = make_runner(tmp_path, models=_models_with_pin(None))
    asyncio.run(first.run(max_runs=3))
    pinned, *_ = make_runner(tmp_path, models=_models_with_pin(PIN))
    with pytest.raises(ManifestMismatch, match="models.qwen-a"):
        asyncio.run(pinned.run())

# ------------------------------------------------------------------ 모델별 예산 (결정 007)
def test_budget_output_per_model(tmp_path):
    cfg = parse_experiment_config({**CFG_RAW, "budget_output": {"qwen-a": 1200}})
    runner, _, out = make_runner(tmp_path, cfg=cfg)
    assert runner.budget_for("qwen-a").total_output == 1200
    assert runner.budget_for("gemma").total_output == 2000
    asyncio.run(runner.run())
    budgeted = [r for r in read_jsonl(out / RESULTS) if r["structure"] in ("S1-B", "S2-B")]
    assert budgeted and all(r["budget"]["total"] == 1200 and r["budget"]["used"] <= 1200 for r in budgeted)


@pytest.mark.parametrize("bad", [0, -5, 1.5, "1200", True])
def test_budget_output_must_be_positive_int(bad):
    with pytest.raises(ValueError):
        parse_experiment_config({**CFG_RAW, "budget_output": {"qwen-a": bad}})


def test_budget_output_change_blocks_mixing(tmp_path):
    first, *_ = make_runner(tmp_path)
    asyncio.run(first.run(max_runs=3))
    other, *_ = make_runner(tmp_path, cfg=parse_experiment_config({**CFG_RAW, "budget_output": {"qwen-a": 1200}}))
    with pytest.raises(ManifestMismatch):
        asyncio.run(other.run())


def test_s3_mean_output_and_budget_values():
    from rag_lift.analysis.budget import budget_output_from_s3, s3_mean_output
    recs = [
        {"model": "a", "structure": "S3", "noise": "N1", "completion_tokens": 1000},
        {"model": "a", "structure": "S3", "noise": "N1", "completion_tokens": 1203},
        {"model": "a", "structure": "S3", "noise": "N2", "completion_tokens": 3000},
        {"model": "a", "structure": "S1", "noise": "N1", "completion_tokens": 50},
        {"model": "g", "structure": "S3", "noise": "N1", "completion_tokens": 800},
    ]
    st = s3_mean_output(recs, noise="N1")
    assert st == {"a": {"mean": 1101.5, "n": 2}, "g": {"mean": 800.0, "n": 1}}
    assert budget_output_from_s3(st, ["a"]) == {"a": 1110}
    assert s3_mean_output(recs)["a"]["n"] == 3
