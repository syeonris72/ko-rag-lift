"""T1 준비 (결정 010): S3-R 이 같은 실행의 S3 앞단계를 재사용. 모의 모델, API 호출 없음."""
import asyncio
import json
from dataclasses import replace

import pytest

from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, load_models_config, read_calls
from rag_lift.llm.serving import load_serving, serve_args
from rag_lift.runner import (
    ManifestMismatch,
    ExperimentRunner, PromptAwareResponder, load_experiment_config, parse_experiment_config, read_jsonl,
)

from test_pilot2 import QueryBuilder
from test_runner import CFG_RAW, MODELS, PROMPTS, ROOT, make_items

COND = {"S1": ["N1"], "S3": ["N1"], "S3-R": ["N1"]}
SEPARATE = parse_experiment_config({**CFG_RAW, "conditions": COND})
REUSE = replace(SEPARATE, s3r_reuse=True)
TEXTS = {f"p{i}": f"p{i} " * 200 for i in range(60)}
FRONT = ("s3_plan", "s3_draft", "s3_select")


def make(tmp_path, out, cfg, responder=None):
    mock = MockAsyncOpenAI(responder or PromptAwareResponder(PROMPTS, n_subs=3))
    d = tmp_path / out
    factory = LLMFactory(MODELS, CallLogger(d / "calls.jsonl"), openai_client_factory=lambda b: mock)
    return ExperimentRunner(cfg, make_items(), factory, QueryBuilder(), PROMPTS, d, texts=TEXTS), d


def s3r(d):
    return {(r["model"], r["qid"]): r for r in read_jsonl(d / "results.jsonl") if r["structure"] == "S3-R"}


def test_reuse_equals_separate_run_but_calls_only_synth(tmp_path):
    for out, cfg in (("sep", SEPARATE), ("reuse", REUSE)):
        runner, _ = make(tmp_path, out, cfg)
        res = asyncio.run(runner.run())
        assert res.errors == 0 and res.waiting == 0
    a, b = s3r(tmp_path / "sep"), s3r(tmp_path / "reuse")
    assert len(a) == 6 and a.keys() == b.keys()

    def synth(out):
        return {(c["qid"], c["model"]): c["request"] for c in read_calls(tmp_path / out / "calls.jsonl")
                if c["structure"] == "S3-R" and c["step"] == "s3_synth"}
    assert synth("sep") == synth("reuse")          # 모의 모델은 같은 요청에 같은 답 → 종합 요청이 글자까지 같아야 함
    assert {c["step"] for c in read_calls(tmp_path / "reuse" / "calls.jsonl") if c["structure"] == "S3-R"} == {"s3_synth"}
    for k in a:                                    # 합계 · 검색 · 답의 뜻이 따로 실행한 것과 같음
        for col in ("n_calls", "prompt_tokens", "completion_tokens", "searches", "answer", "evidence_dropped",
                    "fallbacks", "format_failures"):
            assert a[k][col] == b[k][col], col
        assert a[k]["steps"][-1] == b[k]["steps"][-1]
        assert a[k]["reused"] is None and b[k]["reused"]["n_calls"] == b[k]["n_calls"] - 1
        assert b[k]["reused"]["source"] == b[k]["run_key"].replace("|S3-R|", "|S3|")


def test_front_format_failures_carry_over_but_not_verify(tmp_path):
    base = PromptAwareResponder(PROMPTS, n_subs=3)

    def responder(kw, *a):
        text = kw["messages"][1]["content"]
        broken = [PROMPTS.texts[s].split("{")[0][:40] for s in ("s3_select", "s3_verify")]
        return "형식 틀림" if any(text.startswith(b) for b in broken) else base(kw, *a)
    runner, d = make(tmp_path, "run", REUSE, responder)
    asyncio.run(runner.run())
    s3 = [r for r in read_jsonl(d / "results.jsonl") if r["structure"] == "S3"]
    assert all({"s3_select", "s3_verify"} <= set(r["format_failures"]) for r in s3)
    for r in s3r(d).values():
        assert r["format_failures"] == ["s3_select"] and r["format_unrecovered"] == ["s3_select"]
        assert all(f.startswith(FRONT) for f in r["fallbacks"])


def test_failed_s3_makes_s3r_wait_then_resumes(tmp_path):
    base = PromptAwareResponder(PROMPTS, n_subs=3)
    bad = {"on": True}

    def responder(kw, *a):
        if bad["on"] and "문제 2:" in kw["messages"][1]["content"]:
            raise RuntimeError("서버 오류")
        return base(kw, *a)
    runner, d = make(tmp_path, "run", REUSE, responder)
    res = asyncio.run(runner.run())
    assert res.waiting == 2 and len(s3r(d)) == 4                          # 모델 2개의 2번 문항
    bad["on"] = False
    runner, d = make(tmp_path, "run", REUSE, responder)
    res = asyncio.run(runner.run())
    assert res.waiting == 0 and res.errors == 0 and len(s3r(d)) == 6
    assert asyncio.run(make(tmp_path, "run", REUSE)[0].run()).attempted == 0


def test_config_guards(tmp_path):
    assert REUSE.fingerprint() != SEPARATE.fingerprint()                  # 두 방식이 한 폴더에 섞이지 않음
    with pytest.raises(ValueError, match="s3r_reuse"):
        parse_experiment_config({**CFG_RAW, "conditions": {"S3": ["N0"], "S3-R": ["N1"]}, "s3r_reuse": True})
    with pytest.raises(ValueError, match="texts"):
        ExperimentRunner(REUSE, make_items(), None, None, PROMPTS, tmp_path / "x")


def test_t1_config_and_serving():
    cfg = load_experiment_config(ROOT / "configs/experiments/t1_kcl.yaml")
    t0 = load_experiment_config(ROOT / "configs/experiments/pilot_t0.yaml")
    models = load_models_config(ROOT / "configs/models.yaml")
    serving = load_serving(ROOT / "configs/vllm_serving.yaml")
    assert len(cfg.models) == 8 and set(cfg.models) == set(cfg.model_meta) == set(serving["models"])
    assert cfg.s3r_reuse and cfg.items.sample is None and cfg.reps == 1
    assert cfg.conditions == t0.conditions and cfg.noise == t0.noise and cfg.prompt_version == t0.prompt_version
    for m in cfg.models:
        spec, args = models.model(m), serve_args(serving, m, models.model(m).name)
        assert spec.backend == "vllm" and len(serving["models"][m]["revision"]) == 40
        assert spec.thinking_control == ("none" if "gemma" in m else "chat_template")
        assert args.endswith("--language-model-only") == (m in ("gemma3-4b-vllm", "gemma3-12b-vllm", "gemma3-27b-vllm"))


def test_parser_version_blocks_mixed_results(tmp_path):
    """결정 011: 답 해석 규칙이 다른 결과가 있는 폴더에는 이어서 실행하지 않음."""
    runner, d = make(tmp_path, "run", REUSE)
    runner.prepare()
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert m["parser_version"] == 2
    del m["parser_version"]                        # 버전을 남기기 전의 실행 (버전 1)
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ManifestMismatch, match="parser_version"):
        make(tmp_path, "run", REUSE)[0].prepare()
