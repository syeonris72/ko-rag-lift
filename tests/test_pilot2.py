"""T0 · 2차 파일럿 준비 (결정 009): S3-R, 서술형, N0 인접 쪽, Allganize 변환, 채점, vLLM 확인 · 처리량. 모두 로컬."""
import asyncio
import json
from dataclasses import replace

import numpy as np
import openai
import pytest

from rag_lift.analysis import analyze_run
from rag_lift.data.allganize import SourceDoc, convert, load_sources, page_check
from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, load_models_config, read_calls
from rag_lift.llm.fake_vllm import FakeVLLM
from rag_lift.llm.serving import ServerCheckError, check_server, load_serving, serve_args
from rag_lift.llm.throughput import Sample, make_request, measure, summarize
from rag_lift.retrieval.chunking import chunk_passages
from rag_lift.retrieval.index import DenseIndex, Hit, Retriever
from rag_lift.retrieval.noise import ContextBuilder, NoiseConfig
from rag_lift.runner import (
    ExperimentRunner, PromptAwareResponder, load_experiment_config, parse_experiment_config, read_jsonl,
)
from rag_lift.runner.replay import ReplayRunner
from rag_lift.scoring import judge as J
from rag_lift.scoring import load_results, to_frame
from rag_lift.structures import PromptSet
from rag_lift.structures.parsing import parse_free_answer, parse_free_s2_decision, parse_free_verdict

from test_retrieval import FakeEncoder
from test_runner import CFG_RAW, MODELS, PROMPTS, ROOT, make_items

EXP = ROOT / "configs" / "experiments"
FREE = PromptSet.load("free_v2")


class QueryBuilder:
    """질문이 같으면 같은 조각을 주는 가짜 검색기 (조각 본문 = pid 반복)."""

    def build(self, condition, query, gold_doc_ids=(), seed_key=""):
        h = sum(map(ord, query)) % 50
        return [Hit(idx=i, pid=f"p{h + i}", doc_id=f"d{h + i}", text=f"p{h + i} " * 200, dense_score=0.9,
                    role="retrieved") for i in range(8)]


def run_mock(tmp_path, out, cfg, items, prompts=PROMPTS, answer_type="mcqa", accuracy=None):
    gold = {it["question"]: it["gold_answer"] for it in items}
    mock = MockAsyncOpenAI(PromptAwareResponder(prompts, gold_by_question=gold, accuracy=accuracy,
                                                answer_type=answer_type, n_subs=3))
    d = tmp_path / out
    factory = LLMFactory(MODELS, CallLogger(d / "calls.jsonl"), openai_client_factory=lambda b: mock)
    res = asyncio.run(ExperimentRunner(cfg, items, factory, QueryBuilder(), prompts, d).run())
    assert res.errors == 0
    return d


# ------------------------------------------------------------------ 설정
def test_old_run_folders_keep_their_fingerprint():
    """새 설정 항목이 1차 파일럿 · S3 확인 실험 폴더의 해시를 바꾸지 않음 (이어서 실행 가능)."""
    assert load_experiment_config(EXP / "pilot1_kcl.yaml").fingerprint() == "92ff4e70185c8d1b"
    cfg = load_experiment_config(EXP / "pilot1_kcl.yaml")
    assert replace(cfg, concurrency=32).fingerprint() == cfg.fingerprint()
    assert replace(cfg, step_limits={"verify": 512}).fingerprint() != cfg.fingerprint()
    assert replace(cfg, noise=replace(cfg.noise, n0_fill="adjacent")).fingerprint() != cfg.fingerprint()


def test_new_configs_are_consistent():
    models = load_models_config(ROOT / "configs/models.yaml")
    serving = load_serving(ROOT / "configs/vllm_serving.yaml")
    t0, d = load_experiment_config(EXP / "pilot_t0.yaml"), load_experiment_config(EXP / "pilot2_allganize.yaml")
    smoke = load_experiment_config(EXP / "smoke_allganize.yaml")
    assert {models.model(m).backend for m in t0.models} == {"vllm"} and set(t0.models) == set(serving["models"])
    assert t0.items.sample == 30 and d.noise.n0_fill == "adjacent" and d.prompt_version == "free_v2"
    assert replace(smoke, name=d.name, items=d.items).fingerprint() == d.fingerprint()   # 스모크 = 본 실행 설정
    args = serve_args(serving, "gemma3-12b-vllm", models.model("gemma3-12b-vllm").name)
    assert args.startswith("google/gemma-3-12b-it --revision ") and "--max-model-len 16384" in args
    assert "--generation-config vllm" in args and args.endswith("--language-model-only") and "api-key" not in args


# ------------------------------------------------------------------ S3-R
def test_s3r_sends_the_same_synthesis_request_as_replay_variant_c(tmp_path):
    items = make_items()
    src_cfg = parse_experiment_config({**CFG_RAW, "conditions": {"S3": ["N1"], "S3-R": ["N1"]}})
    src = run_mock(tmp_path, "src", src_cfg, items)
    texts = {f"p{i}": f"p{i} " * 200 for i in range(60)}
    mock = MockAsyncOpenAI(PromptAwareResponder(PROMPTS))
    factory = LLMFactory(MODELS, CallLogger(tmp_path / "rep" / "calls.jsonl"), openai_client_factory=lambda b: mock)
    rep_cfg = replace(src_cfg, name="rep", conditions={"S3": ["N1"]})
    asyncio.run(ReplayRunner(rep_cfg, items, factory, PROMPTS, tmp_path / "rep", source_dir=src, texts=texts,
                             mode="mock").run())

    def synth(path, structure):
        return {(c["qid"], c["model"]): c["request"]["messages"] for c in read_calls(path)
                if c["step"] == "s3_synth" and c["structure"] == structure}
    a, b = synth(src / "calls.jsonl", "S3-R"), synth(tmp_path / "rep" / "calls.jsonl", "S3-KEEP")
    assert len(a) == 6 and a == b
    assert a != synth(src / "calls.jsonl", "S3")                       # 원래 S3 보다 근거가 많음
    steps = {c["step"] for c in read_calls(src / "calls.jsonl") if c["structure"] == "S3-R"}
    assert "s3_verify" not in steps and "s3_select" in steps


# ------------------------------------------------------------------ 서술형 해석
@pytest.mark.parametrize("text,expected", [
    ("풀이\n답변: 3.27%입니다.", "3.27%입니다."),
    ("**답변:** 첫 줄\n둘째 줄", "첫 줄\n둘째 줄"),
    ("답변: 초안\n다시 보면\n답변: 최종", "최종"),
    ("풀이\n최종 답변: 값", "값"), ("풀이\n\n(최종 답변) 값", "값"), ("답변: (최종 답변) 값", "값"), ("답변: (최종 답변)", None),
    ("이 답변: 은 줄 처음이 아님", None), ("답변:  ", None), ("", None),
])
def test_parse_free_answer(text, expected):
    assert parse_free_answer(text) == expected


def test_parse_free_decision_and_verdict():
    assert parse_free_s2_decision("답변: 가") == ("answer", "가")
    assert parse_free_s2_decision("검색어: 나") == ("search", "나")
    assert parse_free_s2_decision("모르겠음") is None
    assert parse_free_verdict('{"verdict": "유지", "answer": "", "reason": ""}')["answer"] == ""
    assert parse_free_verdict('{"verdict": "수정", "answer": ""}') is None


# ------------------------------------------------------------------ N0 인접 쪽
def test_n0_adjacent_fills_nearest_pages_of_same_document():
    ps = [{"doc_id": f"{d}_p{n}", "pid": f"{d}_p{n}", "text": "가나다"[n % 3] * 60, "usable": True, "parent": d, "page": n}
          for d in ("x", "y") for n in range(1, 12)]
    chunks = chunk_passages(ps)
    enc = FakeEncoder()
    r = Retriever(DenseIndex(chunks, enc.encode([c["text"] for c in chunks])), enc)
    hits = ContextBuilder(r, NoiseConfig(n0_fill="adjacent")).build("N0", "가", gold_doc_ids=["x_p6"], seed_key="q")
    assert hits[0].doc_id == "x_p6" and hits[0].role == "gold" and len(hits) == 8
    assert {h.doc_id for h in hits[1:7]} == {f"x_p{n}" for n in (3, 4, 5, 7, 8, 9)}
    assert {h.role for h in hits[1:]} == {"adjacent"}
    only = ContextBuilder(r, NoiseConfig()).build("N0", "가", gold_doc_ids=["x_p6"], seed_key="q")
    assert [h.doc_id for h in only] == ["x_p6"]                        # KCL 기본 동작은 그대로


# ------------------------------------------------------------------ Allganize 변환
def test_allganize_convert_marks_exclusions():
    src = [SourceDoc("pub01", "가.pdf", 3, ""), SourceDoc("pub02", "나.pdf", 1, ""),
           SourceDoc("pub09", "다.pdf", 2, "", page_offset=-1)]
    pages = {"pub01": ["예산은 1,200억 원이다. " * 5, "", "다른 내용입니다. " * 10], "pub09": ["수도는 루안다이다. " * 9, "x"]}

    def row(f, p, kind="paragraph", ans="1,200억 원"):
        return {"question": f" {f}{p}{kind}? ", "target_answer": ans, "target_file_name": f, "target_page_no": str(p),
                "context_type": kind}
    items, passages = convert([row("가.pdf", 1), row("가.pdf", 2), row("나.pdf", 1), row("가.pdf", 1, "image"),
                               row("다.pdf", 2, ans="루안다"), row("가.pdf", 3)], src, pages)
    assert [i["meta"].get("exclude_reason") for i in items] == [
        None, "gold_page_without_text", "source_missing", "image_evidence", None, None]
    assert items[4]["gold_evidence_ids"] == ["pub09_p001"]              # 쪽 번호 보정
    assert [p["usable"] for p in passages] == [True, False, True, True, False]
    assert [x["qid"][-4:] for x in page_check(items, passages)] == ["0006"]
    cfg = load_sources(ROOT / "configs/allganize_public.yaml")
    assert len({d.id for d in cfg.documents}) == len(cfg.documents) and all(d.sha256 for d in cfg.documents if d.url)


# ------------------------------------------------------------------ 채점
JP = PromptSet.load("judge_v2")


def free_items(n=4):
    return [{"dataset": "a", "qid": f"q{i}", "question": f"질문 {i}번은?", "answer_type": "free",
             "gold_answer": f"정답 문장 {i}", "gold_evidence_ids": [f"d{i}"], "meta": {}} for i in range(n)]


def test_free_run_judge_and_report(tmp_path):
    items = free_items()
    cfg = parse_experiment_config({**CFG_RAW, "conditions": {"S0": ["none"], "S1": ["N0", "N1"], "S2": ["N1"],
                                                             "S3": ["N1"], "S3-R": ["N1"]}})
    d = run_mock(tmp_path, "free", cfg, items, FREE, "free", accuracy=0.5)
    recs, _ = load_results(d)
    assert len(recs) == 48 and all(r["answer"] and r["correct"] is None for r in recs)
    with pytest.raises(ValueError, match="채점 점수 없음"):
        to_frame(recs)
    checklist = {f"q{i}": [f"사실 {i}", "둘째", "셋째"] for i in range(4)}
    by_q = {it["qid"]: it for it in items}
    reqs = [J.build_request(r, by_q[r["qid"]], checklist[r["qid"]], JP, "judge") for r in J.to_judge(recs, {})]
    raw = json.dumps(reqs, ensure_ascii=False)
    assert len({q["custom_id"] for q in reqs}) == 48
    assert not any(w in raw for w in ("S3-R", "qwen", "gemma", "kcl"))   # 모델 · 구조를 알려 주지 않음
    rows, failed = J.scores_from_batch([J.mock_response(q) for q in reqs], recs, checklist)
    assert failed == [] and all(r["score"] == J.score_items(r["verdicts"].count("맞음"), 3) for r in rows)
    J.append_scores(d, rows)
    scores = J.load_scores(d)
    assert len(scores) == 48 and J.to_judge(recs, scores) == []
    tables = analyze_run(d, n_boot=50)
    assert set(tables["accuracy"]["structure"]) == {"S0", "S1", "S2", "S3", "S3-R"}
    assert "S3-R" in set(tables["lift"]["structure"])
    sample = J.review_sample(recs, scores, 20, seed=1)
    assert len({r["run_key"] for r in sample}) == 20 and {r["structure"] for r in sample} == {
        "S0", "S1", "S2", "S3", "S3-R"}
    # 답이 바뀌면 이전 점수는 쓰지 않음
    changed = {**recs[0], "answer": "바뀐 답"}
    with open(d / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(changed, ensure_ascii=False) + "\n")
    assert recs[0]["run_key"] not in J.load_scores(d)


def test_judge_score_values_and_bad_output():
    rec = {"run_key": "a|q|m|S1|N1|r1", "answer_type": "free", "answer": "x", "gold_answer": "y", "qid": "q", "model": "m",
           "structure": "S1", "noise": "N1"}
    none = {**rec, "run_key": "k2", "answer": None}
    assert list(to_frame([rec, none], {rec["run_key"]: 1})["correct"]) == [0.5, 0.0]
    assert J.to_judge([rec, none], {}) == [rec]                       # 답 없음은 보내지 않음

    def line(content, status=200):
        return {"custom_id": J.custom_id(rec["run_key"]), "response": {"status_code": status, "body": {
            "choices": [{"message": {"content": content}}]}}}
    def items(*vs, start=1):
        return json.dumps({"items": [{"no": i, "found": "", "verdict": v} for i, v in enumerate(vs, start)]})
    cl = {"q": ["a", "b"]}
    assert J.scores_from_batch([line(items("맞음", "없음"))], [rec], cl)[0][0]["score"] == 1
    for bad in (line(items("맞음")), line(items("맞음", "맞음", start=2)), line(items("맞음", "애매함")), line("형식 아님"),
                line(items("맞음", "맞음"), 500)):
        assert J.scores_from_batch([bad], [rec], cl) == ([], [rec["run_key"]])


def test_score_rule_and_checklist_covers_every_item():
    assert [J.score_items(c, 1) for c in (0, 1)] == [0, 2]
    assert [J.score_items(c, 3) for c in range(4)] == [0, 0, 1, 2]
    assert [J.score_items(c, 4) for c in range(5)] == [0, 0, 1, 1, 2]
    cl = J.load_checklist(ROOT / "configs/allganize_checklist.yaml", "allganize_public")
    assert len(cl) == 47 and all(1 <= len(v) <= 7 and all(x.strip() and x != "None" for x in v) for v in cl.values())


def test_judge_split_and_agreement():
    reqs = [{"custom_id": str(i), "body": {"messages": [{"content": "x" * 40}]}} for i in range(5)]
    assert [len(p) for p in J.split_requests(reqs, 100)] == [2, 2, 1]
    same = J.agreement([(0, 0), (1, 1), (2, 2)])
    assert same["exact"] == 1 and same["weighted_kappa"] == 1
    a = J.agreement([(0, 1), (1, 1), (2, 2), (2, 2)])
    assert a["mean_diff"] == 0.25 and 0 < a["weighted_kappa"] < 1


def test_judge_prompt_placeholders():
    assert JP.placeholders("score") == {"question", "checklist", "answer"}


# ------------------------------------------------------------------ vLLM 확인 · 처리량
def test_check_server_rejects_wrong_setups():
    with FakeVLLM("m1", lambda r: "x") as s:
        assert check_server(s.base_url, "test-key", "m1")["max_model_len"] == 16384
        with pytest.raises(ServerCheckError, match="401"):
            check_server(s.base_url, "wrong", "m1")
        with pytest.raises(ServerCheckError, match="실험 모델 m2"):
            check_server(s.base_url, "test-key", "m2")
        url = s.base_url
    with pytest.raises(ServerCheckError, match="연결 실패"):
        check_server(url, "test-key", "m1", timeout=2)
    with FakeVLLM("m1", lambda r: "x", api_key=None) as s, pytest.raises(ServerCheckError, match="키 없이"):
        check_server(s.base_url, "any", "m1")
    with FakeVLLM("m1", lambda r: "x", max_model_len=8192) as s, pytest.raises(ServerCheckError, match="8192"):
        check_server(s.base_url, "test-key", "m1")


def test_summarize_window():
    s = [Sample(0, 1, 3, 100, 20), Sample(0, 5, 9, 100, 40), Sample(0, 20, 21, 999, 999)]
    r = summarize(s, 0, 7)                                              # 두 번째는 출력의 절반만 창 안
    assert r["input_tok_s"] == round(200 / 7, 1) and r["output_tok_s"] == round(40 / 7, 1) and r["requests"] == 1


def test_measure_recovers_known_rate():
    base = {"model": "m", "messages": [{"role": "user", "content": "가" * 2000}], "max_tokens": 50, "temperature": 0.1}
    assert make_request(base, "mixed")["messages"] != make_request(base, "mixed")["messages"]   # 캐시 회피 표식

    async def go(url, workload):
        async with openai.AsyncOpenAI(base_url=url, api_key="test-key", max_retries=0) as c:
            return await measure(c, [base], workload, 8, warmup_s=0.5, window_s=2.0)
    with FakeVLLM("m", lambda r: "가" * 100, prefill_tps=20000, decode_tps=2000) as s:
        pre = asyncio.run(go(s.base_url, "prefill"))
        dec = asyncio.run(go(s.base_url, "decode"))
    assert pre["errors"] == dec["errors"] == 0
    assert pre["input_tok_s"] == pytest.approx(20000, rel=0.25)
    assert dec["output_tok_s"] == pytest.approx(2000, rel=0.25)
    assert np.isfinite(pre["ttft_p50_s"])


def test_free_v1_matches_frozen_manifest():
    PromptSet.load("free_v1").check_frozen()
    FREE.check_frozen()
    JP.check_frozen()


def test_checklist_is_frozen(tmp_path):
    src = ROOT / "configs/allganize_checklist.yaml"
    J.check_checklist_frozen(src)
    copy = tmp_path / src.name
    copy.write_text(src.read_text(encoding="utf-8") + "# 바뀜\n", encoding="utf-8")
    copy.with_suffix(".sha256").write_text(J.checklist_hash(src), encoding="utf-8")
    with pytest.raises(RuntimeError, match="확인 항목"):
        J.check_checklist_frozen(copy)
