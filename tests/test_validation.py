"""검증 실험 1단계 준비 (결정 012, 이슈 #27): 데이터 변환 · 개발용 분리 · S3-RV · 검증 전 답 채점 · 멈추는 기준. 모두 로컬."""
import asyncio
import json
from dataclasses import replace

import pytest

from rag_lift.analysis import stage1 as S
from rag_lift.data import koblex as kb
from rag_lift.data import kolongrag as kl
from rag_lift.data.split import mark_split
from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, read_calls
from rag_lift.runner import (
    ExperimentRunner, PromptAwareResponder, load_experiment_config, parse_experiment_config, read_jsonl,
)
from rag_lift.scoring import judge as J
from rag_lift.scoring import load_results
from rag_lift.structures import PromptSet

from test_pilot2 import QueryBuilder
from test_runner import CFG_RAW, MODELS, ROOT

EXP = ROOT / "configs" / "experiments"
FREE3 = PromptSet.load("free_v3")
TEXTS = {f"p{i}": f"p{i} " * 200 for i in range(60)}


# ------------------------------------------------------------------ KoBLEX
STATUTES = [
    {"index": "민법 1조", "hierarchy": "민법 1조", "content": "제1장 통칙"},
    {"index": "민법 2조  신의성실", "hierarchy": "민법 2조  신의성실 1항", "content": "①권리의 행사는 신의에 좇아야 한다."},
    {"index": "민법 840조  이혼원인", "hierarchy": "민법 840조  이혼원인", "content": "제840조(이혼원인) 다음 각호의 경우"},
    {"index": "민법 840조  이혼원인", "hierarchy": "민법 840조  이혼원인 1호", "content": "1. 부정한 행위"},
    {"index": "민법 840조  이혼원인", "hierarchy": "민법 840조  이혼원인 2호", "content": "2. 악의의 유기"},
    {"index": "상법 1조", "hierarchy": "상법 1조  목적", "content": "제1조 목적 <img src=x>"},
]


def qa(i, contexts):
    return {"id": f"qa_{i}", "question": "을은 어떻게 하는가?", "answer": "을은 청구할 수 있다. 다만 기한이 있다.",
            "background": "갑과 을은\r\n계약했다.", "contexts": contexts, "n_hops": len(contexts)}


def test_koblex_convert_matches_split_and_tag_variants():
    rows = [
        qa(1, [{"hierarchy": "민법 2조  신의성실 1항", "content": "①권리의 행사는 신의에 좇아야 한다."}]),
        qa(2, [{"hierarchy": "민법 840조  이혼원인", "content": "제840조(이혼원인) 다음 각호의 경우\n1. 부정한 행위\n2. 악의의  유기"}]),
        qa(3, [{"hierarchy": "상법 1조  목적", "content": "제1조 목적"}]),
        qa(4, [{"hierarchy": "형법 1조", "content": "없는 조문"}]),
    ]
    items, passages = kb.convert(rows, STATUTES)
    assert len(passages) == 6 and passages[1]["text"].startswith("민법 2조  신의성실 1항\n①")
    g = [it["gold_evidence_ids"] for it in items]
    assert g[0] == ["kbx000002"]
    assert g[1] == ["kbx000003", "kbx000004", "kbx000005"]        # 항 본문 + 호 줄 (공백 차이 무시)
    assert g[2] == ["kbx000006"]                                   # 같은 hierarchy 가 하나뿐
    assert items[3]["meta"]["excluded"] and items[3]["meta"]["exclude_reason"] == "gold_statute_missing"
    assert items[0]["question"] == "[상황]\n갑과 을은\n계약했다.\n\n[질문]\n을은 어떻게 하는가?"
    assert items[0]["answer_type"] == "free" and items[0]["qid"] == "koblex_0001"


def test_checklist_draft_keeps_dates_together():
    assert kb.draft_checklist("2023. 6. 1.까지 신고해야 한다. 다만 연장할 수 있습니다.") == [
        "2023. 6. 1.까지 신고해야 한다.", "다만 연장할 수 있습니다."]


# ------------------------------------------------------------------ Ko-LongRAG
F = kl.Fields()


def klrow(i, docs, answer="서울"):
    return {"question": f"질문 {i}", "answer": answer, "context": docs}


def test_kolongrag_convert_dedups_docs_and_drops_unanswerable():
    a, b, c = {"Title": "가", "Text": "가 본문"}, {"Title": "나", "Text": "나 본문"}, {"Title": "다", "Text": "다 본문"}
    rows = [klrow(1, [a, b]), klrow(2, json.dumps([b, c], ensure_ascii=False)),
            klrow(3, [a, c], answer="제공된 문서에는 이 질문에 답할 충분한 정보가 없습니다."), klrow(4, [a])]
    items, passages = kl.convert(rows, F)
    assert [p["doc_id"] for p in passages] == ["klr00001", "klr00002", "klr00003"]
    assert passages[0]["text"] == "가\n가 본문"
    assert items[0]["meta"]["context_doc_ids"] == ["klr00001", "klr00002"]
    assert items[1]["meta"]["context_doc_ids"] == ["klr00002", "klr00003"]
    assert all(it["gold_evidence_ids"] == [] for it in items)      # 정답 문서 표시가 없음
    assert [it["meta"].get("exclude_reason") for it in items] == [None, None, "unanswerable", "fewer_than_two_documents"]


def test_kolongrag_title_text_string():
    """실제 원본 형식 (2026-12-30 확인): context 는 "Title: 제목 Text:본문" 을 이어 붙인 문자열."""
    s = "Title: BAE 해리어 II Text:전투기다. Title: 알파시르 Text:북다르푸르 주의 주도. 본문 속 Title: 가짜 Text:는 그대로"
    assert kl.split_title_text(s, ["BAE 해리어 II", "알파시르"]) == [
        ("BAE 해리어 II", "전투기다."), ("알파시르", "북다르푸르 주의 주도. 본문 속 Title: 가짜 Text:는 그대로")]
    f = replace(F, titles="titles", qtype="task", multi_filter={"column": "task", "value": "multidocQA"})
    rows = [{"id": "m0", "task": "multidocQA", "question": "q", "answer": "a", "titles": ["가", "나"],
             "context": "Title: 가 Text:가 본문 Title: 나 Text:나 본문"},
            {"id": "s0", "task": "singledocQA", "question": "q", "answer": "a", "titles": ["가"], "context": "Title: 가 Text:x"}]
    items, passages = kl.convert(kl.select_multi(rows, f), f)
    assert len(items) == 1 and [p["text"] for p in passages] == ["가\n가 본문", "나\n나 본문"]
    assert items[0]["meta"]["qtype"] == "multidocQA" and items[0]["meta"]["source_id"] == "m0"
    with pytest.raises(kl.SchemaError, match="있는 값"):
        kl.select_multi(rows, replace(f, multi_filter={"column": "task", "value": "multi"}))


def test_kolongrag_schema_errors_and_filters():
    with pytest.raises(kl.SchemaError, match="없는 필드"):
        kl.convert([{"q": "x", "answer": "y", "context": []}], F)
    with pytest.raises(kl.SchemaError, match="키가 없음"):
        kl.parse_context([{"heading": "x", "body": "y"}], F)
    assert kl.parse_context({"title": ["가", "나"], "text": ["1", "2"]}, F) == [("가", "1"), ("나", "2")]
    f = replace(F, multi_filter={"column": "type", "value": "multi"})
    assert len(kl.select_multi([{"type": "single"}, {"type": "multi"}], f)) == 1
    raw = {"dataset": {"repo": "r", "revision": None, "config": None, "split": "test"},
           "fields": {"question": "Question", "unanswerable_markers": ["없음"]}}
    cfg = kl.load_config(raw)
    assert cfg.fields.question == "Question" and cfg.fields.unanswerable_markers == ("없음",)
    assert kl.load_config({"dataset": raw["dataset"]}).fields == F


# ------------------------------------------------------------------ 개발용 분리 · 설정
def test_dev_split_is_deterministic_and_skips_excluded():
    items = [{"qid": f"x_{i:04d}", "meta": {"excluded": i % 10 == 0}} for i in range(100)]
    a = [it["meta"].get("split") for it in mark_split(json.loads(json.dumps(items)))]
    b = [it["meta"].get("split") for it in mark_split(json.loads(json.dumps(items)))]
    assert a == b and a.count("dev") == 30 and a.count("test") == 60 and a.count(None) == 10
    with pytest.raises(ValueError, match="모자람"):
        mark_split(items[:5])


def test_validation_configs_and_split_selection():
    for name in ("validation_dev_koblex", "validation_dev_kolongrag"):
        cfg = load_experiment_config(EXP / f"{name}.yaml")
        assert cfg.items.split == "dev" and cfg.s3r_reuse and cfg.prompt_version == "free_v3"
        assert set(cfg.conditions) == {"S0", "S1", "S3", "S3-RV"} and cfg.models == ["qwen3-14b-vllm", "gemma3-12b-vllm"]
    items = [{"qid": f"q{i}", "meta": {"split": "dev" if i < 2 else "test"}} for i in range(5)]
    assert [it["qid"] for it in cfg.items.apply(items)] == ["q0", "q1"]
    with pytest.raises(ValueError, match="split=dev"):
        cfg.items.apply([{"qid": "q", "meta": {}}])
    with pytest.raises(ValueError, match="S3-RV"):
        parse_experiment_config({**CFG_RAW, "conditions": {"S3-RV": ["N1"]}, "s3r_reuse": True})


def test_free_v3_keeps_free_v2_shape():
    v2 = PromptSet.load("free_v2")
    assert sorted(FREE3.texts) == sorted(v2.texts)
    assert all(FREE3.placeholders(n) == v2.placeholders(n) for n in v2.texts)
    assert not any(w in t for t in FREE3.texts.values() for w in ("PDF", "공공기관", "사업명"))
    FREE3.check_frozen()                               # 2026-12-30 사용자 확인 뒤 고정


# ------------------------------------------------------------------ S3-RV · 채점
def free_items(n=3):
    return [{"dataset": "v", "qid": f"v_{i:04d}", "question": f"질문 {i}번은?", "answer_type": "free",
             "gold_answer": f"정답 {i}", "gold_evidence_ids": [f"d{i}"], "meta": {"split": "dev"}} for i in range(n)]


class FlipVerify(PromptAwareResponder):
    """검증 단계에서 늘 "수정" → 검증 전 · 뒤 답이 달라짐."""

    def __call__(self, request):
        text = request["messages"][-1]["content"]
        if "[답안]" in text:
            return json.dumps({"verdict": "수정", "answer": "고친 답", "reason": "모의"}, ensure_ascii=False)
        return super().__call__(request)


def run_validation(tmp_path, responder):
    items = free_items()
    cfg = parse_experiment_config({**CFG_RAW, "conditions": {"S0": ["none"], "S1": ["N1"], "S3": ["N1"], "S3-RV": ["N1"]},
                                   "s3r_reuse": True, "items": {"split": "dev"}})
    mock = MockAsyncOpenAI(responder)
    d = tmp_path / "v"
    factory = LLMFactory(MODELS, CallLogger(d / "calls.jsonl"), openai_client_factory=lambda b: mock)
    res = asyncio.run(ExperimentRunner(cfg, cfg.items.apply(items), factory, QueryBuilder(), FREE3, d,
                                       texts=TEXTS).run())
    assert res.errors == 0 and res.waiting == 0
    return d, items


def test_s3rv_reuses_front_and_verifies(tmp_path):
    gold = {it["question"]: it["gold_answer"] for it in free_items()}
    d, _ = run_validation(tmp_path, FlipVerify(FREE3, gold_by_question=gold, answer_type="free", n_subs=3))
    recs = read_jsonl(d / "results.jsonl")
    rv = [r for r in recs if r["structure"] == "S3-RV"]
    assert len(recs) == 24 and len(rv) == 6
    for r in rv:
        fin = r["steps"][-1]
        assert fin["step"] == "s3_final" and fin["synth"] != fin["final"] == "고친 답"
        assert r["reused"]["source"] == r["run_key"].replace("|S3-RV|", "|S3|")
    new = {c["step"] for c in read_calls(d / "calls.jsonl") if c["structure"] == "S3-RV"}
    assert new == {"s3_synth", "s3_verify"}

    # 검증 전 답(B · C)도 따로 채점
    units = J.to_judge(recs, {})
    synth = [u for u in units if u["run_key"].endswith(J.SYNTH_SUFFIX)]
    assert len(units) == 24 + 12 and len(synth) == 12 and {u["structure"] for u in synth} == {"S3", "S3-RV"}
    checklist = {it["qid"]: ["항목 1", "항목 2"] for it in free_items()}
    by_q = {it["qid"]: it for it in free_items()}
    reqs = [J.build_request(u, by_q[u["qid"]], checklist[u["qid"]], PromptSet.load("judge_v2"), "judge") for u in units]
    assert len({q["custom_id"] for q in reqs}) == 36
    assert not any(w in json.dumps(reqs, ensure_ascii=False) for w in ("S3-RV", "synth", "qwen"))
    rows, failed = J.scores_from_batch([J.mock_response(q) for q in reqs], recs, checklist)
    assert failed == [] and len(rows) == 36
    J.append_scores(d, rows)
    scores = J.load_scores(d)
    assert len(scores) == 36 and J.to_judge(recs, scores) == []
    for r in rv:
        assert J.synth_score(r, scores) == scores[r["run_key"] + J.SYNTH_SUFFIX]
    s1 = next(r for r in recs if r["structure"] == "S1")
    assert J.synth_score(s1, scores) == 0


def test_same_synth_and_final_is_judged_once(tmp_path):
    gold = {it["question"]: it["gold_answer"] for it in free_items()}
    d, _ = run_validation(tmp_path, PromptAwareResponder(FREE3, gold_by_question=gold, answer_type="free", n_subs=3))
    recs = read_jsonl(d / "results.jsonl")
    same = [r for r in recs if r["structure"] in J.SYNTH_STRUCTURES and J.synth_answer(r) == r["answer"]]
    assert same and all(J.synth_score(r, {r["run_key"]: 2}) == 2 for r in same)
    assert len(J.to_judge(recs, {})) == 24 + sum(J.synth_answer(r) not in (None, r["answer"]) for r in recs)


# ------------------------------------------------------------------ 멈추는 기준
def rec(model, structure, key, answer="답", unrecovered=()):
    return {"model": model, "structure": structure, "run_key": key, "answer": answer, "steps": [],
            "format_unrecovered": list(unrecovered), "prompt_tokens": 100, "completion_tokens": 10,
            "finished_at": "2026-12-30T00:10:00+00:00", "elapsed_s": 60}


def test_stage1_stop_checks():
    recs = [rec("m", "S1", f"s1_{i}") for i in range(10)] + [rec("m", "S0", f"s0_{i}") for i in range(10)]
    high = {r["run_key"]: 2 for r in recs if r["structure"] == "S1"} | {r["run_key"]: 0 for r in recs if r["structure"] == "S0"}
    lv = S.level_scores(recs, high)
    assert lv == {"m": {"S0": 0.0, "S1": 1.0}}
    assert S.stop_checks(lv, S.format_rates(recs)) == ["S1 평균 1.000 >= 0.9"]
    close = {k: 1 for k in high}
    assert any("0.05 이내" in x for x in S.stop_checks(S.level_scores(recs, close), {}))
    bad = recs + [rec("m", "S3", "s3", unrecovered=["s3_plan"])]
    assert S.format_rates(bad)["m"] == pytest.approx(1 / 21)
    assert S.stop_checks(S.level_scores(recs, {}), {"m": 0.06}) == ["형식 실패 m 6.0% > 5%"]   # 채점 전
    assert S.level_scores(recs, {})["m"]["S1"] is None
    assert S.token_profile(recs)["m"]["S1"] == (100, 10)
    assert S.wall_hours(recs)["m"] == pytest.approx(60 / 3600)
