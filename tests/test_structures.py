"""4단계: 구조 S0 · S1 · S2 · S3 · S1-B · S2-B (모의 백엔드 + 가짜 검색기, API 호출 없음)."""
import asyncio
import re

import pytest

from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, parse_models_config
from rag_lift.retrieval.index import Hit
from rag_lift.structures import (
    STRUCTURES, BudgetConfig, Ctx, EvidencePool, PromptSet, Run, StructureNotApplicable, run_structure,
)
from rag_lift.structures.parsing import (
    cited_numbers, parse_answer, parse_json_object, parse_plan, parse_s2_decision, parse_selection,
    parse_verdict,
)

PROMPTS = PromptSet.load("v1")

ITEM = {
    "dataset": "kcl_mcqa",
    "qid": "kcl_mcqa_0001",
    "question": "갑의 청구는 인용되는가?\n\nA. 가\nB. 나\nC. 다\nD. 라\nE. 마",
    "choices": {k: k for k in "ABCDE"},
    "gold_answer": "C",
    "gold_evidence_ids": ["prec_0001", "prec_0002"],
    "meta": {"stem": "갑의 청구는 인용되는가?", "gold_usable_ids": ["prec_0001"]},
}

# 마지막 user 메시지로 단계 판별
STEP_MARKERS = [
    ("retry", "출력 형식이 지시와 다릅니다"),
    ("s2_query", "가장 먼저 확인해야 할 내용을 찾는 검색어"),
    ("s2_decide", "추가 검색은 앞으로"),
    ("s2_final", "더 검색할 수 없으므로"),
    ("s3_plan", "하위 질문을 1~3개"),
    ("s3_draft", "하위 질문에 답하십시오"),
    ("s3_select", "답변 초안입니다"),
    ("s3_synth", "종합해 객관식"),
    ("s3_verify", "옳은지 검토"),
    ("s1_answer", "[근거]를 참고해"),
    ("s0_answer", "다음 객관식 문제를 푸십시오"),
]


def step_of(request):
    last = request["messages"][-1]["content"]
    for name, marker in STEP_MARKERS:
        if marker in last:
            return name
    raise AssertionError(f"단계를 알 수 없는 요청: {last[:80]}")


class Script:
    """단계 이름 → 응답 목록(차례로 소비). 목록이 비면 기본 응답."""

    DEFAULT = {
        "s0_answer": "풀이.\n정답: C",
        "s1_answer": "근거 [1]에 따름.\n정답: C",
        "s2_query": "검색어: 청구 인용 요건",
        "s2_decide": "풀이: [1]에 따름.\n정답: C",
        "s2_final": "풀이: [1].\n정답: C",
        "s3_plan": '{"sub_questions": ["요건은?", "예외는?"]}',
        "s3_draft": "근거 [1]에 따르면 요건을 갖춤.",
        "s3_select": '{"drafts": [1, 2], "evidence": [1, 2]}',
        "s3_synth": "풀이 [1].\n정답: C",
        "s3_verify": '{"verdict": "유지", "answer": "C", "reason": "근거와 맞음"}',
        "retry": "정답: C",
    }

    def __init__(self, **overrides):
        self.queues = {k: list(v) if isinstance(v, list) else [v] for k, v in overrides.items()}
        self.seen: list[str] = []

    def __call__(self, request):
        step = step_of(request)
        self.seen.append(step)
        q = self.queues.get(step)
        if q:
            return q.pop(0)
        return self.DEFAULT[step]


class FakeBuilder:
    def __init__(self, chunk_chars=100, per_call=3):
        self.calls = []
        self.chunk_chars = chunk_chars
        self.per_call = per_call

    def build(self, condition, query, gold_doc_ids=(), seed_key=""):
        self.calls.append({"condition": condition, "query": query, "gold": list(gold_doc_ids), "seed_key": seed_key})
        n = len(self.calls)
        return [
            Hit(idx=i, pid=f"p{n}_{i}", doc_id=f"prec_{n:04d}", text=(f"판례{n}-{i} " * 2000)[: self.chunk_chars],
                dense_score=1.0 - i / 10, role="retrieved")
            for i in range(self.per_call)
        ]


def make_config():
    return parse_models_config({
        "backends": {"openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "X"},
                     "vllm": {"base_url": "http://localhost:8000/v1", "api_key_default": "EMPTY"}},
        "defaults": {"concurrency": 4, "max_retries": 0, "retry_base_s": 0.0},
        "models": {
            "or-qwen": {"backend": "openrouter", "name": "qwen/qwen3-14b", "thinking_control": "openrouter_reasoning"},
            "vllm-qwen": {"backend": "vllm", "name": "Qwen/Qwen3-4B", "thinking_control": "chat_template"},
            "gemma": {"backend": "openrouter", "name": "google/gemma-3-12b-it", "thinking_control": "none"},
            "suffix": {"backend": "openrouter", "name": "x/y", "thinking_control": "no_think_suffix"},
        },
    })


def setup(structure, script=None, *, model="or-qwen", noise="N1", builder=None, **mock_kw):
    script = script or Script()
    mock = MockAsyncOpenAI(script, **mock_kw)
    logger = CallLogger(None)
    factory = LLMFactory(make_config(), logger, openai_client_factory=lambda b: mock)
    builder = builder or FakeBuilder()
    ctx = Ctx(llm=factory.get(model), builder=builder, prompts=PROMPTS, run=Run(ITEM, noise, rep=2),
              structure=structure)
    return ctx, mock, logger, builder, script


def run(ctx):
    return asyncio.run(run_structure(ctx))


# ------------------------------------------------------------------ 프롬프트
def test_prompt_files_and_placeholders():
    expected = {"system", "format_retry", "s0_answer", "s1_answer", "s2_query", "s2_decide", "s2_final",
                "s3_plan", "s3_draft", "s3_select", "s3_synth", "s3_verify"}
    assert set(PROMPTS.texts) == expected
    assert PROMPTS.placeholders("s2_decide") == {"queries", "evidence", "question", "remaining"}
    # JSON 예시의 중괄호는 자리표시자가 아님
    assert PROMPTS.placeholders("s3_plan") == {"question"}
    out = PROMPTS.render("s3_plan", question="Q")
    assert '{"sub_questions"' in out and "Q" in out


def test_prompt_render_rejects_missing_or_extra_keys():
    with pytest.raises(KeyError):
        PROMPTS.render("s1_answer", question="Q")
    with pytest.raises(KeyError):
        PROMPTS.render("s0_answer", question="Q", evidence="E")


def test_prompt_manifest_is_stable():
    again = PromptSet.load("v1")
    assert again.manifest() == PROMPTS.manifest()
    assert len(PROMPTS.fingerprint()) == 16


# ------------------------------------------------------------------ 해석
@pytest.mark.parametrize("text,expected", [
    ("정답: C", "C"),
    ("정답：(B)", "B"),
    ("정답: [E]", "E"),
    ("정답: A 라고 했지만 다시 보면\n정답: D", "D"),
    ("답은 C 입니다", None),
    ("정답: F", None),
    ("정답: C입니다", "C"),
    ("정답: D번", "D"),
    ("정답: Close", None),
    # 결정 011: 굵은 글씨는 인정, 나열한 답은 형식 실패
    ("**정답:** B", "B"),
    ("**정답**: D. ㄱ, ㄴ", "D"),
    ("정답: **(C)**", "C"),
    ("정답: E (A 회사의 분할합병)", "E"),
    ("정답: B, 근거 [1]", "B"),
    ("정답: C\nA, B는 틀림", "C"),
    ("정답: (A, B, C, D, E)", None),
    ("정답: (D, E)", None),
    ("정답: (B), (D)", None),
    ("정답: B와 C", None),
    ("정답: A, B입니다", None),
    ("정답: B D", None),
    ("**정답:** (A, B)", None),
    ("정답: (A, B, C, D, E 중 하나)", None),
    ("정답: (A, B, C, D, E 중 하나) C", "C"),
    ("정답: B\n정답: (B, C)", None),
])
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_parse_s2_decision():
    assert parse_s2_decision("풀이: ...\n정답: B") == ("answer", "B")
    assert parse_s2_decision("검색어: 소멸시효 중단 사유") == ("search", "소멸시효 중단 사유")
    assert parse_s2_decision("검색어: \"따옴표 질의\"") == ("search", "따옴표 질의")
    assert parse_s2_decision("모르겠습니다") is None
    assert parse_s2_decision("정답: (A, B, C, D, E 중 하나)\n검색어: 소멸시효") == ("search", "소멸시효")


def test_parse_json_variants():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object("JSON 아님") is None
    assert parse_plan('{"sub_questions": ["a", "b", "c", "d"]}') == ["a", "b", "c"]
    assert parse_plan('{"sub_questions": []}') is None
    assert parse_selection('{"drafts": [1], "evidence": ["2", 3]}') == ([1], [2, 3])
    assert parse_selection('{"drafts": "1"}') is None
    assert parse_verdict('{"verdict": "수정", "answer": "(b)", "reason": "x"}')["answer"] == "B"
    assert parse_verdict('{"verdict": "몰라", "answer": "B"}') is None
    assert parse_verdict('{"verdict": "유지", "answer": "**C**", "reason": "x"}')["answer"] == "C"
    assert parse_verdict('{"verdict": "유지", "answer": "A, B, C, D, E 중 하나", "reason": "x"}') is None
    assert parse_verdict('{"verdict": "수정", "answer": "(B, D)", "reason": "x"}') is None
    assert cited_numbers("[2]와 [1], 다시 [2]") == [2, 1]


# ------------------------------------------------------------------ S0 · S1
def test_s0_one_call_no_retrieval():
    ctx, mock, logger, builder, _ = setup("S0")
    res = run(ctx)
    assert res.answer == "C" and res.correct and res.n_calls == 1
    assert builder.calls == [] and res.searches == []
    req = mock.requests[0]
    assert req["temperature"] == 0.1
    assert req["extra_body"] == {"reasoning": {"enabled": False}}  # thinking 끔
    assert req["messages"][0]["content"] == PROMPTS.texts["system"]
    rec = logger.records[0]
    assert rec["run_key"] == "kcl_mcqa|kcl_mcqa_0001|or-qwen|S0|N1|r2"
    assert rec["structure"] == "S0" and rec["noise"] == "N1" and rec["rep"] == 2


def test_s1_uses_question_as_query_and_numbers_evidence():
    ctx, mock, _, builder, _ = setup("S1", noise="N0")
    res = run(ctx)
    assert res.correct and res.n_calls == 1
    assert builder.calls[0]["query"] == ITEM["question"]
    assert builder.calls[0]["condition"] == "N0"
    assert builder.calls[0]["gold"] == ["prec_0001"]  # 사용 가능한 정답 판례만
    assert builder.calls[0]["seed_key"] == "kcl_mcqa_0001"  # 2단계 평가와 같은 시드
    user = mock.requests[0]["messages"][-1]["content"]
    assert "[1] 판례1-0" in user and "[3] 판례1-2" in user
    assert "prec_" not in user  # 문서 ID 는 보여 주지 않음
    assert res.searches[0]["pids"] == ["p1_0", "p1_1", "p1_2"]


def test_format_retry_recovers():
    ctx, mock, logger, _, script = setup("S1", Script(s1_answer="답은 C 같습니다"))
    res = run(ctx)
    assert res.answer == "C" and res.correct
    assert res.n_calls == 2 and res.format_failures == ["s1_answer"] and res.format_unrecovered == []
    retry = mock.requests[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": "답은 C 같습니다"}
    assert retry[-1]["content"] == PROMPTS.texts["format_retry"]
    assert [r["step"] for r in logger.records] == ["s1_answer", "s1_answer_retry"]


def test_format_failure_twice_is_reported_as_wrong():
    ctx, *_ = setup("S1", Script(s1_answer="모름", retry="역시 모름"))
    res = run(ctx)
    assert res.answer is None and not res.correct
    assert res.format_failures == ["s1_answer"] and res.format_unrecovered == ["s1_answer"]
    assert res.n_calls == 2  # 재시도는 1회만


# ------------------------------------------------------------------ S2
def test_s2_answers_after_first_search():
    ctx, mock, _, builder, script = setup("S2")
    res = run(ctx)
    assert script.seen == ["s2_query", "s2_decide"]
    assert res.n_calls == 2 and res.correct
    assert builder.calls[0]["query"] == "청구 인용 요건"
    assert mock.requests[0]["temperature"] == 0.0  # 검색어 = 판단 단계
    assert "앞으로 2번 더" in mock.requests[1]["messages"][-1]["content"]


def test_s2_max_three_searches_then_final():
    script = Script(s2_decide=["검색어: 두 번째", "검색어: 세 번째"])
    ctx, mock, _, builder, script = setup("S2", script)
    res = run(ctx)
    assert script.seen == ["s2_query", "s2_decide", "s2_decide", "s2_final"]
    assert res.n_calls == 4 and len(builder.calls) == 3
    assert [c["query"] for c in builder.calls] == ["청구 인용 요건", "두 번째", "세 번째"]
    final_prompt = mock.requests[-1]["messages"][-1]["content"]
    assert "1. 청구 인용 요건\n2. 두 번째\n3. 세 번째" in final_prompt
    # 이전 검색 결과도 같은 번호로 남음
    assert "[1] 판례1-0" in final_prompt and "[9] 판례3-2" in final_prompt
    assert "앞으로 1번 더" in mock.requests[2]["messages"][-1]["content"]


def test_s2_bad_decision_forces_final():
    ctx, _, _, _, script = setup("S2", Script(s2_decide="음...", retry="역시 음..."))
    res = run(ctx)
    assert script.seen == ["s2_query", "s2_decide", "retry", "s2_final"]
    assert "s2_decide:forced_final" in res.fallbacks and res.correct


def test_s2_bad_query_falls_back_to_stem():
    ctx, _, _, builder, _ = setup("S2", Script(s2_query="모름", retry="모름"))
    res = run(ctx)
    assert builder.calls[0]["query"] == ITEM["meta"]["stem"]
    assert "s2_query:question_as_query" in res.fallbacks


def test_s2_drops_oldest_evidence_over_cap():
    # 검색 1회 = 3조각 × 6,000자 = 18,000자 → 상한 16,000자를 넘으면 이전 회차부터 뺌, 이번 회차는 유지
    builder = FakeBuilder(chunk_chars=6000)
    script = Script(s2_decide=["검색어: 둘"])
    ctx, mock, _, _, _ = setup("S2", script, builder=builder)
    res = run(ctx)
    assert set(res.evidence_dropped) == {"p1_0", "p1_1", "p1_2"}
    second = mock.requests[-1]["messages"][-1]["content"]
    assert "[4] 판례2-0" in second and "[1] 판례1-0" not in second


# ------------------------------------------------------------------ S3
def test_s3_full_flow_six_calls():
    ctx, mock, logger, builder, script = setup("S3")
    res = run(ctx)
    assert sorted(script.seen) == sorted(["s3_plan", "s3_draft", "s3_draft", "s3_select", "s3_synth", "s3_verify"])
    assert res.n_calls == 6 and res.correct and res.fallbacks == []
    assert [c["query"] for c in builder.calls] == ["요건은?", "예외는?"]
    temps = {r["step"]: r["request"]["temperature"] for r in logger.records}
    assert temps == {"s3_plan": 0.0, "s3_draft1": 0.1, "s3_draft2": 0.1, "s3_select": 0.0,
                     "s3_synth": 0.1, "s3_verify": 0.0}
    # 초안 2 는 전역 번호 4~6 을 받음
    d2 = [r for r in mock.requests if "예외는?" in r["messages"][-1]["content"] and step_of(r) == "s3_draft"][0]
    assert "[4] 판례2-0" in d2["messages"][-1]["content"]
    synth = [r for r in mock.requests if step_of(r) == "s3_synth"][0]["messages"][-1]["content"]
    assert "[1] 판례1-0" in synth and "[2] 판례1-1" in synth and "[3]" not in synth


def test_s3_verifier_can_change_answer():
    ctx, *_ = setup("S3", Script(s3_synth="정답: B", s3_verify='{"verdict": "수정", "answer": "C", "reason": "r"}'))
    res = run(ctx)
    assert res.answer == "C" and res.correct
    final = [s for s in res.steps if s["step"] == "s3_final"][0]
    assert final["synth"] == "B" and final["final"] == "C"


def test_s3_fallbacks():
    script = Script(s3_plan="계획 없음", s3_select="선택 못함", s3_verify="검증 못함")
    script.DEFAULT = {**Script.DEFAULT, "retry": "여전히 형식 아님"}
    ctx, _, _, builder, _ = setup("S3", script)
    res = run(ctx)
    assert builder.calls[0]["query"] == ITEM["meta"]["stem"]
    assert {"s3_plan:question_as_sub", "s3_select:use_all", "s3_verify:keep_synth"} <= set(res.fallbacks)
    assert res.format_unrecovered == ["s3_plan", "s3_select", "s3_verify"]
    assert res.answer == "C"
    # 계획 1(+재시도) + 초안 1 + 선택 1(+1) + 종합 1 + 검증 1(+1)
    assert res.n_calls == 8


def test_s3_caps_sub_questions_at_three():
    ctx, _, _, builder, script = setup("S3", Script(s3_plan='{"sub_questions": ["a", "b", "c", "d", "e"]}'))
    res = run(ctx)
    assert len(builder.calls) == 3 and script.seen.count("s3_draft") == 3
    assert res.n_calls == 7


# ------------------------------------------------------------------ 예산 맞춤 (S1-B · S2-B)
def test_s1b_turns_thinking_on_with_budget():
    resp = {"content": "정답: C", "reasoning": "생각...", "usage": {"prompt_tokens": 10, "completion_tokens": 900,
                                                                  "reasoning_tokens": 800}}
    ctx, mock, logger, _, _ = setup("S1-B", Script(s1_answer=resp))
    res = run(ctx)
    req = mock.requests[0]
    assert req["max_tokens"] == 1488   # 2,000 에서 답 몫 512 를 남김
    assert req["extra_body"] == {"reasoning": {"enabled": True, "max_tokens": 976}}
    assert res.correct and res.thinking_leaks == 0 and res.reasoning_tokens == 800
    assert res.budget == {"total": 2000, "used": 900, "remaining": 1100}
    assert logger.records[0]["thinking_enabled"] is True
    assert logger.records[0]["response_thinking"] == "생각..."


def test_s1b_vllm_and_suffix_models():
    ctx, mock, *_ = setup("S1-B", model="vllm-qwen")
    run(ctx)
    assert mock.requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    ctx, mock, *_ = setup("S1-B", model="suffix")
    run(ctx)
    assert not mock.requests[0]["messages"][-1]["content"].endswith("/no_think")


@pytest.mark.parametrize("structure", ["S1-B", "S2-B"])
def test_budget_structures_not_applicable_without_thinking(structure):
    ctx, mock, *_ = setup(structure, model="gemma")
    with pytest.raises(StructureNotApplicable):
        run(ctx)
    assert mock.requests == []


def test_s2b_shares_one_output_budget():
    usage = lambda n: {"prompt_tokens": 10, "completion_tokens": n}
    script = Script(
        s2_query={"content": "검색어: q1", "usage": usage(100)},
        s2_decide=[{"content": "검색어: q2", "usage": usage(500)}],
        s2_final={"content": "정답: C", "usage": usage(200)},
    )
    ctx, mock, _, builder, script = setup("S2-B", script)
    res = run(ctx)
    # 검색어는 단계 상한 128 (thinking 끔), 이후 남은 예산 1900 → 1400 에서 답 몫 512 를 뺀 값
    assert [r["max_tokens"] for r in mock.requests[:3]] == [128, 1388, 888]
    assert mock.requests[0]["extra_body"] == {"reasoning": {"enabled": False}}
    assert all(r["extra_body"]["reasoning"]["enabled"] for r in mock.requests[1:])
    assert res.budget["used"] == sum(s["completion_tokens"] for s in res.steps)
    assert res.budget["used"] <= 2000


def test_s2b_skips_decide_when_budget_low():
    usage = lambda n: {"prompt_tokens": 10, "completion_tokens": n}
    script = Script(s2_query={"content": "검색어: q1", "usage": usage(1500)})
    ctx, mock, _, _, script = setup("S2-B", script)
    res = run(ctx)
    assert script.seen == ["s2_query", "s2_final"]
    assert "s2_decide:skipped_low_budget" in res.fallbacks
    assert mock.requests[-1]["max_tokens"] == 500


# ------------------------------------------------------------------ 공통
@pytest.mark.parametrize("structure", STRUCTURES)
def test_every_call_logged_with_run_key(structure):
    ctx, mock, logger, *_ = setup(structure)
    res = run(ctx)
    assert res.structure == structure and res.prompt_version == "v1"
    assert len(logger.records) == res.n_calls == len(mock.requests)
    keys = {r["run_key"] for r in logger.records}
    assert keys == {f"kcl_mcqa|kcl_mcqa_0001|or-qwen|{structure}|N1|r2"}
    assert res.to_dict()["qid"] == "kcl_mcqa_0001"


@pytest.mark.parametrize("structure,lo,hi", [("S0", 1, 1), ("S1", 1, 1), ("S2", 2, 4), ("S3", 5, 7)])
def test_call_counts_within_design(structure, lo, hi):
    ctx, *_ = setup(structure)
    assert lo <= run(ctx).n_calls <= hi


def test_thinking_off_structures_never_enable_thinking():
    for s in ("S0", "S1", "S2", "S3"):
        ctx, mock, logger, *_ = setup(s, model="suffix")
        run(ctx)
        assert all(r["messages"][-1]["content"].endswith("/no_think") for r in mock.requests)
        assert not any(r["thinking_enabled"] for r in logger.records)


def test_evidence_pool_keeps_numbers():
    pool = EvidencePool()
    a = [Hit(0, "x", "d", "a", 1.0), Hit(1, "y", "d", "b", 1.0)]
    b = [Hit(1, "y", "d", "b", 1.0), Hit(2, "z", "d", "c", 1.0)]
    assert pool.add(a, 1) == [1, 2]
    assert pool.add(b, 2) == [2, 3]
    assert pool.format(pool.by_numbers([3, 1])) == "[1] a\n\n[3] c"


def test_s1b_truncated_thinking_is_not_an_answer():
    # vLLM 은 thinking 예산을 못 정해 출력 상한에서 thinking 이 잘릴 수 있음 → thinking 속 "정답" 을 답으로 읽지 않음
    resp = {"content": "<think>정답: A 인가? 다시 보면", "finish_reason": "length"}
    ctx, *_ = setup("S1-B", Script(s1_answer=[resp, resp]), model="vllm-qwen")
    res = run(ctx)
    assert res.answer is None and res.format_unrecovered == ["s1b_answer"]


def test_prompt_v1_matches_frozen_manifest():
    # v1 은 고정본. 이 테스트가 실패하면 v1 을 고치지 말고 prompts/v2 를 새로 만들 것 (결정 003)
    PROMPTS.check_frozen()
    assert PROMPTS.frozen_manifest() == PROMPTS.manifest()


def test_check_frozen_detects_change(tmp_path):
    d = tmp_path / "v9"
    d.mkdir()
    (d / "system.txt").write_text("원래\n", encoding="utf-8")
    ps = PromptSet.load("v9", tmp_path)
    with pytest.raises(RuntimeError):
        ps.check_frozen(tmp_path)  # 아직 고정 안 함
    (d / "MANIFEST.sha256").write_text(f"{ps.manifest()['system']}  system.txt\n", encoding="utf-8")
    ps.check_frozen(tmp_path)
    (d / "system.txt").write_text("바뀜\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        PromptSet.load("v9", tmp_path).check_frozen(tmp_path)


def _cut(n):
    return {"content": "", "reasoning": "생각...", "finish_reason": "length",
            "usage": {"prompt_tokens": 10, "completion_tokens": n}}


def test_s1b_truncated_thinking_answers_with_reserve():
    ctx, mock, _, _, script = setup("S1-B", Script(s1_answer=[_cut(1488), "정답: C"]))
    res = run(ctx)
    assert script.seen == ["s1_answer", "s1_answer"]   # 형식 재시도 문구 없이 같은 요청
    assert mock.requests[1]["messages"] == mock.requests[0]["messages"]
    assert mock.requests[1]["max_tokens"] == 512
    assert mock.requests[1]["extra_body"] == {"reasoning": {"enabled": False}}
    assert res.correct and "s1b_answer:thinking_truncated" in res.fallbacks
    assert res.budget["used"] <= 2000


def test_s2b_truncated_decide_goes_to_final_with_reserve():
    query = {"content": "검색어: q1", "usage": {"prompt_tokens": 10, "completion_tokens": 100}}
    ctx, mock, _, _, script = setup("S2-B", Script(s2_query=query, s2_decide=_cut(1388)))
    res = run(ctx)
    assert script.seen == ["s2_query", "s2_decide", "s2_final"]
    assert mock.requests[-1]["max_tokens"] == 512
    assert mock.requests[-1]["extra_body"] == {"reasoning": {"enabled": False}}
    assert res.correct and res.budget["used"] <= 2000
    assert {"s2_decide:thinking_truncated", "s2_decide:forced_final"} <= set(res.fallbacks)
