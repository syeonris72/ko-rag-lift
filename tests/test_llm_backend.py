"""3단계: 생성 백엔드 (모의 백엔드로만 시험, API 호출 없음)."""
import asyncio
from pathlib import Path

import openai
import pytest

from rag_lift.llm import (
    CallLogger,
    LLMFactory,
    MockAsyncOpenAI,
    TokenCounter,
    load_models_config,
    parse_models_config,
    read_calls,
    strip_think,
)
from rag_lift.llm.client import LLMClient

ROOT = Path(__file__).resolve().parents[1]
MSGS = [{"role": "system", "content": "시스템"}, {"role": "user", "content": "질문입니다"}]


def make_config(**model_overrides):
    raw = {
        "backends": {
            "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
            "vllm": {"base_url_env": "VLLM_BASE_URL", "api_key_env": "VLLM_API_KEY", "api_key_default": "EMPTY"},
        },
        "defaults": {"concurrency": 8, "max_retries": 3, "retry_base_s": 0.0},
        "models": {
            "or-qwen": {"backend": "openrouter", "name": "qwen/qwen3-14b", "thinking_control": "openrouter_reasoning"},
            "vllm-qwen": {"backend": "vllm", "name": "Qwen/Qwen3-4B", "thinking_control": "chat_template"},
            "gemma": {"backend": "openrouter", "name": "google/gemma-3-12b-it", "thinking_control": "none"},
            "suffix": {"backend": "openrouter", "name": "x/y", "thinking_control": "no_think_suffix"},
            **model_overrides,
        },
    }
    return parse_models_config(raw)


def make_factory(mock, logger=None, concurrency=None):
    return LLMFactory(
        make_config(), logger or CallLogger(None), concurrency=concurrency, openai_client_factory=lambda b: mock
    )


def run(coro):
    return asyncio.run(coro)


async def no_sleep(_):
    return None


# ---------------------------------------------------------------- 설정
def test_models_yaml_loads():
    cfg = load_models_config(ROOT / "configs" / "models.yaml")
    assert {"qwen3-32b", "qwen3-14b", "gemma3-12b", "qwen3-4b-vllm", "qwen3-14b-vllm"} <= set(cfg.models)
    assert cfg.model("qwen3-4b-vllm").thinking_control == "chat_template"
    assert cfg.model("gemma3-12b").thinking_control == "none"
    assert cfg.backend_of("qwen3-14b").base_url == "https://openrouter.ai/api/v1"


def test_invalid_thinking_control_rejected():
    with pytest.raises(ValueError):
        make_config(bad={"backend": "vllm", "name": "a", "thinking_control": "maybe"})


def test_vllm_base_url_from_env(monkeypatch):
    cfg = make_config()
    monkeypatch.setenv("VLLM_BASE_URL", "http://pod:8000/v1")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    b = cfg.backend_of("vllm-qwen")
    assert b.resolve_base_url() == "http://pod:8000/v1"
    assert b.resolve_api_key() == "EMPTY"


def test_missing_api_key_errors(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        make_config().backend_of("or-qwen").resolve_api_key()


# ---------------------------------------------------------------- 같은 클라이언트, base_url 만 다름
def test_real_openai_clients_differ_only_by_base_url(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("VLLM_BASE_URL", "http://pod:8000/v1")
    f = LLMFactory(make_config(), CallLogger(None))
    a, b = f.get("or-qwen"), f.get("vllm-qwen")
    assert isinstance(a.openai_client, openai.AsyncOpenAI) and isinstance(b.openai_client, openai.AsyncOpenAI)
    assert str(a.openai_client.base_url).startswith("https://openrouter.ai/api/v1")
    assert str(b.openai_client.base_url).startswith("http://pod:8000/v1")
    assert a.openai_client.max_retries == 0
    # 같은 백엔드 모델끼리는 클라이언트 · 세마포어 공유
    assert f.get("gemma").openai_client is a.openai_client
    assert f.get("gemma").semaphore is a.semaphore


# ---------------------------------------------------------------- thinking 끄기
@pytest.mark.parametrize(
    "alias, expected_extra",
    [
        ("vllm-qwen", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("or-qwen", {"reasoning": {"enabled": False}}),
        ("gemma", None),
        ("suffix", None),
    ],
)
def test_thinking_off_request(alias, expected_extra):
    mock = MockAsyncOpenAI()
    run(make_factory(mock).get(alias).chat(MSGS, temperature=0.1, max_tokens=64, step="answer", run_key="k"))
    req = mock.requests[0]
    assert req.get("extra_body") == expected_extra
    last_user = req["messages"][-1]["content"]
    assert last_user.endswith("/no_think") == (alias == "suffix")
    assert MSGS[-1]["content"] == "질문입니다"  # 원본 메시지는 바뀌지 않음


def test_strip_think_and_leak_flag():
    assert strip_think("<think>\n\n</think>\n\n정답: B") == ("정답: B", "")
    mock = MockAsyncOpenAI(lambda r: "<think>고민 중</think>정답: C")
    res = run(make_factory(mock).get("vllm-qwen").chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res.text == "정답: C" and res.raw_text.startswith("<think>")
    assert res.thinking_leak is True

    mock2 = MockAsyncOpenAI(lambda r: "<think>\n\n</think>\n정답: C")
    res2 = run(make_factory(mock2).get("vllm-qwen").chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res2.thinking_leak is False


def test_reasoning_field_counts_as_leak():
    mock = MockAsyncOpenAI(lambda r: {"content": "정답: A", "reasoning": "숨은 추론",
                                      "usage": {"prompt_tokens": 5, "completion_tokens": 9, "reasoning_tokens": 4}})
    res = run(make_factory(mock).get("or-qwen").chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res.thinking_leak and res.reasoning_tokens == 4


# ---------------------------------------------------------------- 토큰 수
def test_tokens_from_usage():
    mock = MockAsyncOpenAI(lambda r: {"content": "정답: A", "usage": {"prompt_tokens": 120, "completion_tokens": 7}})
    res = run(make_factory(mock).get("or-qwen").chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert (res.prompt_tokens, res.completion_tokens, res.token_source) == (120, 7, "usage")


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        self.kw = kw
        return list(range(sum(len(m["content"]) for m in messages) + 3))

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))


def test_tokens_from_tokenizer_when_no_usage():
    mock = MockAsyncOpenAI(lambda r: "정답: A", with_usage=False)
    f = make_factory(mock)
    client = f.get("vllm-qwen")
    tok = FakeTokenizer()
    client.token_counter = TokenCounter(tokenizer=tok)
    res = run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res.token_source == "tokenizer"
    assert res.prompt_tokens == len("시스템") + len("질문입니다") + 3
    assert res.completion_tokens == len("정답: A")
    assert tok.kw == {"enable_thinking": False}  # 프롬프트 계산도 thinking 끈 템플릿 기준


def test_tokens_estimate_when_no_tokenizer():
    mock = MockAsyncOpenAI(lambda r: "정답: A", with_usage=False)
    client = make_factory(mock).get("gemma")
    client.token_counter = TokenCounter(tokenizer_name=None)
    res = run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res.token_source == "estimate" and res.prompt_tokens > 0


# ---------------------------------------------------------------- 재시도
def test_retry_then_success_logged(tmp_path):
    log_path = tmp_path / "calls.jsonl"
    mock = MockAsyncOpenAI(fail_times=2)
    client = make_factory(mock, CallLogger(log_path)).get("or-qwen")
    client.sleep = no_sleep
    res = run(client.chat(MSGS, temperature=0.1, max_tokens=8, step="answer", run_key="kcl|q1|or-qwen|S1|N1|r1"))
    assert res.attempts == 3
    calls = read_calls(log_path)
    assert [c["attempt"] for c in calls] == [1, 2, 3]
    assert [c["ok"] for c in calls] == [False, False, True]
    assert calls[0]["error_type"] == "APIConnectionError"


def test_retry_gives_up_after_max(tmp_path):
    mock = MockAsyncOpenAI(fail_times=10)
    logger = CallLogger(None)
    client = make_factory(mock, logger).get("or-qwen")
    client.sleep = no_sleep
    with pytest.raises(openai.APIConnectionError):
        run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert len(mock.requests) == 4  # 첫 시도 + 재시도 3회
    assert len(logger.records) == 4 and not any(r["ok"] for r in logger.records)


def test_empty_response_is_retried_and_logged():
    outs = [None, "정답: A"]
    logger = CallLogger(None)
    client = make_factory(MockAsyncOpenAI(lambda r: outs.pop(0)), logger).get("or-qwen")
    client.sleep = no_sleep
    res = run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert res.text == "정답: A" and res.attempts == 2
    assert [r["ok"] for r in logger.records] == [False, True]
    assert logger.records[0]["error_type"] == "EmptyResponseError" and "502" in logger.records[0]["error"]


def test_retry_backoff_is_exponential():
    delays = []

    async def record(d):
        delays.append(d)

    mock = MockAsyncOpenAI(fail_times=3)
    client = make_factory(mock).get("or-qwen")
    client.retry_base_s = 1.0
    client.sleep = record
    run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert len(delays) == 3
    for d, base in zip(delays, [1, 2, 4]):
        assert base <= d <= base * 1.25


def test_non_retryable_error_not_retried():
    from rag_lift.llm.mock import httpx

    def bad(_):
        resp = httpx.Response(400, request=httpx.Request("POST", "http://mock"))
        raise openai.BadRequestError("bad", response=resp, body=None)

    mock = MockAsyncOpenAI(bad)
    with pytest.raises(openai.BadRequestError):
        run(make_factory(mock).get("or-qwen").chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert len(mock.requests) == 1


# ---------------------------------------------------------------- 로그 형식
def test_call_log_fields(tmp_path):
    log_path = tmp_path / "calls.jsonl"
    mock = MockAsyncOpenAI()
    client = make_factory(mock, CallLogger(log_path)).get("or-qwen")
    run(client.chat(MSGS, temperature=0.0, max_tokens=16, step="planner",
                    run_key="kcl_mcqa|q1|or-qwen|S3|N1|r1", log_extra={"structure": "S3", "noise": "N1"}))
    (rec,) = read_calls(log_path)
    for key in ["run_key", "step", "model", "backend", "prompt_version", "prompt_tokens", "completion_tokens",
                "token_source", "latency_s", "timestamp", "request", "response", "thinking_control", "attempt"]:
        assert key in rec, key
    assert rec["step"] == "planner" and rec["structure"] == "S3"
    assert rec["request"]["temperature"] == 0.0 and rec["request"]["max_tokens"] == 16
    assert "api_key" not in str(rec).lower()


def test_no_api_key_in_log(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-SECRET123")
    logger = CallLogger(tmp_path / "c.jsonl")
    f = LLMFactory(make_config(), logger)
    client = f.get("or-qwen")
    client.openai_client = MockAsyncOpenAI()  # 실제 클라이언트 생성 후 전송만 모의로 교체
    run(client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key="k"))
    assert "SECRET123" not in (tmp_path / "c.jsonl").read_text(encoding="utf-8")


# ---------------------------------------------------------------- 동시 요청
def test_concurrency_limited_by_semaphore():
    mock = MockAsyncOpenAI(delay_s=0.02)

    async def main():
        client = make_factory(mock, concurrency=3).get("or-qwen")
        await asyncio.gather(*[
            client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key=f"k{i}") for i in range(12)
        ])

    run(main())
    assert len(mock.requests) == 12
    assert mock.max_in_flight == 3


def test_default_concurrency_is_8():
    mock = MockAsyncOpenAI(delay_s=0.02)

    async def main():
        client = make_factory(mock).get("or-qwen")
        await asyncio.gather(*[
            client.chat(MSGS, temperature=0, max_tokens=8, step="s", run_key=f"k{i}") for i in range(20)
        ])

    run(main())
    assert mock.max_in_flight == 8


# ---------------------------------------------------------------- thinking 켜기 (4단계 S1-B · S2-B)
@pytest.mark.parametrize("alias,expected", [
    ("or-qwen", {"reasoning": {"enabled": True, "max_tokens": 1500}}),
    ("vllm-qwen", {"chat_template_kwargs": {"enable_thinking": True}}),
    ("suffix", None),
])
def test_thinking_on_request(alias, expected):
    mock = MockAsyncOpenAI()
    client = make_factory(mock).get(alias)
    run(client.chat(MSGS, temperature=0.1, max_tokens=2000, step="s", run_key="k",
                    thinking=True, thinking_budget=1500))
    req = mock.requests[0]
    assert req.get("extra_body") == expected
    assert not req["messages"][-1]["content"].endswith("/no_think")


def test_thinking_on_is_not_a_leak():
    mock = MockAsyncOpenAI(lambda r: {"content": "<think>추론</think>정답: B"})
    logger = CallLogger(None)
    client = make_factory(mock, logger).get("vllm-qwen")
    res = run(client.chat(MSGS, temperature=0.1, max_tokens=2000, step="s", run_key="k", thinking=True))
    assert res.text == "정답: B" and res.thinking_text == "추론"
    assert res.thinking_enabled and not res.thinking_leak
    assert logger.records[0]["thinking_enabled"] is True and logger.records[0]["response_thinking"] == "추론"


def test_thinking_on_rejected_for_models_without_thinking():
    from rag_lift.llm.config import supports_thinking, thinking_request_options

    cfg = make_config()
    assert not supports_thinking(cfg.model("gemma"))
    with pytest.raises(ValueError):
        thinking_request_options(cfg.model("gemma"), enabled=True)
    assert thinking_request_options(cfg.model("gemma")) == {}


@pytest.mark.parametrize("raw,text,thought", [
    ("추론 중</think>정답: C", "정답: C", "추론 중"),              # 템플릿이 <think> 를 넣은 경우
    ("<think>정답: A 인가? 더 보면", "", "정답: A 인가? 더 보면"),   # 출력 상한에서 잘림
    ("<think>a</think>본문<think>b</think>끝", "본문끝", "a\nb"),
])
def test_strip_think_unbalanced(raw, text, thought):
    assert strip_think(raw) == (text, thought)


# ---------------------------------------------------------------- 제공자 고정 (결정 006)
PIN = {"order": ["deepinfra"], "quantizations": ["fp8"], "allow_fallbacks": False}


def test_models_yaml_pins_openrouter_models_to_deepinfra():
    cfg = load_models_config(ROOT / "configs" / "models.yaml")
    for alias in ("qwen3-32b", "qwen3-14b"):
        assert cfg.model(alias).provider == PIN
    assert cfg.model("gemma3-12b").provider == {**PIN, "quantizations": ["bf16"]}
    assert cfg.model("qwen3-4b-vllm").provider is None


def test_provider_sent_in_request_with_thinking_options():
    mock = MockAsyncOpenAI(lambda r: {"content": "정답: A", "provider": "DeepInfra"})
    cfg = make_config(pinned={"backend": "openrouter", "name": "qwen/qwen3-14b",
                              "thinking_control": "openrouter_reasoning", "provider": PIN})
    client = LLMFactory(cfg, CallLogger(None), openai_client_factory=lambda b: mock).get("pinned")
    res = run(client.chat(MSGS, temperature=0.1, max_tokens=64, step="t", run_key="k"))
    extra = mock.requests[0]["extra_body"]
    assert extra["provider"] == PIN
    assert extra["reasoning"] == {"enabled": False}
    assert res.served_provider == "DeepInfra"


def test_no_provider_key_when_not_pinned():
    mock = MockAsyncOpenAI()
    client = make_factory(mock).get("or-qwen")
    res = run(client.chat(MSGS, temperature=0.1, max_tokens=64, step="t", run_key="k"))
    assert "provider" not in mock.requests[0]["extra_body"]
    assert res.served_provider is None


def test_served_provider_and_pin_in_call_log(tmp_path):
    mock = MockAsyncOpenAI(lambda r: {"content": "정답: A", "provider": "DeepInfra"})
    cfg = make_config(pinned={"backend": "openrouter", "name": "qwen/qwen3-14b",
                              "thinking_control": "openrouter_reasoning", "provider": PIN})
    log = tmp_path / "calls.jsonl"
    client = LLMFactory(cfg, CallLogger(log), openai_client_factory=lambda b: mock).get("pinned")
    run(client.chat(MSGS, temperature=0.1, max_tokens=64, step="t", run_key="k"))
    rec = read_calls(log)[0]
    assert rec["served_provider"] == "DeepInfra"
    assert rec["provider_pin"] == PIN


@pytest.mark.parametrize("bad", [{}, {"orders": ["deepinfra"]}, ["deepinfra"]])
def test_invalid_provider_rejected(bad):
    with pytest.raises(ValueError):
        make_config(bad_pin={"backend": "openrouter", "name": "x/y", "provider": bad})


def test_provider_only_for_openrouter_backend():
    with pytest.raises(ValueError):
        make_config(vllm_pin={"backend": "vllm", "name": "Qwen/Qwen3-4B", "thinking_control": "chat_template",
                              "provider": PIN})
