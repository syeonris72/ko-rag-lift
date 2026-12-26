"""S3 확인 실험 (결정 008): 복원 · 근거 유지 · 실행 · 채점 (모의 모델, API 호출 없음)."""
import asyncio
import json
from dataclasses import replace

import pytest

from rag_lift.analysis.replay import analyze_replay, compare, to_scores
from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, read_calls
from rag_lift.runner import ManifestMismatch, PromptAwareResponder, parse_experiment_config, read_jsonl
from rag_lift.runner.replay import ReplayRunner, load_replay_config
from rag_lift.structures.replay import REPLAY_STRUCTURE, ReplaySourceError, keep_evidence, restore

from test_runner import CFG_RAW, MODELS, PROMPTS, ROOT, make_items, make_runner

SRC_CFG = parse_experiment_config({**CFG_RAW, "conditions": {"S1": ["N0", "N1"], "S3": ["N0", "N1"]}})
REP_CFG = replace(SRC_CFG, name="rep", conditions={"S3": ["N0", "N1"]})


@pytest.fixture
def source(tmp_path):
    """모의 모델로 만든 원본 실행 폴더 + 조각 본문."""
    runner, _, out = make_runner(tmp_path, cfg=SRC_CFG, out="src")
    asyncio.run(runner.run())
    texts = {p: f"판례 {p[1:].replace('_', '-')} 본문"
             for r in read_jsonl(out / "results.jsonl") for s in r["searches"] for p in s["pids"]}
    return out, texts


def make_replay(tmp_path, source, *, responder=None, out="rep", mode="mock", cfg=REP_CFG, **kw):
    src, texts = source
    mock = MockAsyncOpenAI(responder or PromptAwareResponder(PROMPTS))
    factory = LLMFactory(MODELS, CallLogger(tmp_path / out / "calls.jsonl"), openai_client_factory=lambda b: mock)
    return ReplayRunner(cfg, make_items(), factory, PROMPTS, tmp_path / out, source_dir=src, texts=texts,
                        mode=mode, **kw)


def s3_rec(rounds, shown, drafts=("초안 하나 [1]", "초안 둘 [2]")):
    return {
        "structure": "S3", "qid": "q", "searches": [
            {"query": f"하위 {i}", "pids": p, "roles": ["retrieved"] * len(p)} for i, p in enumerate(rounds, 1)],
        "steps": [{"step": f"s3_draft{i}", "text": d} for i, d in enumerate(drafts, 1)] + [
            {"step": "s3_final", "synth": "A", "final": "B", "chosen_drafts": [2], "evidence_shown": shown}],
    }


# ------------------------------------------------------------------ 복원 · 근거 유지
def test_restore_keeps_numbers_and_chosen_draft():
    st = restore(s3_rec([["a", "b"], ["b", "c"]], [2, 3]), {k: k * 10 for k in "abc"})
    assert st.pool.number == {"a": 1, "b": 2, "c": 3}          # 중복 조각은 처음 번호 유지
    assert [h.pid for h in st.shown] == ["b", "c"]
    assert st.drafts_text == "[초안 2] 하위 질문: 하위 2\n초안 둘 [2]"
    assert (st.synth, st.final) == ("A", "B")


def test_restore_uses_retried_draft_and_rejects_bad_source():
    rec = s3_rec([["a"], ["b"]], [1])
    rec["steps"].insert(1, {"step": "s3_draft1", "text": " 다시 쓴 초안 \n"})
    assert restore(rec, {"a": "x", "b": "y"}).drafts[0] == "다시 쓴 초안"
    with pytest.raises(ReplaySourceError, match="인덱스에 없는"):
        restore(rec, {"a": "x"})
    with pytest.raises(ReplaySourceError, match="S3 기록이 아님"):
        restore({**rec, "structure": "S2"}, {"a": "x", "b": "y"})


def test_keep_evidence_round_robin_within_cap():
    texts = {k: "x" * 10 for k in "abcdef"}
    st = restore(s3_rec([["a", "b", "c"], ["d", "e", "f"]], [3]), texts)    # 선택된 것은 c
    # c 를 먼저 넣고 a(1질문 1위) → d(2질문 1위) → b 순서, 보여 줄 때는 번호 순
    assert [h.pid for h in keep_evidence(st, 40)] == ["a", "b", "c", "d"]
    assert [h.pid for h in keep_evidence(st, 1000)] == list("abcdef")


def test_keep_evidence_never_drops_selected_and_skips_oversize():
    texts = {"a": "x" * 50, "b": "x" * 5, "c": "x" * 30, "d": "x" * 5}
    st = restore(s3_rec([["a", "b"], ["d", "c"]], [4]), texts)
    assert [h.pid for h in keep_evidence(st, 40)] == ["b", "d", "c"]        # a 는 넘쳐서 건너뜀
    assert [h.pid for h in keep_evidence(st, 10)] == ["c"]                  # 선택분만으로 넘어도 남김


# ------------------------------------------------------------------ 실행
def test_replay_calls_only_synth_and_verify(tmp_path, source):
    runner = make_replay(tmp_path, source)
    assert runner.check_restore() == {"checked": 12, "same": 12, "no_log": 0}
    res = asyncio.run(runner.run())
    assert (res.ok, res.errors) == (12, 0)                                   # 2 모델 × 2 잡음 × 3 문항
    calls = read_calls(tmp_path / "rep" / "calls.jsonl")
    assert sorted(c["step"] for c in calls) == ["s3_synth"] * 12 + ["s3_verify"] * 12
    recs = read_jsonl(tmp_path / "rep" / "results.jsonl")
    assert {r["structure"] for r in recs} == {REPLAY_STRUCTURE}
    assert all(r["n_calls"] == 2 and len(r["searches"][0]["pids"]) == 6 for r in recs)
    # 이어서 실행: 남은 것이 없음
    assert asyncio.run(make_replay(tmp_path, source).run()).attempted == 0


def test_same_evidence_reproduces_original_request(tmp_path, source):
    """근거를 더하지 않으면 (상한 0) 종합 요청이 원본과 완전히 같음 → 달라지는 것은 근거뿐."""
    asyncio.run(make_replay(tmp_path, source, keep_max_chars=0).run())

    def synth(path):
        return {(c["qid"], c["model"], c["noise"]): (c["request"]["messages"], c["request"]["temperature"],
                                                     c["request"]["max_tokens"])
                for c in read_calls(path) if c["step"] == "s3_synth"}
    assert synth(tmp_path / "rep" / "calls.jsonl") == synth(source[0] / "calls.jsonl")


def test_verifier_change_and_format_retry(tmp_path, source):
    base = PromptAwareResponder(PROMPTS)
    seen = []

    def responder(req):
        step = base.step_of(str(req["messages"][-1]["content"]))
        seen.append(step)
        if step == "s3_synth":
            return "답을 정하지 못함"            # 형식 실패 → 재시도
        if step == "format_retry":
            return "정답: A"
        return json.dumps({"verdict": "수정", "answer": "C", "reason": "r"}, ensure_ascii=False)

    asyncio.run(make_replay(tmp_path, source, responder=responder).run(max_runs=1))
    rec = read_jsonl(tmp_path / "rep" / "results.jsonl")[0]
    f = rec["steps"][-1]
    assert seen == ["s3_synth", "format_retry", "s3_verify"]
    assert (f["synth"], f["final"], rec["answer"]) == ("A", "C", "C")
    assert rec["format_failures"] == ["s3_synth"] and rec["format_unrecovered"] == []


def test_source_guards(tmp_path, source):
    src, texts = source
    with pytest.raises(ReplaySourceError, match="mode"):                     # 모의 원본으로 실제 실행 금지
        make_replay(tmp_path, source, mode="live").check_source()
    with pytest.raises(ValueError, match="같음"):
        make_replay(tmp_path, source, out="src")
    asyncio.run(make_replay(tmp_path, source).run(max_runs=1))
    with pytest.raises(ManifestMismatch, match="replay"):                    # 다른 상한을 같은 폴더에 섞지 않음
        asyncio.run(make_replay(tmp_path, source, keep_max_chars=1).run())
    lines = (src / "results.jsonl").read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not ('"S3"' in ln and '"kcl_mcqa_0002"' in ln)]
    (src / "results.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    with pytest.raises(ReplaySourceError, match="4건"):
        make_replay(tmp_path, source, out="rep2").check_source()


# ------------------------------------------------------------------ 채점
def _rec(structure, noise, qid, answer, synth=None):
    r = {"model": "m", "noise": noise, "qid": qid, "rep": 1, "structure": structure, "gold_answer": "A",
         "answer": answer, "prompt_tokens": 1, "completion_tokens": 1, "format_unrecovered": [], "steps": []}
    if structure != "S1":
        r["steps"] = [{"step": "s3_final", "synth": synth, "final": answer, "evidence_shown": [1]}]
    return r


def test_scores_map_variants_and_average_over_noise():
    src, rep = [], []
    for n in ("N0", "N1"):
        for q in ("q1", "q2"):
            src += [_rec("S1", n, q, "A"), _rec("S3", n, q, "B", synth="A" if q == "q1" else None)]
            rep.append(_rec(REPLAY_STRUCTURE, n, q, "B" if n == "N0" else "A", synth="A"))
    df = to_scores(src, rep)
    assert df[["S1", "A", "B", "C", "D"]].sum().to_dict() == {"S1": 4, "A": 0, "B": 2, "C": 4, "D": 2}
    c = compare(df, n_boot=200).set_index(["noise", "pair"])["diff"]
    assert c["N0", "C-B"] == 0.5 and c["평균", "C-B"] == 0.5
    assert c["N0", "C-D"] == 1.0 and c["N1", "C-D"] == 0.0 and c["평균", "C-D"] == 0.5
    # 한 조건이 덜 끝난 문항은 평균에서 뺌
    part = compare(to_scores(src, rep[:-1]), n_boot=200)
    assert set(part[part.noise == "평균"]["n_items"]) == {1}


def test_analyze_end_to_end_marks_mock(tmp_path, source):
    asyncio.run(make_replay(tmp_path, source).run())
    t = analyze_replay(tmp_path / "rep", source[0], n_boot=100)
    assert t["accuracy"]["n_items"].tolist() == [3] * 4
    report = (tmp_path / "rep" / "analysis" / "report.md").read_text(encoding="utf-8")
    assert "모의 모델 결과" in report and "12 / 계획 12건" in report and "미완료" not in report


def test_repo_replay_config_matches_pilot():
    from rag_lift.runner import load_experiment_config
    cfg, rcfg = load_replay_config(ROOT / "configs/experiments/s3_replay_kcl.yaml")
    pilot = load_experiment_config(ROOT / "configs/experiments/pilot1_kcl.yaml")
    assert cfg.models == pilot.models and cfg.prompt_version == pilot.prompt_version and cfg.items == pilot.items
    assert rcfg.keep_max_chars == pilot.noise.max_chars and rcfg.source.endswith(pilot.name)
