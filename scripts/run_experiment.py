"""5단계: 실험 실행 (설정 파일 → outputs/runs/<이름>/results.jsonl).

기본은 모의 모델 (API 호출 · 비용 없음). 실제 API 는 --live 를 줘야 하고, 실행 전에 계획을 보여 주고 확인을 받음.

예
  # 계획만 보기 (모델 호출 없음)
  .venv\\Scripts\\python scripts\\run_experiment.py configs\\experiments\\smoke_kcl.yaml --plan-only
  # 모의 모델로 끝까지 돌려 보기 (실제 검색 인덱스 사용) → outputs/runs/smoke_kcl-mock/
  .venv\\Scripts\\python scripts\\run_experiment.py configs\\experiments\\smoke_kcl.yaml
  # 실제 API (비용 발생) → outputs/runs/smoke_kcl/
  .venv\\Scripts\\python scripts\\run_experiment.py configs\\experiments\\smoke_kcl.yaml --live --models qwen3-32b
  # 중단 · 오류 뒤에는 같은 명령을 다시 실행하면 남은 것만 돌림
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rag_lift.data.kcl import active_items, read_jsonl  # noqa: E402
from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, load_models_config  # noqa: E402
from rag_lift.runner import (  # noqa: E402
    CALLS, ExperimentRunner, PromptAwareResponder, RunAborted, load_experiment_config,
)
from rag_lift.runner.replay import load_texts  # noqa: E402
from rag_lift.structures import PromptSet  # noqa: E402
from rag_lift.structures.base import StepLimits  # noqa: E402


def build_context_builder(cfg, device: str):
    from rag_lift.retrieval.index import EMBED_MODEL, RERANK_MODEL, CEReranker, DenseIndex, Retriever, STEncoder
    from rag_lift.retrieval.noise import ContextBuilder

    index = DenseIndex.load(ROOT / cfg.index_dir)
    reranker = CEReranker(RERANK_MODEL, device=device) if cfg.reranker else None
    return ContextBuilder(Retriever(index, STEncoder(EMBED_MODEL, device=device), reranker), cfg.noise)


def check_vllm_servers(models_cfg, aliases: list[str]) -> None:
    """vLLM 모델이면 서버가 그 모델을 띄웠는지 · 문맥 길이 · 인증을 실행 전에 확인 (생성 호출 없음)."""
    from rag_lift.llm.serving import ServerCheckError, check_server

    vllm = [a for a in aliases if models_cfg.model(a).backend == "vllm"]
    if len(vllm) > 1:
        sys.exit(f"vLLM 서버는 한 번에 모델 하나만 띄움 → --models 로 하나만 고를 것: {vllm}")
    for a in vllm:
        b = models_cfg.backend_of(a)
        try:
            info = check_server(b.resolve_base_url(), b.resolve_api_key(), models_cfg.model(a).name)
        except ServerCheckError as e:
            sys.exit(f"vLLM 서버 확인 실패: {e}")
        print(f"vLLM 서버 확인: {info}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ko-rag-lift 실험 실행기")
    ap.add_argument("config", help="configs/experiments/*.yaml")
    ap.add_argument("--live", action="store_true", help="실제 API 호출 (비용 발생). 없으면 모의 모델")
    ap.add_argument("--yes", action="store_true", help="--live 확인 질문 건너뜀")
    ap.add_argument("--models", nargs="+", help="설정의 모델 중 일부만 (예: --models qwen3-32b)")
    ap.add_argument("--max-runs", type=int, default=None, help="이번 실행에서 최대 n건만 (나눠 돌리기)")
    ap.add_argument("--plan-only", action="store_true", help="실행 목록만 출력")
    ap.add_argument("--name", default=None, help="출력 폴더 이름 (기본: 설정 name, 모의 모델이면 뒤에 -mock)")
    ap.add_argument("--mock-accuracy", type=float, default=None, help="모의 모델이 정답을 고를 비율 (채점 경로 점검용)")
    ap.add_argument("--device", default="cpu", help="검색 임베딩 장치")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if args.models:
        unknown = set(args.models) - set(cfg.models)
        if unknown:
            sys.exit(f"설정에 없는 모델: {sorted(unknown)} (설정: {cfg.models})")
        cfg = replace(cfg, models=[m for m in cfg.models if m in args.models])
    mode = "live" if args.live else "mock"
    name = args.name or (cfg.name if mode == "live" else f"{cfg.name}-mock")
    out_dir = ROOT / "outputs" / "runs" / name

    prompts = PromptSet.load(cfg.prompt_version)
    if mode == "mock" and prompts.frozen_manifest() is None:
        print(f"주의: 프롬프트 {prompts.version} 은 아직 고정 전 (모의 실행만 가능, scripts/freeze_prompts.py)")
    else:
        prompts.check_frozen()
    items = cfg.items.apply(active_items(read_jsonl(ROOT / cfg.items_path)))
    models_cfg = load_models_config(ROOT / cfg.models_config)

    if mode == "live":
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        factory = LLMFactory(models_cfg, CallLogger(out_dir / CALLS), prompt_version=prompts.version,
                             concurrency=cfg.concurrency)
    else:
        # 하위 질문 3개(상한)로 돌려 토큰 추정이 낮게 나오지 않게 함
        answer_type = items[0].get("answer_type", "mcqa") if items else "mcqa"
        gold = {it["question"]: it["gold_answer"] for it in items}
        mock = MockAsyncOpenAI(PromptAwareResponder(prompts, gold_by_question=gold, accuracy=args.mock_accuracy,
                                                    answer_type=answer_type, n_subs=3))
        factory = LLMFactory(models_cfg, CallLogger(out_dir / CALLS), prompt_version=prompts.version,
                             concurrency=cfg.concurrency, openai_client_factory=lambda backend: mock)

    builder = None if args.plan_only else build_context_builder(cfg, args.device)
    runner = ExperimentRunner(cfg, items, factory, builder, prompts, out_dir, mode=mode, repo_root=ROOT,
                              limits=replace(StepLimits(), **cfg.step_limits),
                              texts=load_texts(ROOT / cfg.index_dir) if cfg.s3r_reuse else None)
    plan = runner.plan()
    done = runner.done_keys() if out_dir.exists() else set()
    pending = [r for r in plan.runs if r.run_key not in done]
    summary = plan.summary()
    print(f"[{mode}] {cfg.name} → {out_dir}")
    print(f"문항 {len(items)}개 · 모델 {cfg.models} · 반복 {cfg.reps}")
    print(f"실행 {summary['n_runs']}건 (완료 {len(plan.runs) - len(pending)} · 남음 {len(pending)})"
          + (f", 이번에 최대 {args.max_runs}건" if args.max_runs else ""))
    print(json.dumps(summary["by_model"], ensure_ascii=False))
    for s in summary["skipped"]:
        print(f"  제외: {s['model']} {s['structure']} ({s['reason']})")
    if args.plan_only:
        return
    if mode == "live":
        for m in cfg.models:   # 키 · base_url 이 없으면 여기서 바로 멈춤 (호출 없음)
            factory.get(m)
        check_vllm_servers(models_cfg, cfg.models)
    if mode == "live" and not args.yes:
        if input("실제 API 를 호출합니다 (비용 발생). 계속할까요? [y/N] ").strip().lower() != "y":
            print("취소함")
            return

    total = len(pending) if args.max_runs is None else min(len(pending), args.max_runs)
    step = max(1, total // 50)

    def progress(s):
        n = s.ok + s.errors
        if n % step == 0 or n == total:
            print(f"  {n}/{total} (성공 {s.ok} · 오류 {s.errors})", flush=True)

    try:
        res = asyncio.run(runner.run(max_runs=args.max_runs, on_progress=progress))
    except RunAborted as e:
        print(f"중단: {e}\n오류 내용: {out_dir / 'errors.jsonl'}")
        sys.exit(2)
    print(f"끝: 성공 {res.ok} · 오류 {res.errors} · {res.elapsed_s:.0f}초")
    if res.waiting:
        print(f"S3 기록이 없어 돌리지 않은 S3-R · S3-RV {res.waiting}건 → 같은 명령을 다시 실행하면 S3 부터 이어서 돌림")
    free = items and items[0].get("answer_type") == "free"
    print(f"채점: python scripts/{'judge_run.py prepare' if free else 'score_run.py'} {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
