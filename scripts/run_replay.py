"""S3 확인 실험 (결정 008): 저장된 S3 기록으로 종합 · 검증만 다시 실행.

기본은 모의 모델 (API 호출 · 비용 없음). 시작 전에 원본 요청 복원을 전부 대조하고, 하나라도 다르면 멈춤.

예
  .venv\\Scripts\\python scripts\\run_replay.py configs\\experiments\\s3_replay_kcl.yaml --check-only
  .venv\\Scripts\\python scripts\\run_replay.py configs\\experiments\\s3_replay_kcl.yaml
  .venv\\Scripts\\python scripts\\run_replay.py configs\\experiments\\s3_replay_kcl.yaml --live --models gemma3-12b
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.data.kcl import active_items, read_jsonl  # noqa: E402
from rag_lift.llm import CallLogger, LLMFactory, MockAsyncOpenAI, load_models_config  # noqa: E402
from rag_lift.runner import CALLS, PromptAwareResponder, RunAborted  # noqa: E402
from rag_lift.runner.replay import ReplayRunner, load_replay_config, load_texts  # noqa: E402
from rag_lift.structures import PromptSet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="S3 확인 실험 실행기")
    ap.add_argument("config", help="configs/experiments/s3_replay_*.yaml")
    ap.add_argument("--live", action="store_true", help="실제 API 호출 (비용 발생). 없으면 모의 모델")
    ap.add_argument("--yes", action="store_true", help="--live 확인 질문 건너뜀")
    ap.add_argument("--models", nargs="+", help="설정의 모델 중 일부만")
    ap.add_argument("--max-runs", type=int, default=None, help="이번 실행에서 최대 n건만")
    ap.add_argument("--check-only", action="store_true", help="원본 복원 대조만 하고 끝냄")
    ap.add_argument("--name", default=None, help="출력 폴더 이름 (기본: 설정 name, 모의 모델이면 뒤에 -mock)")
    ap.add_argument("--work-dir", type=Path, default=ROOT, help="data · outputs · .env 가 있는 폴더 (worktree 용)")
    args = ap.parse_args()

    cfg, rcfg = load_replay_config(args.config)
    if args.models:
        unknown = set(args.models) - set(cfg.models)
        if unknown:
            sys.exit(f"설정에 없는 모델: {sorted(unknown)} (설정: {cfg.models})")
        cfg = replace(cfg, models=[m for m in cfg.models if m in args.models])
    mode = "live" if args.live else "mock"
    work = args.work_dir.resolve()
    out_dir = work / "outputs" / "runs" / (args.name or (cfg.name if args.live else f"{cfg.name}-mock"))

    prompts = PromptSet.load(cfg.prompt_version)
    items = cfg.items.apply(active_items(read_jsonl(work / cfg.items_path)))
    models_cfg = load_models_config(ROOT / cfg.models_config)
    kw = {}
    if args.live:
        from dotenv import load_dotenv

        load_dotenv(work / ".env")
    else:
        mock = MockAsyncOpenAI(PromptAwareResponder(prompts))
        kw["openai_client_factory"] = lambda backend: mock
    factory = LLMFactory(models_cfg, CallLogger(out_dir / CALLS), prompt_version=prompts.version, **kw)
    runner = ReplayRunner(cfg, items, factory, prompts, out_dir, source_dir=work / rcfg.source,
                          texts=load_texts(work / cfg.index_dir), keep_max_chars=rcfg.keep_max_chars,
                          mode=mode, repo_root=ROOT)

    plan = runner.plan()
    done = runner.done_keys()
    n_left = sum(r.run_key not in done for r in plan.runs)
    print(f"[{mode}] {cfg.name} → {out_dir}")
    print(f"문항 {len(items)}개 · 모델 {cfg.models} · 실행 {len(plan.runs)}건 (남음 {n_left}, 1건 = 종합 1회 + 검증 1회)")
    runner.check_source()
    chk = runner.check_restore()
    print(f"원본 요청 복원: 대조 {chk['checked']}건 · 일치 {chk['same']}건 · 로그 없음 {chk['no_log']}건")
    if chk["same"] != len(plan.runs):
        sys.exit("원본 요청을 그대로 복원하지 못해 중단 (모델 호출 없음)")
    if args.check_only:
        return
    if args.live:
        for m in cfg.models:   # 키가 없으면 여기서 멈춤 (호출 없음)
            factory.get(m)
        if not args.yes and input("실제 API 를 호출합니다 (비용 발생). 계속할까요? [y/N] ").strip().lower() != "y":
            print("취소함")
            return

    total = n_left if args.max_runs is None else min(n_left, args.max_runs)
    step = max(1, total // 20)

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
    print(f"채점: python scripts/score_replay.py {out_dir}")


if __name__ == "__main__":
    main()
