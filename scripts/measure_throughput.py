"""vLLM 서버 처리량 측정 → outputs/throughput/<모델>.json (모델당 약 2~3분).

  # 가짜 서버로 점검 (비용 없음)
  .venv\\Scripts\\python scripts\\measure_throughput.py qwen3-4b-vllm --fake
  # 실제 서버 (.env 의 VLLM_BASE_URL · VLLM_API_KEY, GPU 를 빌린 동안만)
  .venv\\Scripts\\python scripts\\measure_throughput.py qwen3-4b-vllm

동시 요청 8 · 32 · 64 는 같은 GPU 를 쓰므로 차례로 잼. 요청은 T0 모의 실행 기록에서 가져옴 (--calls 로 변경).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import openai  # noqa: E402

from rag_lift.llm import load_models_config  # noqa: E402
from rag_lift.llm.fake_vllm import FakeVLLM  # noqa: E402
from rag_lift.llm.serving import ServerCheckError, check_server  # noqa: E402
from rag_lift.llm.throughput import measure, requests_from_calls  # noqa: E402

FAKE_RATES = {"prefill_tps": 60000, "decode_tps": 3000}


async def run(base_url: str, key: str, bases: list[dict], args) -> list[dict]:
    rows = []
    plan = [("mixed", c) for c in args.concurrency] + [(w, max(args.concurrency)) for w in ("prefill", "decode")]
    async with openai.AsyncOpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=300) as client:
        for workload, c in plan:
            r = await measure(client, bases, workload, c, warmup_s=args.warmup, window_s=args.window)
            rows.append(r)
            print(f"{workload:8} 동시 {c:3}  입력 {r['input_tok_s']:9,.0f} tok/s  출력 {r['output_tok_s']:7,.0f} tok/s  "
                  f"요청 {r['requests']:4} ({r['requests_per_s']:.2f}/s)  TTFT p50 {r['ttft_p50_s']}s  "
                  f"지연 p95 {r['latency_p95_s']}s  오류 {r['errors']}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="vLLM 처리량 측정")
    ap.add_argument("model", help="configs/models.yaml 의 vLLM 모델 별칭")
    ap.add_argument("--calls", default=str(ROOT / "outputs" / "runs" / "pilot_t0-mock" / "calls.jsonl"))
    ap.add_argument("--concurrency", type=int, nargs="+", default=[8, 32, 64])
    ap.add_argument("--warmup", type=float, default=8.0)
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--fake", action="store_true", help="로컬 가짜 서버로 점검")
    args = ap.parse_args()

    cfg = load_models_config(ROOT / "configs" / "models.yaml")
    spec = cfg.model(args.model)
    if spec.backend != "vllm":
        sys.exit(f"{args.model} 은 vLLM 모델이 아님")
    if not Path(args.calls).exists():
        sys.exit(f"요청 기록 없음: {args.calls} → 먼저 run_experiment.py configs/experiments/pilot_t0.yaml (모의 실행)")
    bases = requests_from_calls(args.calls, spec.name)
    if not bases:
        sys.exit(f"{args.calls} 에 {spec.name} 요청이 없음")

    if args.fake:
        ctx = FakeVLLM(spec.name, lambda r: "가" * 300, **FAKE_RATES)
        base_url, key = ctx.base_url, ctx.api_key
    else:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        b = cfg.backends["vllm"]
        ctx, base_url, key = contextlib.nullcontext(), b.resolve_base_url(), b.resolve_api_key()
    with ctx:
        try:
            info = check_server(base_url, key, spec.name)
        except ServerCheckError as e:
            sys.exit(f"vLLM 서버 확인 실패: {e}")
        print(f"서버 {info} · 요청 표본 {len(bases)}개")
        rows = asyncio.run(run(base_url, key, bases, args))

    out = ROOT / "outputs" / "throughput" / f"{args.model}{'-fake' if args.fake else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "name": spec.name, "fake": args.fake, "server": info,
                               "measured_at": datetime.now(timezone.utc).isoformat(), "calls": args.calls,
                               "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
