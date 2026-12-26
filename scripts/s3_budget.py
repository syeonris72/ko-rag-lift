"""결정 007: 스모크 결과에서 모델별 S3 평균 출력 → 실험 설정 budget_output 값.

예
  .venv\\Scripts\\python scripts\\s3_budget.py outputs\\runs\\smoke_kcl
  .venv\\Scripts\\python scripts\\s3_budget.py outputs\\runs\\smoke_kcl --noise N1

출력된 budget_output 블록을 configs/experiments/pilot1_kcl.yaml 에 붙여 넣음 (thinking 을 켤 수 있는 모델만).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.analysis.budget import budget_output_from_s3, s3_mean_output  # noqa: E402
from rag_lift.llm import load_models_config  # noqa: E402
from rag_lift.llm.config import supports_thinking  # noqa: E402
from rag_lift.runner import read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="모델별 S3 평균 출력 → S1-B · S2-B 출력 상한")
    ap.add_argument("run_dir")
    ap.add_argument("--noise", default=None, help="이 잡음 조건만 (기본: 전부)")
    ap.add_argument("--models-config", default=str(ROOT / "configs" / "models.yaml"))
    ap.add_argument("--round-to", type=int, default=10)
    args = ap.parse_args()

    path = Path(args.run_dir) / "results.jsonl"
    if not path.exists():
        sys.exit(f"결과 파일 없음: {path}")
    stats = s3_mean_output(read_jsonl(path), noise=args.noise)
    if not stats:
        sys.exit("S3 결과가 없음")
    cfg = load_models_config(args.models_config)
    thinking = [m for m in stats if m in cfg.models and supports_thinking(cfg.model(m))]
    for m, s in stats.items():
        note = "" if m in thinking else "  (thinking 없음 → S1-B · S2-B 안 돌림)"
        print(f"{m}: S3 평균 출력 {s['mean']:.1f} 토큰, 실행 {s['n']}건{note}")
    vals = budget_output_from_s3(stats, thinking, round_to=args.round_to)
    print("\nbudget_output:")
    for m, v in vals.items():
        print(f"  {m}: {v}")


if __name__ == "__main__":
    main()
