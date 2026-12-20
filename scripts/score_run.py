"""5단계: 실행 결과 채점 · 분석 → <실행 폴더>/analysis/ (CSV + report.md).

예
  .venv\\Scripts\\python scripts\\score_run.py outputs\\runs\\smoke_kcl
  .venv\\Scripts\\python scripts\\score_run.py outputs\\runs\\pilot1_kcl --n-boot 10000 --seed 20261213
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.analysis import N_BOOT, SEED, analyze_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="ko-rag-lift 채점 · lift 분석")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="기본: <run_dir>/analysis")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not (run_dir / "results.jsonl").exists():
        sys.exit(f"결과 파일 없음: {run_dir / 'results.jsonl'}")
    tables = analyze_run(run_dir, args.out, n_boot=args.n_boot, seed=args.seed)
    out = Path(args.out) if args.out else run_dir / "analysis"
    print(f"분석 결과: {out / 'report.md'}")
    lf = tables["lift"]
    if not lf.empty:
        cols = ["model", "structure", "noise", "n_items", "acc_s1", "acc", "lift", "ci_lo", "ci_hi", "sign"]
        print(lf[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
