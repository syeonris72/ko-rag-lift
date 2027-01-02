"""S3 확인 실험 채점 (결정 008) → <실행 폴더>/analysis/ (CSV + report.md).

예
  .venv\\Scripts\\python scripts\\score_replay.py outputs\\runs\\s3_replay_kcl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.analysis.replay import analyze_replay  # noqa: E402
from rag_lift.analysis.stats import N_BOOT, SEED  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="S3 확인 실험 채점")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--source", type=Path, default=None, help="원본 실행 폴더 (기본: 같은 위치에서 찾음)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if not (args.run_dir / "results.jsonl").exists():
        sys.exit(f"결과 파일 없음: {args.run_dir / 'results.jsonl'}")
    man = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    source = args.source or args.run_dir.resolve().parent / man["replay"]["source"]
    tables = analyze_replay(args.run_dir, source, n_boot=args.n_boot, seed=args.seed)
    print(f"분석 결과: {args.run_dir / 'analysis' / 'report.md'}")
    print(tables["compare"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
