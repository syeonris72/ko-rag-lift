"""검증 실험 1단계 점검: 멈추는 기준 · 실측 토큰 · 실행 시간 (결정 012). 네트워크 · 비용 없음.

  python scripts/check_stage1.py outputs/runs/validation_dev_koblex outputs/runs/validation_dev_kolongrag

- 구조 사이의 점수 차이(A · B · C · D)는 1단계에서 보지 않으므로 출력하지 않음
- 채점 전이면 형식 실패와 토큰만 보여 줌
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from rag_lift.analysis import stage1 as S  # noqa: E402
from rag_lift.scoring import judge as J  # noqa: E402
from rag_lift.scoring.results import load_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cost = yaml.safe_load((ROOT / "configs" / "t1_cost.yaml").read_text(encoding="utf-8"))
    rate = cost["gpus"]["L40S"] + cost["volume_usd_per_hour"]
    stops, hours, unscored = [], 0.0, []
    for d in map(Path, args.run_dirs):
        records, manifest = load_results(d)
        if not records:
            sys.exit(f"결과 없음: {d}")
        scores = J.load_scores(d)
        fmt, levels = S.format_rates(records), S.level_scores(records, scores)
        wall = S.wall_hours(records)
        hours += sum(wall.values())
        print(f"\n## {d.name} ({manifest.get('mode')}, 실행 {len(records)}건)\n")
        print("| 모델 | 형식 실패 | S0 | S1 | 실행 시간 |\n|---|---|---|---|---|")
        for m in fmt:
            lv = levels.get(m, {})
            show = lambda v: "채점 전" if v is None else f"{v:.3f}"   # noqa: E731
            print(f"| {m} | {fmt[m]:.1%} | {show(lv.get('S0'))} | {show(lv.get('S1'))} | {wall.get(m, 0):.2f}시간 |")
        print("\n| 모델 | 구조 | 입력 토큰 | 출력 토큰 |\n|---|---|---|---|")
        for m, prof in S.token_profile(records).items():
            for s, (tin, tout) in prof.items():
                print(f"| {m} | {s} | {tin:,.0f} | {tout:,.0f} |")
        if any(v is None for lv in levels.values() for v in lv.values()):
            unscored.append(d.name)
        hit = S.stop_checks(levels, fmt)
        stops += [f"{d.name}: {x}" for x in hit]
    print(f"\n실행 시간 합계 {hours:.2f}시간 ≈ ${hours * rate:.2f} (L40S + 볼륨, 서버 준비 · 색인 시간 제외)")
    print("\n멈추는 기준: " + ("걸린 것 없음" if not stops else ""))
    for x in stops:
        print(f"- {x}")
    if unscored:
        print(f"채점 전이라 S0 · S1 기준은 아직 보지 못함: {', '.join(unscored)} (scripts/judge_run.py)")


if __name__ == "__main__":
    main()
