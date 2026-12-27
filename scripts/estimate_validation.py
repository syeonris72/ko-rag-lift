"""검증 실험(결정 012 제안) 비용 추정. 네트워크 · 비용 없음.

  python scripts/estimate_validation.py

- 처리량 · 시간당 가격 · 여유 배수는 configs/t1_cost.yaml 을 그대로 사용
- 문항당 토큰은 2차 파일럿(서술형, N1) 실측. S3-R 종합과 검증은 S3 앞단계를 재사용할 때의 추가 호출
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Qwen3 4B", "Qwen3 8B", "Qwen3 14B", "Gemma 3 4B", "Gemma 3 12B"]
# (입력, 출력): S0, S1, S3(A · B), C 종합, D 검증
TOKENS = {
    "qwen": [(767, 214), (6675, 231), (22284, 872), (8865, 306), (5000, 200)],
    "gemma": [(661, 211), (6088, 255), (20593, 1037), (8144, 250), (4800, 200)],
}
CONDITIONS = 6                      # 채점 대상: S0, S1, A, B, C, D
JUDGE_USD_PER_ANSWER = 0.51 / 1809  # 2차 파일럿 채점 (스모크 포함, 토큰 기준, 배치 가격)
JUDGE_MARGIN = (1.0, 1.3)
INDEX_HOURS = (0.5, 1.0)            # KoBLEX 조문 23만 건 임베딩. 실측 전 가정
STAGES = {"개발 60문항 × 2모델": (60, ["Qwen3 14B", "Gemma 3 12B"], True),
          "본 실행 416문항 × 5모델": (416, MODELS, False)}


def gpu_hours(cfg: dict, name: str, items: int, side: int) -> float:
    m = cfg["models"][name]
    tin, tout = m["tps"][side]
    tok = TOKENS["qwen" if name.startswith("Qwen") else "gemma"]
    run = (sum(t[0] for t in tok) / tin + sum(t[1] for t in tok) / tout) * items / 3600
    return run * cfg["run_factor"][side] + cfg["setup_hours"][side]


def estimate(cfg: dict) -> list[tuple]:
    rate = cfg["gpus"]["L40S"] + cfg["volume_usd_per_hour"]
    rows = []
    for title, (items, models, index) in STAGES.items():
        h = [sum(gpu_hours(cfg, m, items, k) for m in models) + (INDEX_HOURS[k] if index else 0) for k in (0, 1)]
        n = items * len(models) * CONDITIONS
        rows.append((title, n, h, [x * rate for x in h], [n * JUDGE_USD_PER_ANSWER * x for x in JUDGE_MARGIN]))
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / "t1_cost.yaml").read_text(encoding="utf-8"))
    rows = estimate(cfg)
    print("| 단계 | 채점할 답변 | GPU 시간 | GPU | 채점 | 합계 |\n|---|---|---|---|---|---|")
    total = [0.0, 0.0]
    for title, n, h, g, j in rows:
        total = [total[k] + g[k] + j[k] for k in (0, 1)]
        print(f"| {title} | {n:,} | {h[0]:.1f}~{h[1]:.1f} | ${g[0]:.1f}~{g[1]:.1f} | ${j[0]:.1f}~{j[1]:.1f} | ${g[0]+j[0]:.1f}~{g[1]+j[1]:.1f} |")
    print(f"| **합계** | {sum(r[1] for r in rows):,} | | ${sum(r[3][0] for r in rows):.1f}~{sum(r[3][1] for r in rows):.1f} "
          f"| ${sum(r[4][0] for r in rows):.1f}~{sum(r[4][1] for r in rows):.1f} | **${total[0]:.1f}~{total[1]:.1f}** |")


if __name__ == "__main__":
    main()
