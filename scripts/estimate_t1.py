"""본 실험 T1 비용 추정 (네트워크 · 비용 없음).

  python scripts/estimate_t1.py

- 가정과 실측값: configs/t1_cost.yaml
- "재사용": S3-R 이 S3 의 계획 · 검색 · 초안 · 선택 결과를 그대로 받아 종합만 새로 호출 (결정 008 방식)
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def hours(cfg: dict, model: dict, *, side: int, structures: list[str], reuse: bool) -> float:
    """side 0 = 낮은 쪽, 1 = 높은 쪽. 실행 + 기동 + 처리량 측정 시간."""
    tin, tout = model["tps"][side]
    p = c = 0
    for s in structures:
        t = cfg["s3r_synth_only"] if s == "S3-R" and reuse else None
        i, o = t[model["tokens"]] if t else cfg["tokens"][model["tokens"]][s]
        p, c = p + i * cfg["items"], c + o * cfg["items"]
    run = (p / tin + c / tout) / 3600 * cfg["run_factor"][side]
    return run + cfg["setup_hours"][side] + cfg["measure_hours"][side]


def estimate(cfg: dict, structures: list[str], reuse: bool = False) -> list[tuple]:
    rows = []
    for name, m in cfg["models"].items():
        h = [hours(cfg, m, side=k, structures=structures, reuse=reuse) for k in (0, 1)]
        rate = cfg["gpus"][m["gpu"]] + cfg["volume_usd_per_hour"]
        rows.append((name, m["gpu"], m["measured"], h, [x * rate for x in h]))
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / "t1_cost.yaml").read_text(encoding="utf-8"))
    base = ["S0", "S1", "S2", "S3"]
    for title, st, reuse in (("S3-R 따로 실행", base + ["S3-R"], False),
                             ("S3-R 은 S3 앞단계 재사용", base + ["S3-R"], True),
                             ("S3-R 제외", base, False)):
        rows = estimate(cfg, st, reuse)
        n = len(rows) * len(st) * cfg["items"]
        print(f"\n## {title} ({n:,}건)\n| 모델 | GPU | 속도 | 시간 | 비용 |\n|---|---|---|---|---|")
        for name, gpu, measured, h, usd in rows:
            print(f"| {name} | {gpu} | {'실측' if measured else '추정'} | {h[0]:.1f}~{h[1]:.1f} | ${usd[0]:.2f}~{usd[1]:.2f} |")
        print(f"| 합계 | | | {sum(r[3][0] for r in rows):.1f}~{sum(r[3][1] for r in rows):.1f} | "
              f"**${sum(r[4][0] for r in rows):.1f}~{sum(r[4][1] for r in rows):.1f}** |")


if __name__ == "__main__":
    main()
