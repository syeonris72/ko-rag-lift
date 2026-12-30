"""검증 실험 1단계 점검 (결정 012 의 멈추는 기준 · 실측 토큰). 구조 사이의 우열은 계산하지 않음.

멈추는 기준 (데이터마다, 두 모델 평균)
- S1 점수 >= 0.90 → 구조를 비교할 여지가 없음, 본 실행 전에 재논의
- S0 점수 >= S1 점수 - 0.05 → 검색 효과가 거의 없음, 재논의
- 형식 실패(재시도 뒤에도 남은 실패가 있는 실행) > 5% → 프롬프트를 고치고 개발용 문항으로 다시 확인

토큰: 문항 1개 · 구조별 평균 (입력, 출력). S3-RV 는 S3 에서 가져온 앞단계를 빼고 종합 · 검증만 셈
→ scripts/estimate_validation.py 의 TOKENS 를 실측으로 바꿀 때 씀
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from ..scoring.results import MAX_SCORE

S1_CEILING = 0.90
S0_MARGIN = 0.05
FORMAT_LIMIT = 0.05


def format_rates(records: list[dict]) -> dict[str, float]:
    """모델별 형식 실패 비율 (format_unrecovered 가 있는 실행 ÷ 전체)."""
    n, bad = defaultdict(int), defaultdict(int)
    for r in records:
        n[r["model"]] += 1
        bad[r["model"]] += bool(r.get("format_unrecovered"))
    return {m: bad[m] / n[m] for m in sorted(n)}


def level_scores(records: list[dict], scores: dict[str, int]) -> dict[str, dict[str, float | None]]:
    """모델 → {S0, S1} 평균 점수 (0~1). 답 없음 0점. 채점이 하나라도 빠지면 None."""
    out: dict[str, dict[str, float | None]] = defaultdict(dict)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r["structure"] in ("S0", "S1"):
            groups[(r["model"], r["structure"])].append(r)
    for (m, s), rs in sorted(groups.items()):
        vals = [0 if r.get("answer") is None else scores.get(r["run_key"]) for r in rs]
        out[m][s] = None if any(v is None for v in vals) else sum(vals) / len(vals) / MAX_SCORE
    return dict(out)


def token_profile(records: list[dict]) -> dict[str, dict[str, tuple[float, float]]]:
    """모델 → 구조 → (입력, 출력) 문항당 평균. S3-RV 는 새로 부른 단계만 (synth, verify 로 나눔)."""
    acc: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    for r in records:
        if r["structure"] == "S3-RV":
            for name in ("s3_synth", "s3_verify"):
                st = [s for s in r["steps"] if s["step"] == name and not s.get("reused")]
                acc[(r["model"], f"S3-RV {name[3:]}")].append(
                    (sum(s.get("prompt_tokens", 0) for s in st), sum(s.get("completion_tokens", 0) for s in st)))
        else:
            acc[(r["model"], r["structure"])].append((r.get("prompt_tokens", 0), r.get("completion_tokens", 0)))
    out: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for (m, s), v in sorted(acc.items()):
        out[m][s] = (sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v))
    return dict(out)


def wall_hours(records: list[dict]) -> dict[str, float]:
    """모델별 첫 실행 시작 ~ 마지막 실행 끝 (시간). 서버 준비 시간은 빠짐."""
    span: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get("finished_at"):
            end = datetime.fromisoformat(r["finished_at"]).timestamp()
            span[r["model"]] += [end - r.get("elapsed_s", 0), end]
    return {m: (max(v) - min(v)) / 3600 for m, v in sorted(span.items())}


def stop_checks(levels: dict[str, dict[str, float | None]], fmt: dict[str, float]) -> list[str]:
    """멈추는 기준에 걸린 것 (없으면 빈 목록). 채점 전이면 형식 실패만 봄."""
    out = [f"형식 실패 {m} {v:.1%} > {FORMAT_LIMIT:.0%}" for m, v in fmt.items() if v > FORMAT_LIMIT]
    s1 = [v.get("S1") for v in levels.values()]
    s0 = [v.get("S0") for v in levels.values()]
    if s1 and None not in s1 and None not in s0 and s0:
        a1, a0 = sum(s1) / len(s1), sum(s0) / len(s0)
        if a1 >= S1_CEILING:
            out.append(f"S1 평균 {a1:.3f} >= {S1_CEILING}")
        if a0 >= a1 - S0_MARGIN:
            out.append(f"S0 평균 {a0:.3f} 가 S1 평균 {a1:.3f} 의 {S0_MARGIN} 이내")
    return out
