"""서술형 채점 (결정 009): 채점 모델이 확인 항목별로 판정하고, 코드가 0 · 1 · 2점을 계산.

- 확인 항목은 문항마다 미리 정해 둠 (configs/allganize_checklist.yaml) → 모든 답변을 같은 항목으로 채점
- 점수: 항목 전부 맞음 2 / 절반 이상 1 / 절반 미만 0
- 채점 모델에는 질문 · 확인 항목 · 최종 답변만 줌. 모델 · 구조 이름과 과정 기록은 주지 않음
- 답이 없는 실행(answer=None)은 보내지 않고 0점 (results._correct)
- S3 · S3-RV 는 검증 전 답(s3_final.synth)도 따로 채점 (결정 012 의 B · C). 열쇠는 run_key + "|synth"
  검증 뒤 답과 같으면 보내지 않음 (같은 답이므로 최종 답 점수를 씀, synth_score)
- 파일 (<실행 폴더>/judge/)
    requests_NN.jsonl  Batch API 입력. custom_id 는 run_key 해시 (모델 · 구조가 드러나지 않음)
    batches.json       제출한 배치 ID
    raw_NN.jsonl       응답 원문
    scores.jsonl       run_key · score · verdicts · answer_sha1 (답이 바뀌면 그 점수는 쓰지 않음)
    review.csv         사람 검수 표본 (모델 · 구조 가림), review_key.csv 는 대조용
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import yaml

from .results import MAX_SCORE, is_free, load_results

SCORES = "scores.jsonl"
MAX_TOKENS = 1000
VERDICTS = ("맞음", "틀림", "없음")
SCHEMA = {
    "name": "judgement", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False, "required": ["items"],
        "properties": {"items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["no", "found", "verdict"],
            "properties": {"no": {"type": "integer"},
                           "found": {"type": "string", "description": "답변에서 판단한 부분. 없으면 빈 문자열"},
                           "verdict": {"type": "string", "enum": list(VERDICTS)}},
        }}},
    },
}


def load_checklist(path: str | Path, dataset: str) -> dict[str, list[str]]:
    """qid → 확인 항목."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {f"{dataset}_{k}": [str(x) for x in v] for k, v in raw.items()}


def checklist_hash(path: str | Path) -> str:
    """줄바꿈(CRLF · LF) 차이는 무시."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def check_checklist_frozen(path: str | Path) -> None:
    """<이름>.sha256 과 다르면 오류. 채점 제출 전에 부름."""
    frozen = Path(path).with_suffix(".sha256")
    if not frozen.exists() or frozen.read_text(encoding="utf-8").strip() != checklist_hash(path):
        raise RuntimeError(f"확인 항목이 고정본과 다르거나 고정되지 않음: {path}")


def score_items(n_correct: int, n_items: int) -> int:
    """전부 맞음 2 / 절반 이상 1 / 절반 미만 0."""
    if not 0 <= n_correct <= n_items or n_items < 1:
        raise ValueError(f"맞은 항목 수가 범위 밖: {n_correct}/{n_items}")
    return 2 if n_correct == n_items else int(2 * n_correct >= n_items)


def custom_id(run_key: str) -> str:
    return "j" + hashlib.sha1(run_key.encode("utf-8")).hexdigest()[:24]


def answer_hash(answer: str) -> str:
    return hashlib.sha1(answer.encode("utf-8")).hexdigest()[:16]


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_scores(run_dir: str | Path) -> dict[str, int]:
    """run_key → 점수. 지금 결과의 답과 채점한 답이 다르면 뺌 (실행을 다시 한 경우)."""
    rows = _read(Path(run_dir) / "judge" / SCORES)
    if not rows:
        return {}
    now = {u["run_key"]: answer_hash(u["answer"]) for u in judge_units(load_results(run_dir)[0])}
    return {r["run_key"]: r["score"] for r in rows if now.get(r["run_key"]) == r["answer_sha1"]}


SYNTH_SUFFIX = "|synth"
SYNTH_STRUCTURES = ("S3", "S3-RV")


def synth_answer(rec: dict) -> str | None:
    """S3 · S3-RV 의 검증 전 답 (없으면 None)."""
    if rec.get("structure") not in SYNTH_STRUCTURES:
        return None
    finals = [s for s in rec.get("steps", []) if s.get("step") == "s3_final"]
    return finals[-1].get("synth") if finals else None


def judge_units(records: Iterable[dict]) -> list[dict]:
    """채점할 답 목록: 실행의 최종 답 + (S3 · S3-RV) 최종 답과 다른 검증 전 답.

    최종 답은 실행 기록 그대로, 검증 전 답은 run_key · answer 만 바꾼 사본
    → build_request · scores_from_batch 가 그대로 씀.
    """
    out = []
    for r in records:
        if not is_free(r):
            continue
        if r.get("answer") is not None:
            out.append(r)
        s = synth_answer(r)
        if s is not None and s != r.get("answer"):
            out.append({**r, "run_key": r["run_key"] + SYNTH_SUFFIX, "answer": s, "variant": "synth"})
    return out


def synth_score(rec: dict, scores: dict[str, int]) -> int | None:
    """검증 전 답의 점수: 답 없음 0, 최종 답과 같으면 최종 답 점수, 아니면 따로 채점한 점수 (없으면 None)."""
    s = synth_answer(rec)
    if s is None:
        return 0
    if s == rec.get("answer"):
        return scores.get(rec["run_key"])
    return scores.get(rec["run_key"] + SYNTH_SUFFIX)


def to_judge(records: Iterable[dict], scored: dict[str, int]) -> list[dict]:
    """채점이 필요한 답 (서술형 · 답 있음 · 점수 없음). 검증 전 답 포함 (judge_units)."""
    return [u for u in judge_units(records) if u["run_key"] not in scored]


def build_request(rec: dict, item: dict, checklist: list[str], prompts: Any, model: str) -> dict:
    points = "\n".join(f"{i}. {x}" for i, x in enumerate(checklist, 1))
    body = {
        "model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "seed": 0,
        "response_format": {"type": "json_schema", "json_schema": SCHEMA},
        "messages": [
            {"role": "system", "content": prompts.render("system")},
            {"role": "user", "content": prompts.render("score", question=item["question"], checklist=points,
                                                       answer=rec["answer"])},
        ],
    }
    return {"custom_id": custom_id(rec["run_key"]), "method": "POST", "url": "/v1/chat/completions", "body": body}


def split_requests(reqs: list[dict], max_chars: int) -> list[list[dict]]:
    """배치 하나의 글자 수를 제한해 나눔 (계정의 배치 대기 토큰 한도 대비)."""
    parts: list[list[dict]] = []
    size = 0
    for r in reqs:
        n = sum(len(m["content"]) for m in r["body"]["messages"])
        if not parts or size + n > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(r)
        size += n
    return parts


def parse_judgement(text: str, n_items: int) -> tuple[int, list[str]]:
    """채점 응답 → (점수, 항목별 판정). 항목 번호가 1..n 과 다르면 오류."""
    rows = json.loads(text)["items"]
    if [r["no"] for r in rows] != list(range(1, n_items + 1)):
        raise ValueError("항목 번호가 확인 항목과 다름")
    verdicts = [r["verdict"] for r in rows]
    if any(v not in VERDICTS for v in verdicts):
        raise ValueError(f"알 수 없는 판정: {verdicts}")
    return score_items(verdicts.count("맞음"), n_items), verdicts


def scores_from_batch(lines: Iterable[dict], records: Iterable[dict],
                      checklist: dict[str, list[str]]) -> tuple[list[dict], list[str]]:
    """Batch 응답 줄 → (점수 줄, 실패한 run_key). 실패는 다음 prepare 에 다시 들어감."""
    by_id = {custom_id(u["run_key"]): u for u in judge_units(records)}
    rows, failed = [], []
    for x in lines:
        rec = by_id.get(x.get("custom_id"))
        if rec is None:
            continue
        try:
            resp = x["response"]
            if resp["status_code"] != 200:
                raise ValueError(resp["status_code"])
            score, verdicts = parse_judgement(resp["body"]["choices"][0]["message"]["content"],
                                              len(checklist[rec["qid"]]))
        except (KeyError, TypeError, ValueError, IndexError):
            failed.append(rec["run_key"])
            continue
        rows.append({"run_key": rec["run_key"], "score": score, "verdicts": verdicts,
                     "answer_sha1": answer_hash(rec["answer"]), "judge": resp["body"].get("model")})
    return rows, failed


def append_scores(run_dir: str | Path, rows: list[dict]) -> None:
    path = Path(run_dir) / "judge" / SCORES
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def mock_response(req: dict) -> dict:
    """모의 채점: custom_id 해시로 항목별 판정을 정함 (내용은 보지 않음)."""
    user = req["body"]["messages"][-1]["content"]
    n = len(user.split("[확인 항목]\n", 1)[1].split("\n\n[답변]", 1)[0].splitlines())
    h = int(req["custom_id"][1:], 16)
    rows = [{"no": i + 1, "found": "모의", "verdict": VERDICTS[(h >> (2 * i)) % 3]} for i in range(n)]
    return {"custom_id": req["custom_id"], "response": {"status_code": 200, "body": {
        "model": "mock", "choices": [{"message": {"content": json.dumps({"items": rows}, ensure_ascii=False)}}]}}}


def review_sample(records: list[dict], scores: dict[str, int], n: int, seed: int) -> list[dict]:
    """사람 검수 표본: 모델 × 구조별로 고르게 뽑고 순서를 섞음."""
    groups: dict[tuple, list[dict]] = {}
    for r in sorted(records, key=lambda r: r["run_key"]):
        if r["run_key"] in scores:
            groups.setdefault((r["model"], r["structure"]), []).append(r)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out: list[dict] = []
    keys = sorted(groups)
    rng.shuffle(keys)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    rng.shuffle(out)
    return out


def agreement(pairs: list[tuple[int, int]]) -> dict[str, float]:
    """(사람, 채점 모델) 점수 → 일치율, 가중 카파(2차), 평균 차(모델 - 사람)."""
    if not pairs:
        raise ValueError("비교할 점수가 없음")
    n, k = len(pairs), MAX_SCORE + 1
    ph = [sum(h == i for h, _ in pairs) / n for i in range(k)]
    pj = [sum(j == i for _, j in pairs) / n for i in range(k)]
    observed = sum((h - j) ** 2 for h, j in pairs) / n
    expected = sum(ph[a] * pj[b] * (a - b) ** 2 for a in range(k) for b in range(k))
    return {"n": n, "exact": sum(h == j for h, j in pairs) / n,
            "weighted_kappa": 1 - observed / expected if expected else float("nan"),
            "mean_diff": sum(j - h for h, j in pairs) / n}
