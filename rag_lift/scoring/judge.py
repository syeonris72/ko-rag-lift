"""서술형 채점 (결정 009): 채점 모델이 최종 답변만 보고 0 · 1 · 2점.

- 채점 모델에는 질문 · 정답 · 정답 근거 쪽 본문 · 최종 답변만 줌. 모델 · 구조 이름과 과정 기록은 주지 않음
- 답이 없는 실행(answer=None)은 보내지 않고 0점 (results._correct)
- 파일 (<실행 폴더>/judge/)
    requests_NN.jsonl  Batch API 입력. custom_id 는 run_key 해시 (모델 · 구조가 드러나지 않음)
    batches.json       제출한 배치 ID
    raw_NN.jsonl       응답 원문
    scores.jsonl       run_key · score · reason · answer_sha1 (답이 바뀌면 그 점수는 쓰지 않음)
    review.csv         사람 검수 표본 (모델 · 구조 가림), review_key.csv 는 대조용
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from .results import MAX_SCORE, is_free, load_results

SCORES = "scores.jsonl"
MAX_TOKENS = 400
SCHEMA = {
    "name": "judgement", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False, "required": ["reason", "score"],
        "properties": {"reason": {"type": "string", "description": "채점 이유 한두 문장"},
                       "score": {"type": "integer", "enum": [0, 1, 2]}},
    },
}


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
    now = {r["run_key"]: answer_hash(r["answer"]) for r in load_results(run_dir)[0]
           if is_free(r) and r.get("answer") is not None}
    return {r["run_key"]: r["score"] for r in rows if now.get(r["run_key"]) == r["answer_sha1"]}


def to_judge(records: Iterable[dict], scored: dict[str, int]) -> list[dict]:
    """채점이 필요한 실행 (서술형 · 답 있음 · 점수 없음)."""
    return [r for r in records if is_free(r) and r.get("answer") is not None and r["run_key"] not in scored]


def build_request(rec: dict, item: dict, passages: dict[str, str], prompts: Any, model: str) -> dict:
    evidence = "\n\n".join(passages[p] for p in item["gold_evidence_ids"])
    body = {
        "model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "seed": 0,
        "response_format": {"type": "json_schema", "json_schema": SCHEMA},
        "messages": [
            {"role": "system", "content": prompts.render("system")},
            {"role": "user", "content": prompts.render("score", question=item["question"], evidence=evidence,
                                                       gold_answer=item["gold_answer"], answer=rec["answer"])},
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


def parse_judgement(text: str) -> tuple[int, str]:
    obj = json.loads(text)
    score = obj["score"]
    if isinstance(score, bool) or score not in range(MAX_SCORE + 1):
        raise ValueError(f"점수 범위 밖: {score!r}")
    return int(score), str(obj.get("reason", ""))


def scores_from_batch(lines: Iterable[dict], records: Iterable[dict]) -> tuple[list[dict], list[str]]:
    """Batch 응답 줄 → (점수 줄, 실패한 run_key). 실패는 다음 prepare 에 다시 들어감."""
    by_id = {custom_id(r["run_key"]): r for r in records if is_free(r) and r.get("answer") is not None}
    rows, failed = [], []
    for x in lines:
        rec = by_id.get(x.get("custom_id"))
        if rec is None:
            continue
        try:
            resp = x["response"]
            if resp["status_code"] != 200:
                raise ValueError(resp["status_code"])
            score, reason = parse_judgement(resp["body"]["choices"][0]["message"]["content"])
        except (KeyError, TypeError, ValueError, IndexError):
            failed.append(rec["run_key"])
            continue
        rows.append({"run_key": rec["run_key"], "score": score, "reason": reason,
                     "answer_sha1": answer_hash(rec["answer"]), "judge": resp["body"].get("model")})
    return rows, failed


def append_scores(run_dir: str | Path, rows: list[dict]) -> None:
    path = Path(run_dir) / "judge" / SCORES
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def mock_response(req: dict) -> dict:
    """모의 채점: 답변이 정답과 같으면 2점, 아니면 해시로 0 · 1점."""
    user = req["body"]["messages"][-1]["content"]
    gold = user.rsplit("[정답]\n", 1)[1].split("\n\n[근거]", 1)[0]
    ans = user.rsplit("[답변]\n", 1)[1]
    score = 2 if ans.strip() == gold.strip() else int(req["custom_id"][-1], 16) % 2
    content = json.dumps({"reason": "모의 채점", "score": score}, ensure_ascii=False)
    return {"custom_id": req["custom_id"], "response": {"status_code": 200, "body": {
        "model": "mock", "choices": [{"message": {"content": content}}]}}}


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
