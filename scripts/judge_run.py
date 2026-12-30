"""서술형 실행 채점 (GPT-4.1 mini, Batch API). 돈이 드는 것은 submit --live 하나뿐.

  python scripts/judge_run.py prepare   outputs/runs/<이름>          # 요청 파일 만들고 예상 비용 표시 (네트워크 없음)
  python scripts/judge_run.py mock      outputs/runs/<이름>-mock     # 모의 채점 (모의 실행 폴더만)
  python scripts/judge_run.py submit    outputs/runs/<이름> --live   # 제출 (비용 발생, 확인 질문)
  python scripts/judge_run.py collect   outputs/runs/<이름>          # 끝난 배치 회수 → scores.jsonl
  python scripts/judge_run.py sample    outputs/runs/<이름>          # 사람 검수 60개 → judge/review.csv
  python scripts/judge_run.py agreement outputs/runs/<이름>          # review.csv 의 human_correct(맞은 항목 수)와 비교
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from rag_lift.scoring import judge as J  # noqa: E402
from rag_lift.scoring.results import load_results  # noqa: E402
from rag_lift.structures import PromptSet  # noqa: E402

CHECKLISTS = {"allganize_public": ROOT / "configs" / "allganize_checklist.yaml"}   # 그 밖의 데이터는 아래


def checklist_path(dataset: str) -> Path:
    """데이터별 확인 항목 파일. 검증 실험 데이터(결정 012)는 원문을 담으므로 data/checklists/ (저장소 밖)."""
    return CHECKLISTS.get(dataset, ROOT / "data" / "checklists" / f"{dataset}.yaml")
CHARS_PER_TOKEN = 1.3       # 한국어 글자 ÷ 토큰 (비용 추정용 가정, 토큰을 많게 잡는 쪽)
OUT_TOKENS = 200
BATCH_CHARS = 1_800_000     # 배치 하나의 글자 수 상한


def setup(run_dir: Path):
    records, manifest = load_results(run_dir)
    if not records:
        sys.exit(f"결과 없음: {run_dir}")
    cfg = manifest["config"]
    items_path = ROOT / cfg["items_path"]
    items = {x["qid"]: x for x in J._read(items_path)}
    checklist = J.load_checklist(checklist_path(cfg["dataset"]), cfg["dataset"])
    missing = {r["qid"] for r in records} - set(checklist)
    if missing:
        sys.exit(f"확인 항목이 없는 문항: {sorted(missing)}")
    return records, manifest, items, checklist


def make_requests(run_dir: Path, version: str):
    records, manifest, items, checklist = setup(run_dir)
    prompts = PromptSet.load(version)
    prices = yaml.safe_load((ROOT / "configs" / "prices.yaml").read_text(encoding="utf-8"))
    p = prices["judge"]
    todo = J.to_judge(records, J.load_scores(run_dir))   # S3 · S3-RV 의 검증 전 답 포함
    reqs = [J.build_request(r, items[r["qid"]], checklist[r["qid"]], prompts, p["model"]) for r in todo]
    chars = sum(len(m["content"]) for q in reqs for m in q["body"]["messages"])
    usd = (chars / CHARS_PER_TOKEN * p["input"] + len(reqs) * OUT_TOKENS * p["output"]) / 1e6 * p["batch_discount"]
    print(f"채점 대상 {len(reqs)}건 (답 없음 {sum(r.get('answer') is None for r in records)}건은 0점, 보내지 않음) · "
          f"모델 {p['model']} · 예상 ${usd:.2f} (약 {usd * prices['usd_krw']:,.0f}원)")
    return records, manifest, prompts, reqs, checklist


def write_parts(run_dir: Path, reqs: list[dict]) -> list[Path]:
    d = run_dir / "judge"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    paths = []
    for i, part in enumerate(J.split_requests(reqs, BATCH_CHARS), 1):
        path = d / f"requests_{stamp}_{i:02d}.jsonl"
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part), encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def openai_client():
    import openai
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit(".env 에 OPENAI_API_KEY 가 없음")
    return openai.OpenAI()


def cmd_submit(run_dir: Path, args) -> None:
    records, manifest, prompts, reqs, _ = make_requests(run_dir, args.prompts)
    if manifest.get("mode") != "live":
        sys.exit("모의 실행 결과는 실제 채점 모델에 보내지 않음")
    if not args.live:
        sys.exit("실제 제출은 --live 를 붙일 것 (비용 발생)")
    prompts.check_frozen()
    J.check_checklist_frozen(checklist_path(manifest["config"]["dataset"]))
    batches_path = run_dir / "judge" / "batches.json"
    batches = json.loads(batches_path.read_text(encoding="utf-8")) if batches_path.exists() else []
    if any(not b.get("collected") for b in batches):
        sys.exit("아직 회수하지 않은 배치가 있음 → collect 먼저 (중복 채점 방지)")
    if not reqs:
        sys.exit("채점할 것이 없음")
    client = openai_client()
    if input("채점 모델에 제출합니다 (비용 발생). 계속할까요? [y/N] ").strip().lower() != "y":
        sys.exit("취소함")
    for path in write_parts(run_dir, reqs):
        with open(path, "rb") as f:
            up = client.files.create(file=f, purpose="batch")
        b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h")
        batches.append({"id": b.id, "requests": path.name, "prompt": prompts.fingerprint(),
                        "checklist": J.checklist_hash(checklist_path(manifest["config"]["dataset"]))[:16], "collected": False})
        batches_path.write_text(json.dumps(batches, indent=2), encoding="utf-8")   # 제출마다 저장
        print(f"제출: {path.name} → {b.id}")


def cmd_collect(run_dir: Path) -> None:
    path = run_dir / "judge" / "batches.json"
    if not path.exists():
        sys.exit("제출한 배치가 없음")
    batches = json.loads(path.read_text(encoding="utf-8"))
    records, _, _, checklist = setup(run_dir)
    client = openai_client()
    for b in batches:
        if b["collected"]:
            continue
        info = client.batches.retrieve(b["id"])
        print(f"{b['id']}: {info.status} {info.request_counts}")
        if info.status not in ("completed", "expired", "cancelled", "failed"):
            continue
        if info.output_file_id:
            text = client.files.content(info.output_file_id).text
            (path.parent / f"raw_{b['id']}.jsonl").write_text(text, encoding="utf-8")
            rows, failed = J.scores_from_batch([json.loads(x) for x in text.splitlines() if x.strip()], records,
                                               checklist)
            J.append_scores(run_dir, rows)
            print(f"  점수 {len(rows)}건 · 해석 실패 {len(failed)}건")
        b["collected"], b["status"] = True, info.status
        path.write_text(json.dumps(batches, indent=2), encoding="utf-8")
    left = len(J.to_judge(records, J.load_scores(run_dir)))
    print(f"아직 점수 없는 실행 {left}건" + (" → submit 을 다시 실행하면 남은 것만 제출" if left else ""))


def cmd_mock(run_dir: Path, args) -> None:
    records, manifest, _, reqs, checklist = make_requests(run_dir, args.prompts)
    if manifest.get("mode") != "mock":
        sys.exit("모의 채점은 모의 실행 폴더에만 씀")
    write_parts(run_dir, reqs)
    rows, failed = J.scores_from_batch([J.mock_response(q) for q in reqs], records, checklist)
    J.append_scores(run_dir, rows)
    print(f"모의 점수 {len(rows)}건 · 실패 {len(failed)}건")


def cmd_sample(run_dir: Path, args) -> None:
    records, _, items, checklist = setup(run_dir)
    out = run_dir / "judge" / "review.csv"
    if out.exists():
        sys.exit(f"이미 있음 (검수 점수를 덮어쓰지 않음): {out}")
    scores = J.load_scores(run_dir)
    rows = J.review_sample(records, scores, args.n, args.seed)
    with open(out, "w", encoding="utf-8-sig", newline="") as f, \
            open(out.with_name("review_key.csv"), "w", encoding="utf-8-sig", newline="") as g:
        w, k = csv.writer(f), csv.writer(g)
        w.writerow(["no", "question", "checklist", "answer", "human_correct"])
        k.writerow(["no", "run_key", "n_items", "judge_score"])
        for i, r in enumerate(rows, 1):
            points = checklist[r["qid"]]
            w.writerow([i, items[r["qid"]]["question"], "\n".join(f"{n}. {x}" for n, x in enumerate(points, 1)),
                        r["answer"], ""])
            k.writerow([i, r["run_key"], len(points), scores[r["run_key"]]])
    print(f"검수 표본 {len(rows)}개: {out} (human_correct 열에 맞은 항목 수 입력, review_key.csv 는 검수 뒤에 볼 것)")


def cmd_agreement(run_dir: Path) -> None:
    d = run_dir / "judge"
    with open(d / "review.csv", encoding="utf-8-sig", newline="") as f:
        human = {r["no"]: r["human_correct"].strip() for r in csv.DictReader(f)}
    with open(d / "review_key.csv", encoding="utf-8-sig", newline="") as f:
        key = {r["no"]: (int(r["n_items"]), int(r["judge_score"])) for r in csv.DictReader(f)}
    bad = [n for n, h in human.items() if h and not (h.isdecimal() and int(h) <= key[n][0])]
    if bad:
        sys.exit(f"human_correct 는 0 ~ 항목 수: {bad}")
    pairs = [(J.score_items(int(h), key[n][0]), key[n][1]) for n, h in human.items() if h]
    if not pairs:
        sys.exit("human_correct 가 비어 있음")
    a = J.agreement(pairs)
    print(f"검수 {a['n']}/{len(human)}개 · 일치율 {a['exact']:.3f} · 가중 카파 {a['weighted_kappa']:.3f} · "
          f"평균 차(채점 모델 - 사람) {a['mean_diff']:+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="서술형 채점")
    ap.add_argument("command", choices=["prepare", "mock", "submit", "collect", "sample", "agreement"])
    ap.add_argument("run_dir")
    ap.add_argument("--prompts", default="judge_v2")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()
    d = Path(args.run_dir)
    if args.command == "prepare":
        for p in write_parts(d, make_requests(d, args.prompts)[3]):
            print(p)
    elif args.command == "mock":
        cmd_mock(d, args)
    elif args.command == "submit":
        cmd_submit(d, args)
    elif args.command == "collect":
        cmd_collect(d)
    elif args.command == "sample":
        cmd_sample(d, args)
    else:
        cmd_agreement(d)


if __name__ == "__main__":
    main()
