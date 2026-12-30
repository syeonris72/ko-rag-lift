"""검증 실험 데이터(결정 012)의 확인 항목 초안 → data/checklists/<데이터>.yaml, 고정 → <데이터>.sha256

  # 초안 만들기 (이미 있으면 덮어쓰지 않음)
  .venv\\Scripts\\python scripts\\make_checklist.py koblex
  .venv\\Scripts\\python scripts\\make_checklist.py kolongrag_multi
  # 사람이 확인 · 수정한 뒤 고정 (고정해야 judge_run.py submit 이 됨)
  .venv\\Scripts\\python scripts\\make_checklist.py koblex --freeze

- Ko-LongRAG: 정답 문장 1개 = 확인 항목 1개 (답이 짧음, 결정 012)
- KoBLEX: 정답 문장을 문장 단위로 나눈 것이 초안. 개발용 문항(meta.split = dev)은 사람이 모두 확인, 나머지는 일부 확인
- 파일 맨 위에 개발용 문항을 모음. 줄 끝 주석에 "# 개발용"
- 원문(CC BY-NC)을 담으므로 저장소에 올리지 않음 (data/ 는 .gitignore)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.data.kcl import active_items, read_jsonl  # noqa: E402
from rag_lift.data.koblex import draft_checklist  # noqa: E402
from rag_lift.scoring import judge as J  # noqa: E402

DRAFTERS = {"koblex": draft_checklist, "kolongrag_multi": lambda a: [a.strip()]}


def render(items: list[dict], drafter) -> str:
    lines = ["# 확인 항목 초안 (scripts/make_checklist.py). 정답 문장에서 만듦. 모델 답변을 보지 않고 확인 · 수정할 것",
             "# 점수: 항목 전부 맞음 2 / 절반 이상 1 / 절반 미만 0 (rag_lift/scoring/judge.py score_items)"]
    order = sorted(items, key=lambda it: (it["meta"].get("split") != "dev", it["qid"]))
    for it in order:
        key = it["qid"].rsplit("_", 1)[1]
        points = json.dumps(drafter(it["gold_answer"]), ensure_ascii=False)
        tag = "   # 개발용" if it["meta"].get("split") == "dev" else ""
        lines.append(f'"{key}": {points}{tag}')
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(DRAFTERS))
    ap.add_argument("--freeze", action="store_true", help="확인을 마친 파일의 해시를 고정")
    args = ap.parse_args()
    path = ROOT / "data" / "checklists" / f"{args.dataset}.yaml"
    if args.freeze:
        if not path.exists():
            sys.exit(f"확인 항목 파일이 없음: {path}\n→ 초안을 만들거나(--freeze 없이 실행) 받은 파일을 이 경로로 저장한 뒤 다시 실행")
        J.load_checklist(path, args.dataset)          # 읽히는지 확인
        path.with_suffix(".sha256").write_text(J.checklist_hash(path) + "\n", encoding="utf-8")
        print(f"고정함: {path.with_suffix('.sha256')}")
        return
    if path.exists():
        sys.exit(f"이미 있음 (확인한 내용을 덮어쓰지 않음): {path}")
    items = active_items(read_jsonl(ROOT / "data" / "processed" / f"{args.dataset}_items.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(items, DRAFTERS[args.dataset]), encoding="utf-8", newline="\n")
    n = J.load_checklist(path, args.dataset)
    dev = sum(it["meta"].get("split") == "dev" for it in items)
    print(f"초안 {len(n)}문항 (개발용 {dev}) · 항목 평균 {sum(map(len, n.values())) / len(n):.1f}개: {path}")


if __name__ == "__main__":
    main()
