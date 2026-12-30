"""Ko-LongRAG multidocQA → data/processed/kolongrag_multi_{items,passages}.jsonl, _stats.json (결정 012)

  # 1. 원본 구조 보기 (설정 이름 · split · 열 · 첫 문항). 변환하지 않음
  .venv\\Scripts\\python scripts\\prepare_kolongrag.py --inspect
  # 2. configs/kolongrag.yaml 의 config · split · fields · revision 을 고친 뒤 변환
  .venv\\Scripts\\python scripts\\prepare_kolongrag.py
  # 내려받은 파일(json · jsonl · parquet)로 변환할 때
  .venv\\Scripts\\python scripts\\prepare_kolongrag.py --file data\\raw\\kolongrag\\multidoc.jsonl
  # 3. 인덱스
  .venv\\Scripts\\python scripts\\build_index.py --passages data\\processed\\kolongrag_multi_passages.jsonl --out data\\index\\kolongrag_multi_bge-m3

설정의 필드가 원본에 없으면 변환하지 않고 멈춤. 답할 수 있는 문항이 250개가 아니면 경고 (결정 012 의 가정).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rag_lift.data import kolongrag as kl  # noqa: E402
from rag_lift.data.kcl import active_items, read_jsonl, write_jsonl  # noqa: E402
from rag_lift.data.split import mark_split  # noqa: E402

EXPECTED_ANSWERABLE = 250


def short(v, n=300):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + f"... ({len(s):,}자)"


def load_rows(src: kl.SourceConfig, file: str | None) -> list[dict]:
    if file:
        p = Path(file)
        if p.suffix == ".parquet":
            import pandas as pd

            return pd.read_parquet(p).to_dict("records")
        if p.suffix == ".jsonl":
            return read_jsonl(p)
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data[src.split]
    from datasets import load_dataset

    return list(load_dataset(src.repo, src.config, split=src.split, revision=src.revision))


def inspect(src: kl.SourceConfig) -> None:
    from datasets import get_dataset_config_names, get_dataset_split_names
    from huggingface_hub import HfApi

    print(f"저장소 {src.repo}")
    print("  현재 커밋:", HfApi().dataset_info(src.repo).sha)
    for c in get_dataset_config_names(src.repo):
        print(f"  설정 {c!r}: split {get_dataset_split_names(src.repo, c)}")
    rows = load_rows(src, None)
    print(f"설정 {src.config!r} · split {src.split!r}: {len(rows)}행 · 열 {sorted(rows[0])}")
    for k, v in rows[0].items():
        print(f"  {k}: {short(v)}")
    miss = kl.check_fields(rows[0], src.fields)
    print("설정의 필드가 모두 있음" if not miss else f"없는 필드: {miss} → configs/kolongrag.yaml 의 fields 를 고칠 것")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ROOT / "configs" / "kolongrag.yaml"))
    ap.add_argument("--file", default=None, help="내려받은 원본 파일 (없으면 Hugging Face 에서 읽음)")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    src = kl.load_config(yaml.safe_load(Path(args.sources).read_text(encoding="utf-8")))
    if args.inspect:
        inspect(src)
        return
    if src.revision is None and not args.file:
        print("경고: revision 이 고정되지 않음 (--inspect 의 현재 커밋으로 고정 권장)")

    try:
        rows = kl.select_multi(load_rows(src, args.file), src.fields)
        items, passages = kl.convert(rows, src.fields)
    except kl.SchemaError as e:
        sys.exit(f"원본 구조가 설정과 다름: {e}")
    mark_split(items)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{kl.DATASET_NAME}_items.jsonl", items)
    write_jsonl(out / f"{kl.DATASET_NAME}_passages.jsonl", passages)
    active = active_items(items)
    stats = {
        "n_items": len(items), "n_items_active": len(active),
        "by_split": dict(collections.Counter(it["meta"]["split"] for it in active)),
        "by_qtype": dict(collections.Counter(it["meta"]["qtype"] for it in active)),
        "excluded": dict(collections.Counter(it["meta"]["exclude_reason"] for it in items if it["meta"]["excluded"])),
        "n_docs": len(passages), "n_chars": sum(p["n_chars"] for p in passages),
        "docs_per_item": round(sum(it["meta"]["n_docs"] for it in items) / len(items), 1),
        "unanswerable_answers": sorted({it["gold_answer"] for it in items if not it["answerable"]})[:5],
        # 답할 수 없는 문항은 같은 문장이 답이므로 자주 나오는 답 · id 형태로 찾음 (자동으로 빼지는 않음)
        "top_answers": collections.Counter(it["gold_answer"] for it in items).most_common(5),
        "id_patterns": dict(collections.Counter(re.sub(r"\d+", "#", it["meta"]["source_id"]) for it in items)),
    }
    (out / f"{kl.DATASET_NAME}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if len(active) != EXPECTED_ANSWERABLE:
        print(f"경고: 답할 수 있는 문항 {len(active)}개 (결정 012 가정 {EXPECTED_ANSWERABLE}개). "
              "top_answers · id_patterns 를 보고 fields.unanswerable_markers 나 answerable 을 고칠 것")


if __name__ == "__main__":
    main()
