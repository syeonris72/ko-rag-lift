"""KoBLEX → data/processed/koblex_{items,passages}.jsonl, _stats.json (결정 012)

  # 원본 내려받기 (GitHub, 약 100MB, 비용 없음) + 변환
  .venv\\Scripts\\python scripts\\prepare_koblex.py --download
  # 이미 받은 파일로 변환만
  .venv\\Scripts\\python scripts\\prepare_koblex.py
  # 인덱스 (조문 23만 건, CPU 로는 오래 걸림 → GPU 서버에서 --device cuda 권장)
  .venv\\Scripts\\python scripts\\build_index.py --passages data\\processed\\koblex_passages.jsonl --out data\\index\\koblex_bge-m3

받은 파일의 sha256 이 configs/koblex.yaml 과 다르면 멈춤. 개발용 30문항은 meta.split = "dev" 로 표시.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.data import koblex as kb  # noqa: E402
from rag_lift.data.kcl import active_items, read_jsonl, write_jsonl  # noqa: E402
from rag_lift.data.split import mark_split  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(cfg: dict, raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/{cfg['repo']}/{cfg['revision']}/experiments/source"
    for name in cfg["files"]:
        dest = raw / name
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(f"{base}/{name}", timeout=300) as r, open(tmp, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        tmp.replace(dest)
        print(f"  받음 {name} ({dest.stat().st_size:,} B)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ROOT / "configs" / "koblex.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "koblex"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.sources).read_text(encoding="utf-8"))["dataset"]
    raw, out = Path(args.raw), Path(args.out)

    if args.download:
        download(cfg, raw)
    bad = [n for n, h in cfg["files"].items() if not (raw / n).exists() or sha256(raw / n) != h]
    if bad:
        sys.exit(f"원본 파일이 없거나 해시가 다름: {bad} (--download 로 받기)")

    items, passages = kb.convert(read_jsonl(raw / "koblex.jsonl"), read_jsonl(raw / "statute.jsonl"))
    mark_split(items)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{kb.DATASET_NAME}_items.jsonl", items)
    write_jsonl(out / f"{kb.DATASET_NAME}_passages.jsonl", passages)
    active = active_items(items)
    stats = {
        "n_items": len(items), "n_items_active": len(active),
        "by_split": dict(collections.Counter(it["meta"]["split"] for it in active)),
        "dev_by_hops": dict(collections.Counter(it["meta"]["n_hops"] for it in active if it["meta"]["split"] == "dev")),
        "excluded": dict(collections.Counter(it["meta"]["exclude_reason"] for it in items if it["meta"]["excluded"])),
        "n_gold_statutes": sum(len(it["gold_evidence_ids"]) for it in items),
        "n_statutes": len(passages), "n_statutes_empty": sum(not p["usable"] for p in passages),
        "n_chars": sum(p["n_chars"] for p in passages),
    }
    (out / f"{kb.DATASET_NAME}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
