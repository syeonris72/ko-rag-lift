"""Allganize 공공 도메인 → data/processed/allganize_public_{items,passages}.jsonl, _stats.json

  # 원문 내려받기 (정부 사이트 PDF 약 11개 · 16MB, 비용 없음) + 변환
  .venv\\Scripts\\python scripts\\prepare_allganize.py --download
  # 이미 받은 파일로 변환만
  .venv\\Scripts\\python scripts\\prepare_allganize.py
  # 인덱스
  .venv\\Scripts\\python scripts\\build_index.py --passages data\\processed\\allganize_public_passages.jsonl --out data\\index\\allganize_public_bge-m3

받은 파일의 sha256 이 configs/allganize_public.yaml 과 다르면 멈춤 (게시 파일이 바뀌면 쪽 번호가 어긋날 수 있음).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.cookiejar
import json
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.data import allganize as ag  # noqa: E402
from rag_lift.data.kcl import active_items, write_jsonl  # noqa: E402

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_opener():
    """사이트별 쿠키가 필요한 게시판이 있어 쿠키를 유지. 인증서는 OS 저장소로 검증 (검증을 끄지 않음)."""
    import truststore

    ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    op = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx),
                                     urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    op.addheaders = [("User-Agent", UA)]
    return op


def fetch(url: str, dest: Path, first: str | None = None) -> None:
    op = make_opener()
    if first:
        op.open(first, timeout=60).read()
    data = op.open(url, timeout=120).read()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def download(src: ag.SourceConfig, raw: Path) -> list[str]:
    raw.mkdir(parents=True, exist_ok=True)
    failed = []
    base = f"https://huggingface.co/datasets/{src.repo}/resolve/{src.revision}"
    jobs = [(name, f"{base}/{name}", None) for name in src.files]
    jobs += [(f"{d.id}.pdf", d.url, d.page) for d in src.documents if d.url]
    for name, url, first in jobs:
        dest = raw / name
        if dest.exists():
            continue
        try:
            fetch(url, dest, first)
            print(f"  받음 {name} ({dest.stat().st_size:,} B)", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"  실패 {name}: {type(e).__name__}: {str(e)[:150]}", flush=True)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ROOT / "configs" / "allganize_public.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "allganize"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    src, raw, out = ag.load_sources(args.sources), Path(args.raw), Path(args.out)

    if args.download:
        download(src, raw)
    bad = [n for n, h in src.files.items() if not (raw / n).exists() or sha256(raw / n) != h]
    if bad:
        sys.exit(f"데이터셋 파일이 없거나 해시가 다름: {bad} (--download 로 받기)")
    pages, missing = {}, []
    for d in src.documents:
        pdf = raw / f"{d.id}.pdf"
        if not pdf.exists():
            missing.append({"id": d.id, "file_name": d.file_name, "note": d.note})
            continue
        if d.sha256 and sha256(pdf) != d.sha256:
            sys.exit(f"{pdf.name}: 목록의 sha256 과 다름 → 내용을 확인하고 configs/allganize_public.yaml 을 고칠 것")
        pages[d.id] = ag.extract_pages(pdf)
        if len(pages[d.id]) != d.pages + min(0, d.page_offset):
            sys.exit(f"{pdf.name}: {len(pages[d.id])}쪽 (예상 {d.pages + min(0, d.page_offset)}쪽) → 다른 문서일 수 있음")

    items, passages = ag.convert(ag.read_questions(raw / "rag_evaluation_result.csv", src.domain), src.documents, pages)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{ag.DATASET_NAME}_items.jsonl", items)
    write_jsonl(out / f"{ag.DATASET_NAME}_passages.jsonl", passages)
    active = active_items(items)
    stats = {
        "n_items": len(items), "n_items_active": len(active),
        "excluded": dict(collections.Counter(it["meta"]["exclude_reason"] for it in items if it["meta"]["excluded"])),
        "active_by_context_type": dict(collections.Counter(it["meta"]["context_type"] for it in active)),
        "documents_missing": missing,
        "n_pages": len(passages), "n_pages_without_text": sum(not p["usable"] for p in passages),
        "n_chars": sum(p["n_chars"] for p in passages),
        "check_gold_page": ag.page_check(items, passages),
    }
    (out / f"{ag.DATASET_NAME}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
