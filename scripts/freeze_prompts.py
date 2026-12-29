"""프롬프트 버전 고정: prompts/<버전>/MANIFEST.sha256 작성 (사용자가 전문을 확인한 뒤에만 실행).

  .venv\\Scripts\\python scripts\\freeze_prompts.py free_v1
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.structures.prompts import MANIFEST_NAME, PROMPTS_DIR, PromptSet  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("사용법: freeze_prompts.py <버전>")
    ps = PromptSet.load(sys.argv[1])
    if ps.frozen_manifest() is not None:
        sys.exit(f"{ps.version} 은 이미 고정됨 → 바꾸려면 새 버전 폴더로 만들 것")
    path = PROMPTS_DIR / ps.version / MANIFEST_NAME
    path.write_text("".join(f"{h}  {n}.txt\n" for n, h in ps.manifest().items()), encoding="utf-8", newline="\n")
    print(f"고정함: {path} (해시 {ps.fingerprint()})")


if __name__ == "__main__":
    main()
