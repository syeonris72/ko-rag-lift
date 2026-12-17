"""호출 로그 (JSONL 1줄 = 호출 시도 1회). 재시도도 각각 1줄로 남김."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class CallLogger:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.records: list[dict] = []  # path 가 없으면 메모리에만 (테스트용)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            else:
                self.records.append(record)


def read_calls(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
