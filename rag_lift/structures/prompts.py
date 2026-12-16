"""프롬프트 버전 폴더(prompts/v1 등) 읽기 · 채우기 · 고정용 해시.

- 파일 하나 = 단계 하나 (system.txt, s1_answer.txt, ...)
- 자리표시자는 {question} 처럼 쓰고, render 에 넘긴 키만 바꿈 → JSON 예시의 중괄호는 그대로 남음
- manifest(): 파일별 sha256. 실험 시작 시 프롬프트를 고정(설계서 3.3)했는지 확인하는 데 씀
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


@dataclass
class PromptSet:
    version: str
    texts: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, version: str = "v1", base_dir: str | Path | None = None) -> "PromptSet":
        d = Path(base_dir or PROMPTS_DIR) / version
        if not d.is_dir():
            raise FileNotFoundError(f"프롬프트 폴더 없음: {d}")
        texts = {p.stem: p.read_text(encoding="utf-8").rstrip("\n") for p in sorted(d.glob("*.txt"))}
        return cls(version=version, texts=texts)

    def placeholders(self, name: str) -> set[str]:
        return set(_PLACEHOLDER.findall(self.texts[name]))

    def render(self, name: str, **values: object) -> str:
        """name 프롬프트의 {key} 를 values 로 바꿈. 빠진 키나 없는 키는 오류 (오타 방지)."""
        text = self.texts[name]
        expected = self.placeholders(name)
        missing = expected - set(values)
        extra = set(values) - expected
        if missing or extra:
            raise KeyError(f"{name}: 빠진 자리표시자 {sorted(missing)}, 없는 자리표시자 {sorted(extra)}")
        for k, v in values.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    def manifest(self) -> dict[str, str]:
        return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(self.texts.items())}

    def fingerprint(self) -> str:
        """전체 프롬프트 묶음의 해시 (로그 · 결과 파일에 남김)."""
        joined = "\n".join(f"{k}:{h}" for k, h in self.manifest().items())
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
