"""프롬프트 버전 폴더(prompts/v1 등) 읽기 · 채우기 · 고정용 해시.

- 파일 하나 = 단계 하나 (system.txt, s1_answer.txt, ...)
- 자리표시자는 {question} 처럼 쓰고, render 에 넘긴 키만 바꿈 → JSON 예시의 중괄호는 그대로 남음
- manifest(): 파일별 sha256. 고정한 버전은 MANIFEST.sha256 에 기록하고 check_frozen() 으로 확인 (설계서 3.3)
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
MANIFEST_NAME = "MANIFEST.sha256"


@dataclass
class PromptSet:
    version: str
    texts: dict[str, str] = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)  # 파일 바이트 sha256 (sha256sum 과 같음)

    @classmethod
    def load(cls, version: str = "v1", base_dir: str | Path | None = None) -> "PromptSet":
        d = Path(base_dir or PROMPTS_DIR) / version
        if not d.is_dir():
            raise FileNotFoundError(f"프롬프트 폴더 없음: {d}")
        texts, hashes = {}, {}
        for p in sorted(d.glob("*.txt")):
            raw = p.read_bytes()
            texts[p.stem] = raw.decode("utf-8").rstrip("\n")
            hashes[p.stem] = hashlib.sha256(raw).hexdigest()
        return cls(version=version, texts=texts, file_hashes=hashes)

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
        if self.file_hashes:
            return dict(sorted(self.file_hashes.items()))
        return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(self.texts.items())}

    def frozen_manifest(self, base_dir: str | Path | None = None) -> dict[str, str] | None:
        """prompts/<버전>/MANIFEST.sha256 (고정본 해시). 없으면 None (아직 고정 안 한 버전)."""
        path = Path(base_dir or PROMPTS_DIR) / self.version / MANIFEST_NAME
        if not path.exists():
            return None
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(maxsplit=1)
                out[Path(name.strip()).stem] = digest
        return out

    def check_frozen(self, base_dir: str | Path | None = None) -> None:
        """고정본과 지금 파일이 다르면 오류. 실행기는 실험 시작 전에 이걸 부름."""
        frozen = self.frozen_manifest(base_dir)
        if frozen is None:
            raise RuntimeError(f"프롬프트 {self.version} 은 아직 고정되지 않음 ({MANIFEST_NAME} 없음)")
        if frozen != self.manifest():
            changed = sorted(k for k in set(frozen) | set(self.manifest()) if frozen.get(k) != self.manifest().get(k))
            raise RuntimeError(f"프롬프트 {self.version} 이 고정본과 다름: {changed} → 새 버전 폴더로 만들 것")

    def fingerprint(self) -> str:
        """전체 프롬프트 묶음의 해시 (로그 · 결과 파일에 남김)."""
        joined = "\n".join(f"{k}:{h}" for k, h in self.manifest().items())
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
