"""S3 확인 실험 실행기 (결정 008): 원본 실행 폴더의 S3 기록으로 종합 · 검증만 다시 실행.

이어서 실행 · 오류 기록 · 연속 오류 중단은 ExperimentRunner 와 같음.
원본과 문항 · 프롬프트 · 모델 설정이 다르면 비교가 성립하지 않으므로 시작 전에 막음.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from ..structures import Ctx, Run
from ..structures.replay import (
    KEEP_MAX_CHARS, REPLAY_STRUCTURE, ReplaySourceError, original_synth_prompt, restore, run_replay,
)
from .config import ExperimentConfig, Plan, RunSpec, parse_experiment_config
from .runner import CALLS, MANIFEST, RESULTS, ExperimentRunner, _now, read_jsonl


@dataclass(frozen=True)
class ReplayConfig:
    source: str                          # 원본 실행 폴더 (outputs/runs/...)
    keep_max_chars: int = KEEP_MAX_CHARS


def load_replay_config(path: str | Path) -> tuple[ExperimentConfig, ReplayConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rcfg = ReplayConfig(**raw.pop("replay"))
    cfg = parse_experiment_config(raw)
    if set(cfg.conditions) != {"S3"}:
        raise ValueError("확인 실험 설정의 conditions 는 S3 하나여야 함")
    return cfg, rcfg


def load_texts(index_dir: str | Path) -> dict[str, str]:
    return {c["pid"]: c["text"] for c in read_jsonl(Path(index_dir) / "chunks.jsonl")}


class ReplayRunner(ExperimentRunner):
    _MUST_MATCH = ExperimentRunner._MUST_MATCH + ("replay",)

    def __init__(self, cfg, items, factory, prompts, out_dir, *, source_dir: str | Path, texts: dict[str, str],
                 keep_max_chars: int = KEEP_MAX_CHARS, **kw: Any):
        super().__init__(cfg, items, factory, None, prompts, out_dir, **kw)
        self.source_dir = Path(source_dir)
        if self.source_dir.resolve() == self.out.resolve():
            raise ValueError("원본 실행 폴더와 출력 폴더가 같음")
        self.texts = texts
        self.keep_max_chars = keep_max_chars
        self.source_manifest = json.loads((self.source_dir / MANIFEST).read_text(encoding="utf-8"))
        self.source = {r["run_key"]: r for r in read_jsonl(self.source_dir / RESULTS) if r["structure"] == "S3"}

    # ------------------------------------------------------------------ 계획
    @staticmethod
    def source_key(spec: RunSpec) -> str:
        return replace(spec, structure="S3").run_key

    def plan(self) -> Plan:
        base = super().plan()
        return Plan([replace(r, structure=REPLAY_STRUCTURE) for r in base.runs], base.skipped)

    def manifest(self) -> dict[str, Any]:
        h = hashlib.sha256()
        for k in sorted(self.source):
            h.update(json.dumps(self.source[k], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        return {**super().manifest(), "replay": {
            "source": self.source_dir.name, "source_mode": self.source_manifest.get("mode"),
            "source_s3_sha256": h.hexdigest()[:16], "keep_max_chars": self.keep_max_chars,
        }}

    def prepare(self) -> None:
        self.check_source()
        super().prepare()

    def check_source(self) -> None:
        cur, old = super().manifest(), self.source_manifest
        diff = [k for k in ("prompt_fingerprint", "item_qids_sha1", "limits") if old.get(k) != cur[k]]
        diff += [f"models.{m}" for m, v in cur["models"].items() if old.get("models", {}).get(m) != v]
        if self.mode == "live" and old.get("mode") != "live":
            diff.append("mode")
        if diff:
            raise ReplaySourceError(f"원본 {self.source_dir} 과 설정이 다름: {diff}")
        missing = [k for k in map(self.source_key, self.plan().runs) if k not in self.source]
        if missing:
            raise ReplaySourceError(f"원본에 없는 S3 실행 {len(missing)}건 (예: {missing[0]})")

    def check_restore(self) -> dict[str, int]:
        """복원한 원래 종합 요청이 원본 호출 로그와 글자까지 같은지 전부 대조 (모델 호출 없음)."""
        want = {self.source_key(s): s for s in self.plan().runs}
        logged: dict[str, set[str]] = {}
        with open(self.source_dir / CALLS, encoding="utf-8") as f:
            for line in f:
                if '"s3_synth"' not in line:
                    continue
                c = json.loads(line)
                if c["step"] == "s3_synth" and c["run_key"] in want and not c.get("error_type"):
                    logged.setdefault(c["run_key"], set()).add(c["request"]["messages"][-1]["content"])
        out = {"checked": 0, "same": 0, "no_log": 0}
        for key, spec in want.items():
            if key not in logged:
                out["no_log"] += 1
                continue
            state = restore(self.source[key], self.texts)
            out["checked"] += 1
            out["same"] += original_synth_prompt(state, self.prompts, self.items[spec.qid]["question"]) in logged[key]
        return out

    # ------------------------------------------------------------------ 실행
    async def _one(self, spec: RunSpec) -> dict:
        ctx = Ctx(llm=self.client(spec.model), builder=None, prompts=self.prompts,
                  run=Run(self.items[spec.qid], spec.noise, rep=spec.rep), structure=spec.structure,
                  limits=self.limits, budget=self.budget)
        t0 = time.perf_counter()
        state = restore(self.source[self.source_key(spec)], self.texts)
        rec = (await run_replay(ctx, state, self.keep_max_chars)).to_dict()
        rec["run_key"] = spec.run_key
        rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
        rec["finished_at"] = _now()
        return rec
