"""실험 설정 (configs/experiments/*.yaml) → 실행 목록.

설정 한 파일 = 실행 하나 (모델 · 구조 · 잡음 · 반복 · 문항 범위).
- conditions: 구조마다 돌릴 잡음 조건 목록
  - S0 은 검색이 없어 잡음 조건과 무관 → "none" 으로 한 번만 돌리고 분석에서 N0 · N1 · N2 기준선으로 같이 씀
  - S1-B · S2-B 도 잡음 3단계 모두 (결정 005, 2026-12-20 사용자 결정)
- thinking 을 켤 수 없는 모델(thinking_control: none)의 S1-B · S2-B 는 실행 목록에서 빼고 skipped 로 기록
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from ..retrieval.noise import NOISE_CONDITIONS, NoiseConfig
from ..structures import STRUCTURES

NO_NOISE = "none"          # S0 처럼 검색이 없는 구조의 잡음 표시
BUDGET_STRUCTURES = ("S1-B", "S2-B")
RETRIEVAL_FREE = ("S0",)
REUSE_STRUCTURES = ("S3-R", "S3-RV")   # s3r_reuse 일 때 S3 앞단계를 재사용하는 구조


@dataclass(frozen=True)
class ModelMeta:
    family: str | None = None
    size_b: float | None = None


@dataclass
class ItemSelection:
    limit: int | None = None     # 앞에서부터 n문항 (디버그용)
    sample: int | None = None    # 시드 고정 무작위 n문항 (스모크 테스트용)
    seed: int = 20261213
    qids: list[str] | None = None  # 문항 직접 지정
    split: str | None = None     # meta.split 이 이 값인 문항만 (dev · test, 결정 012)

    def apply(self, items: list[dict]) -> list[dict]:
        out = list(items)
        if self.split is not None:
            out = [it for it in out if it.get("meta", {}).get("split") == self.split]
            if not out:
                raise ValueError(f"split={self.split} 인 문항이 없음 (준비 스크립트로 개발용 문항을 나눴는지 확인)")
        if self.qids:
            want = set(self.qids)
            out = [it for it in out if it["qid"] in want]
            missing = want - {it["qid"] for it in out}
            if missing:
                raise ValueError(f"없는 문항: {sorted(missing)}")
        if self.sample is not None and self.sample < len(out):
            rng = random.Random(self.seed)
            keep = set(rng.sample(range(len(out)), self.sample))
            out = [it for i, it in enumerate(out) if i in keep]   # 원래 순서 유지
        if self.limit is not None:
            out = out[: self.limit]
        return out


@dataclass
class ExperimentConfig:
    name: str
    models: list[str]
    conditions: dict[str, list[str]]
    reps: int = 1
    dataset: str = "kcl_mcqa"
    items_path: str = "data/processed/kcl_mcqa_items.jsonl"
    index_dir: str = "data/index/kcl_bge-m3"
    prompt_version: str = "v1"
    models_config: str = "configs/models.yaml"
    items: ItemSelection = field(default_factory=ItemSelection)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    reranker: bool = False                    # 결정 001: 리랭커 미사용
    model_meta: dict[str, ModelMeta] = field(default_factory=dict)
    max_inflight_runs: int = 16               # 동시에 진행하는 (문항 × 조건) 실행 수
    # 단계별 출력 상한 중 바꿀 것 (structures.base.StepLimits). 실제 값은 manifest 의 limits 에 남음
    step_limits: dict[str, int] = field(default_factory=dict)
    concurrency: int | None = None            # 백엔드별 동시 요청 수 (없으면 models.yaml 기본값)
    max_consecutive_errors: int = 20          # 연속 오류가 이만큼 나면 실행 중단 (키 오류 · 잔액 부족 등)
    # S1-B · S2-B 출력 상한(thinking 포함)을 모델별로 (결정 007). 없는 모델은 BudgetConfig 기본값(2,000)
    budget_output: dict[str, int] = field(default_factory=dict)
    # True 면 S3-R 이 같은 실행 폴더의 S3 앞단계(계획 ~ 선택)를 그대로 쓰고 종합만 새로 부름 (결정 010)
    s3r_reuse: bool = False

    def __post_init__(self):
        if self.reps < 1:
            raise ValueError("reps 는 1 이상")
        for s, noises in self.conditions.items():
            if s not in STRUCTURES:
                raise ValueError(f"알 수 없는 구조: {s} (가능: {STRUCTURES})")
            if not noises:
                raise ValueError(f"{s}: 잡음 조건이 비어 있음")
            for n in noises:
                if s in RETRIEVAL_FREE:
                    if n != NO_NOISE:
                        raise ValueError(f"{s} 는 검색이 없어 잡음 조건을 '{NO_NOISE}' 로만 둠 (받은 값: {n})")
                elif n not in NOISE_CONDITIONS:
                    raise ValueError(f"{s}: 알 수 없는 잡음 조건 {n} (가능: {NOISE_CONDITIONS})")
        if self.s3r_reuse:
            reusing = [s for s in REUSE_STRUCTURES if s in self.conditions]
            missing = {n for s in reusing for n in self.conditions[s]} - set(self.conditions.get("S3", []))
            if not reusing or missing:
                raise ValueError(f"s3r_reuse 는 S3-R · S3-RV 와 같은 잡음 조건의 S3 가 있어야 함 (빠진 조건: {sorted(missing)})")
        if not self.models:
            raise ValueError("models 가 비어 있음")
        for m, v in self.budget_output.items():
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"budget_output.{m} 는 양의 정수여야 함 (받은 값: {v!r})")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def fingerprint(self) -> str:
        """결과에 영향을 주는 설정의 해시 (이어서 실행할 때 같은 실험인지 확인)."""
        d = self.to_dict()
        # 실행 속도 설정 · 모델 목록은 제외 (모델은 한 개씩 나눠 돌려도 같은 폴더에 이어 쌓을 수 있게,
        # 모델 이름 · 백엔드는 manifest 의 models 로 따로 비교)
        for k in ("max_inflight_runs", "max_consecutive_errors", "models", "concurrency"):
            d.pop(k, None)
        # 나중에 생긴 설정은 기본값이면 해시에 넣지 않음 → 이전 실행 폴더(1차 파일럿 등)를 그대로 이어서 쓸 수 있음
        if d["noise"].get("n0_fill") == "gold_only":
            d["noise"].pop("n0_fill")
        if not d["step_limits"]:
            d.pop("step_limits")
        if not d["s3r_reuse"]:
            d.pop("s3r_reuse")
        if d["items"].get("split") is None:
            d["items"].pop("split", None)
        raw = json.dumps(d, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def parse_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw)
    items = ItemSelection(**(raw.pop("items", None) or {}))
    noise = NoiseConfig(**(raw.pop("noise", None) or {}))
    meta = {k: ModelMeta(**(v or {})) for k, v in (raw.pop("model_meta", None) or {}).items()}
    conditions = {str(k): [str(n) for n in v] for k, v in (raw.pop("conditions", None) or {}).items()}
    return ExperimentConfig(conditions=conditions, items=items, noise=noise, model_meta=meta, **raw)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return parse_experiment_config(yaml.safe_load(f))


@dataclass(frozen=True)
class RunSpec:
    model: str
    structure: str
    noise: str
    rep: int
    qid: str
    dataset: str

    @property
    def run_key(self) -> str:
        # structures.base.Ctx.run_key 와 같은 모양
        return f"{self.dataset}|{self.qid}|{self.model}|{self.structure}|{self.noise}|r{self.rep}"


@dataclass
class Plan:
    runs: list[RunSpec]
    skipped: list[dict]   # 모델이 지원하지 않아 뺀 (모델, 구조) 조합

    def summary(self) -> dict[str, Any]:
        by_model: dict[str, int] = {}
        by_cond: dict[str, int] = {}
        for r in self.runs:
            by_model[r.model] = by_model.get(r.model, 0) + 1
            key = f"{r.structure}/{r.noise}"
            by_cond[key] = by_cond.get(key, 0) + 1
        return {"n_runs": len(self.runs), "by_model": by_model, "by_condition": by_cond, "skipped": self.skipped}


def expand_plan(cfg: ExperimentConfig, items: Iterable[dict], can_think: dict[str, bool]) -> Plan:
    """(모델 × 구조 × 잡음 × 반복 × 문항) 목록. 순서: 모델 → 구조 → 잡음 → 반복 → 문항."""
    items = list(items)
    runs: list[RunSpec] = []
    skipped: list[dict] = []
    for m in cfg.models:
        for s in STRUCTURES:              # 구조 순서는 STRUCTURES 기준 (설정 파일 순서와 무관)
            if s not in cfg.conditions:
                continue
            if s in BUDGET_STRUCTURES and not can_think.get(m, False):
                skipped.append({"model": m, "structure": s, "reason": "thinking_control=none"})
                continue
            for n in cfg.conditions[s]:
                for rep in range(1, cfg.reps + 1):
                    for it in items:
                        runs.append(RunSpec(m, s, n, rep, it["qid"], it.get("dataset", cfg.dataset)))
    return Plan(runs, skipped)
