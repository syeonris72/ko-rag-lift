"""실험 실행기: 실행 목록을 돌려 구조 결과를 JSONL 로 남김.

출력 폴더 (outputs/runs/<이름>/)
- manifest.json  : 설정 · 프롬프트 해시 · 모델 이름 · 모드(mock/live) · git 커밋. 이어서 실행할 때 같은 실험인지 확인
- results.jsonl  : 실행 1건 = 1줄 (StructureResult + run_key · 시각)
- errors.jsonl   : 재시도 후에도 실패한 실행 (다시 실행하면 이것만 다시 돌림)
- calls.jsonl    : 호출 로그 (LLMClient 가 씀, 재시도 포함)

이어서 실행: results.jsonl 에 있는 run_key 는 건너뜀 → 중단 · 오류 후 같은 명령을 다시 실행하면 됨
안전장치
- 실제 API 는 mode="live" 일 때만 (스크립트에서 --live 를 줘야 함). 기본은 모의 모델
- mock 결과와 live 결과는 같은 폴더에 섞이지 않음 (manifest 의 mode 비교)
- 연속 오류가 max_consecutive_errors 번이면 중단 (키 오류 · 잔액 부족에서 헛호출 방지)
- 실행 전 프롬프트 고정본 해시 확인 (설계서 3.3)
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
import traceback
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..llm.config import supports_thinking
from ..structures import Ctx, PromptSet, Run, run_structure
from ..structures.base import BudgetConfig, StepLimits
from ..structures.parsing import PARSER_VERSION
from ..structures.replay import run_s3r_reuse
from .config import REUSE_STRUCTURES, ExperimentConfig, Plan, RunSpec, expand_plan

MODES = ("mock", "live")
RESULTS = "results.jsonl"
ERRORS = "errors.jsonl"
CALLS = "calls.jsonl"
MANIFEST = "manifest.json"


class RunAborted(RuntimeError):
    """연속 오류로 실행을 멈춤."""


class ManifestMismatch(RuntimeError):
    """같은 출력 폴더에 다른 설정의 결과가 있음."""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # 강제 종료로 마지막 줄이 잘린 경우 → 그 실행은 다시 돌림
                continue
    return out


def git_state(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "rag_lift", "prompts", "configs"],
                               cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": commit, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunSummary:
    planned: int
    already_done: int
    attempted: int = 0
    ok: int = 0
    errors: int = 0
    waiting: int = 0        # 재사용할 S3 기록이 없어 이번에 돌리지 않은 S3-R
    aborted: str | None = None
    elapsed_s: float = 0.0
    skipped: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ExperimentRunner:
    def __init__(
        self,
        cfg: ExperimentConfig,
        items: list[dict],
        factory: Any,                 # LLMFactory (logger 는 out_dir/calls.jsonl 로 만들어 둘 것)
        builder: Any,                 # retrieval.noise.ContextBuilder 또는 같은 build() 를 가진 객체
        prompts: PromptSet,
        out_dir: str | Path,
        *,
        mode: str = "mock",
        limits: StepLimits | None = None,
        budget: BudgetConfig | None = None,
        repo_root: Path | None = None,
        check_prompts: bool = True,
        texts: dict[str, str] | None = None,   # 조각 본문 (pid → text). s3r_reuse 일 때만 필요
    ):
        if mode not in MODES:
            raise ValueError(f"mode 는 {MODES} 중 하나")
        if cfg.s3r_reuse and texts is None:
            raise ValueError("s3r_reuse 에는 조각 본문(texts)이 필요함")
        self.cfg = cfg
        self.texts = texts
        self._s3: dict[str, dict] = {}         # S3 기록 (run_key → 결과), s3r_reuse 일 때만 채움
        self.items = {it["qid"]: it for it in items}
        self.item_order = [it["qid"] for it in items]
        self.factory = factory
        self.builder = builder
        self.prompts = prompts
        self.out = Path(out_dir)
        self.mode = mode
        self.limits = limits or StepLimits()
        self.budget = budget or BudgetConfig()
        self.repo_root = repo_root
        self.check_prompts = check_prompts
        self._clients: dict[str, Any] = {}

    # ------------------------------------------------------------------ 준비
    def client(self, alias: str):
        if alias not in self._clients:
            self._clients[alias] = self.factory.get(alias)
        return self._clients[alias]

    def can_think(self) -> dict[str, bool]:
        return {m: supports_thinking(self.factory.config.model(m)) for m in self.cfg.models}

    def plan(self) -> Plan:
        return expand_plan(self.cfg, [self.items[q] for q in self.item_order], self.can_think())

    def manifest(self) -> dict[str, Any]:
        models = {}
        for m in self.cfg.models:
            spec = self.factory.config.model(m)
            models[m] = {"name": spec.name, "backend": spec.backend, "thinking_control": spec.thinking_control,
                         "provider": spec.provider}
        return {
            "experiment": self.cfg.name,
            "mode": self.mode,
            "config_fingerprint": self.cfg.fingerprint(),
            "prompt_version": self.prompts.version,
            "prompt_fingerprint": self.prompts.fingerprint(),
            "models": models,
            "n_items": len(self.items),
            "item_qids_sha1": _qids_hash(self.item_order),
            "parser_version": PARSER_VERSION,
            "limits": self.limits.__dict__,
            "budget": self.budget.__dict__,
            "config": self.cfg.to_dict(),
        }

    # 이어서 실행할 때 반드시 같아야 하는 항목
    _MUST_MATCH = ("mode", "config_fingerprint", "prompt_fingerprint", "item_qids_sha1", "limits", "budget",
                   "parser_version")

    def prepare(self) -> None:
        # 실제 실행은 고정본만. 모의 실행은 고정 전(MANIFEST 없음) 프롬프트도 점검할 수 있게 함
        if self.check_prompts and not (self.mode == "mock" and self.prompts.frozen_manifest() is None):
            self.prompts.check_frozen()
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / MANIFEST
        cur = self.manifest()
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            diff = [k for k in self._MUST_MATCH if old.get(k) != cur.get(k)]
            # 같은 별칭의 모델은 실제 모델 이름 · 백엔드 · thinking 방식이 같아야 함 (새 모델 추가는 허용)
            old_models = old.get("models", {})
            diff += [f"models.{m}" for m, spec in cur["models"].items() if m in old_models and old_models[m] != spec]
            if diff:
                raise ManifestMismatch(
                    f"{self.out} 에 다른 설정의 결과가 있음 (다른 항목: {diff}). 새 이름(--name)으로 실행할 것")
            old["models"] = {**old_models, **cur["models"]}
            old.setdefault("resumed_at", []).append(_now())
            old["git_resume"] = git_state(self.repo_root) if self.repo_root else None
            path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            cur["created_at"] = _now()
            cur["git"] = git_state(self.repo_root) if self.repo_root else None
            path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")

    def _repair_tail(self) -> None:
        """강제 종료로 마지막 줄이 줄바꿈 없이 잘렸으면 줄바꿈을 붙여, 새 결과가 잘린 줄에 이어 붙지 않게 함."""
        for name in (RESULTS, ERRORS):
            p = self.out / name
            if p.exists() and p.stat().st_size > 0:
                with open(p, "rb") as f:
                    f.seek(-1, 2)
                    last = f.read(1)
                if last != b"\n":
                    with open(p, "ab") as f:
                        f.write(b"\n")

    def done_keys(self) -> set[str]:
        return {r["run_key"] for r in read_jsonl(self.out / RESULTS) if "run_key" in r}

    def budget_for(self, model: str) -> BudgetConfig:
        """그 모델의 S1-B · S2-B 예산. 실험 설정 budget_output 에 있으면 출력 상한만 바꿈 (결정 007)."""
        total = self.cfg.budget_output.get(model)
        return self.budget if total is None else replace(self.budget, total_output=int(total))

    # ------------------------------------------------------------------ 실행
    async def _one(self, spec: RunSpec) -> dict:
        ctx = Ctx(
            llm=self.client(spec.model),
            builder=self.builder,
            prompts=self.prompts,
            run=Run(self.items[spec.qid], spec.noise, rep=spec.rep),
            structure=spec.structure,
            limits=self.limits,
            budget=self.budget_for(spec.model),
        )
        t0 = time.perf_counter()
        if self.reuses(spec):
            res = await run_s3r_reuse(ctx, self._s3[replace(spec, structure="S3").run_key], self.texts,
                                      verify=spec.structure == "S3-RV")
        else:
            res = await run_structure(ctx)
        rec = res.to_dict()
        rec["run_key"] = spec.run_key
        rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
        rec["finished_at"] = _now()
        return rec

    def reuses(self, spec: RunSpec) -> bool:
        return self.cfg.s3r_reuse and spec.structure in REUSE_STRUCTURES

    async def run(
        self,
        *,
        max_runs: int | None = None,
        on_progress: Callable[[RunSummary], None] | None = None,
    ) -> RunSummary:
        self.prepare()
        self._repair_tail()
        plan = self.plan()
        done = self.done_keys()
        pending = [r for r in plan.runs if r.run_key not in done]
        if max_runs is not None:
            pending = pending[:max_runs]
        summary = RunSummary(planned=len(plan.runs), already_done=len(plan.runs) - len(
            [r for r in plan.runs if r.run_key not in done]), skipped=plan.skipped)
        t_start = time.perf_counter()

        queue: asyncio.Queue[RunSpec] = asyncio.Queue()
        state = {"consecutive": 0}
        stop = asyncio.Event()

        def write(name: str, rec: dict) -> None:
            with open(self.out / name, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        async def worker() -> None:
            while not stop.is_set():
                try:
                    spec = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                summary.attempted += 1
                try:
                    rec = await self._one(spec)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # 실행 1건 실패 → 기록하고 계속
                    summary.errors += 1
                    state["consecutive"] += 1
                    write(ERRORS, {
                        "run_key": spec.run_key, "model": spec.model, "structure": spec.structure,
                        "noise": spec.noise, "rep": spec.rep, "qid": spec.qid,
                        "error_type": type(e).__name__, "error": str(e)[:1000],
                        "traceback": traceback.format_exc(limit=5)[-2000:], "at": _now(),
                    })
                    if state["consecutive"] >= self.cfg.max_consecutive_errors and not stop.is_set():
                        summary.aborted = (f"연속 오류 {state['consecutive']}건 "
                                           f"(마지막: {type(e).__name__}: {str(e)[:200]})")
                        stop.set()
                else:
                    summary.ok += 1
                    state["consecutive"] = 0
                    write(RESULTS, rec)
                if on_progress:
                    on_progress(summary)

        async def run_all(specs: list[RunSpec]) -> None:
            for r in specs:
                queue.put_nowait(r)
            n_workers = max(1, min(self.cfg.max_inflight_runs, len(specs) or 1))
            await asyncio.gather(*(worker() for _ in range(n_workers)))

        await run_all([r for r in pending if not self.reuses(r)])
        later = [r for r in pending if self.reuses(r)]
        if later and not stop.is_set():      # S3 가 모두 끝난 뒤 그 기록으로 S3-R 실행
            self._s3 = {r["run_key"]: r for r in read_jsonl(self.out / RESULTS) if r["structure"] == "S3"}
            ready = [r for r in later if replace(r, structure="S3").run_key in self._s3]
            summary.waiting = len(later) - len(ready)
            await run_all(ready)
        summary.elapsed_s = round(time.perf_counter() - t_start, 2)
        if summary.aborted:
            raise RunAborted(summary.aborted)
        return summary


def _qids_hash(qids: list[str]) -> str:
    import hashlib

    return hashlib.sha1("\n".join(qids).encode("utf-8")).hexdigest()[:16]
