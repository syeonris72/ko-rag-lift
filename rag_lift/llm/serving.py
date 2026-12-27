"""vLLM 서빙: RunPod 시작 명령 만들기, 실행 전 서버 확인."""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import yaml

try:  # openai 3.x 는 httpx2, 2.x 이하는 httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

MIN_MODEL_LEN = 16384


class ServerCheckError(RuntimeError):
    """서버가 없거나, 다른 모델이거나, 인증 없이 열려 있음."""


def load_serving(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def serve_args(serving: dict[str, Any], alias: str, model_name: str) -> str:
    """이미지 ENTRYPOINT(vllm serve) 뒤에 붙일 인자. API 키는 넣지 않음 (환경변수 VLLM_API_KEY)."""
    m = serving["models"][alias]
    args = [model_name, "--revision", m["revision"], "--tokenizer-revision", m["revision"]]
    for k, v in serving["common"].items():
        args += [f"--{k}", str(v)]
    args += [f"--{f}" for f in m.get("flags", [])]
    return shlex.join(args)


def check_server(base_url: str, api_key: str, model_name: str, *, min_len: int = MIN_MODEL_LEN,
                 timeout: float = 20.0) -> dict[str, Any]:
    """/v1/models 로 확인 (생성 없음): 연결 · 모델 이름 · 문맥 길이 · 키 없이 접근이 막히는지."""
    base = base_url.rstrip("/")
    try:
        with httpx.Client(timeout=timeout) as c:
            r = c.get(f"{base}/models", headers={"Authorization": f"Bearer {api_key}"})
            if r.status_code != 200:
                raise ServerCheckError(f"HTTP {r.status_code} (502 는 모델 로딩 중, 401 은 VLLM_API_KEY 불일치)")
            served = {m["id"]: m for m in r.json()["data"]}
            open_access = c.get(f"{base}/models").status_code == 200
            v = c.get(f"{base.removesuffix('/v1')}/version")
    except httpx.HTTPError as e:
        raise ServerCheckError(f"연결 실패 ({type(e).__name__})") from e
    if model_name not in served:
        raise ServerCheckError(f"서버에 뜬 모델 {sorted(served)} ≠ 실험 모델 {model_name}")
    n = served[model_name].get("max_model_len")
    if n is not None and n < min_len:
        raise ServerCheckError(f"max_model_len {n} < {min_len}")
    if open_access:
        raise ServerCheckError("API 키 없이 접근됨 → Pod 환경변수 VLLM_API_KEY 를 설정하고 다시 띄울 것")
    return {"model": model_name, "max_model_len": n,
            "vllm": v.json().get("version") if v.status_code == 200 else None}
