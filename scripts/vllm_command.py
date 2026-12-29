"""RunPod Pod 에 넣을 이미지 · 시작 명령 출력 (GPU 를 빌리거나 접속하지 않음).

  .venv\\Scripts\\python scripts\\vllm_command.py qwen3-4b-vllm
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_lift.llm import load_models_config  # noqa: E402
from rag_lift.llm.serving import load_serving, serve_args  # noqa: E402


def main() -> None:
    serving = load_serving(ROOT / "configs" / "vllm_serving.yaml")
    models = load_models_config(ROOT / "configs" / "models.yaml")
    print(f"Container Image: {serving['image']}")
    for alias in sys.argv[1:] or serving["models"]:
        print(f"\n[{alias}] Container Start Command:\n{serve_args(serving, alias, models.model(alias).name)}")


if __name__ == "__main__":
    main()
