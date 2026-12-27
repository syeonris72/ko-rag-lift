"""모의 실행 기록 → 실제 실행 비용 추정 (네트워크 · 비용 없음).

  python scripts/estimate_cost.py outputs/runs/pilot2_allganize-mock outputs/runs/pilot_t0-mock

- 입력 토큰: 모의 실행이 만든 실제 요청을 Qwen3 토크나이저로 셈 (Gemma 는 1차 파일럿 비율로 보정)
  S3 · S3-R 은 모의 초안이 짧아, 1차 파일럿 출력만큼 입력에 더함
- 출력 토큰: 1차 파일럿 평균 (configs/prices.yaml)
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))

import yaml  # noqa: E402

from rag_lift.llm import load_models_config  # noqa: E402

TOKENIZER = os.getenv("COST_TOKENIZER", "Qwen/Qwen3-8B")


def main() -> None:
    from transformers import AutoTokenizer

    P = yaml.safe_load((ROOT / "configs" / "prices.yaml").read_text(encoding="utf-8"))
    models = load_models_config(ROOT / "configs" / "models.yaml").models
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    krw = P["usd_krw"]
    for run in map(Path, sys.argv[1:]):
        texts, keys = [], []
        for line in open(run / "calls.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["ok"]:
                _, _, model, structure, *_ = r["run_key"].split("|")
                texts.append("\n".join(str(m["content"]) for m in r["request"]["messages"]))
                keys.append((model, structure, r["run_key"]))
        lens = [len(x) + 12 for x in tok(texts, add_special_tokens=False)["input_ids"]]
        n_in: Counter = Counter()
        runs = defaultdict(set)
        for (m, s, rk), n in zip(keys, lens):
            n_in[m, s] += n
            runs[m, s].add(rk)
        print(f"\n## {run.name}\n| 모델 | 실행 | 입력 토큰 | 출력 토큰 | 비용 |\n|---|---|---|---|---|")
        lo = hi = 0.0
        for m in dict.fromkeys(k[0] for k in keys):
            name = models[m].name
            i = o = n = 0
            for (mm, s), v in n_in.items():
                if mm == m:
                    k = len(runs[m, s])
                    out = P["output_tokens"][s] * k
                    i, o, n = i + v + (out if s.startswith("S3") else 0), o + out, n + k
            i *= P["input_token_ratio"].get(name, 1.0)
            if models[m].backend == "vllm":
                g = P["gpu"]
                tin, tout = g["throughput"][name]
                h = (i / tin + o / tout) / 3600
                a = h * g["run_factor"][0] + g["setup_hours_per_model"][0] + g["measure_hours_per_model"][0]
                b = h * g["run_factor"][1] + g["setup_hours_per_model"][1] + g["measure_hours_per_model"][1]
                lo, hi = lo + a * g["usd_per_hour"], hi + b * g["usd_per_hour"]
                cost = f"{a:.2f}~{b:.2f}시간, ${a * g['usd_per_hour']:.2f}~{b * g['usd_per_hour']:.2f}"
            else:
                p = P["api"][name]
                c = (i * p["input"] + o * p["output"]) / 1e6 * P["billing_factor"]
                lo, hi = lo + c, hi + c * P["retry_margin"]
                cost = f"${c:.2f} (여유 포함 ${c * P['retry_margin']:.2f})"
            print(f"| {m} | {n} | {i:,.0f} | {o:,.0f} | {cost} |")
        print(f"\n합계 ${lo:.2f}~{hi:.2f} (약 {lo * krw:,.0f}~{hi * krw:,.0f}원)")


if __name__ == "__main__":
    main()
