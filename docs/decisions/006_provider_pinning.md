# 결정 006. OpenRouter 제공자 고정 (Qwen3 → DeepInfra fp8, Gemma 3 → DeepInfra bf16)

- 상태: 결정 (2026-12-26, 사용자 선택)
- 관련 단계: 6단계 스모크 테스트 · 1차 파일럿 준비
- 설정: `configs/models.yaml` 의 `provider`
- 코드: `rag_lift/llm/config.py`, `rag_lift/llm/client.py`, `rag_lift/structures/base.py`, `rag_lift/runner/runner.py`
- 이슈: #7

## 배경

- 결정 004 "남은 확인": OpenRouter 는 요청마다 다른 제공자로 보낼 수 있음
- Qwen3 14B 는 제공자마다 양자화가 다름 (NextBit int4, DeepInfra fp8) → 같은 모델 이름이라도 결과가 흔들릴 수 있음
- 고정하지 않으면 lift 차이에 "제공자 · 양자화 차이"가 섞임

## 비교한 대안

| 대안 | 장점 | 단점 |
|---|---|---|
| **DeepInfra fp8 고정 (선택)** | Qwen3 14B · 32B 를 같은 제공자 · 같은 양자화로 돌림, 결정 004 기준 가장 싼 제공자 | DeepInfra 가 내려가면 실행이 멈춤 (다른 제공자로 넘어가지 않음) |
| 고정하지 않음 | 설정 변경 없음, 제공자 장애에 강함 | 요청마다 양자화가 섞일 수 있음 |
| 처음부터 RunPod vLLM (BF16) | 블로그 2편 전략 A 와 같음, 서빙 조건 완전 통제 | GPU 대여 필요, 1차 파일럿 비용 · 준비 증가 |

## 내용

| 모델 | provider |
|---|---|
| qwen3-32b | `order: [deepinfra]`, `quantizations: [fp8]`, `allow_fallbacks: false` |
| qwen3-14b | 같음 |
| gemma3-12b | `order: [deepinfra]`, `quantizations: [bf16]`, `allow_fallbacks: false` (스모크 뒤 추가, 아래) |
| vLLM 모델 | 해당 없음 (`provider` 는 openrouter 백엔드에서만 허용) |

- 요청: `extra_body.provider` 로 그대로 보냄 (thinking 끄기 `reasoning` 과 함께)
- 기록
  - 호출 로그: `provider_pin` (보낸 설정), `served_provider` (OpenRouter 응답의 `provider`)
  - 실행 결과: `served_providers` (그 실행에서 응답한 제공자 목록, 중복 없이)
  - `manifest.json` 모델 항목에 `provider` 포함 → 고정 설정이 다른 결과가 한 폴더에 섞이지 않음
- 주의: 이 변경 전에 만든 실행 폴더(모의 실행 포함)에 이어서 돌리면 모델 항목이 달라 실행이 막힘 → 새 이름(`--name`)으로 실행

## 스모크 결과와 Gemma 고정 (2026-12-26, 사용자 선택)

- Qwen3 14B · 32B: 212회 모두 DeepInfra 응답, thinking 끈 호출의 추론 토큰 0
- Gemma 3 12B (고정 전): 111회 중 109회 DeepInfra, 2회 NextBit → bf16 과 int4 가 섞임
- Gemma 제공자 (2026-12-26 확인)

| 제공자 | 양자화 | 입력 / 출력 ($ / 1M 토큰) |
|---|---|---|
| **DeepInfra (선택)** | bf16 | 0.05 / 0.15 |
| NextBit | int4 | 0.35 / 0.45 |

- Qwen3(fp8)와 양자화가 다름: DeepInfra 의 Gemma 는 bf16 만 있음. lift 는 같은 모델 안에서 비교하므로 구조 효과에는 섞이지 않지만, 모델 간 차이(H2)에는 양자화 차이가 함께 들어감
- 고정 전 스모크 폴더(`smoke_kcl`)에는 이어서 돌릴 수 없음 → 다시 돌릴 때는 새 이름(`--name`)

## 남은 확인

- Gemma 고정 뒤 첫 실제 호출에서 `served_provider` 가 DeepInfra 인지 확인
- 제공자 이름 · 가격은 2026-12-19 확인값 (결정 004). 실행 직전 OpenRouter 모델 페이지에서 DeepInfra 제공 여부 다시 확인
- DeepInfra 가 없어지면 이 결정을 다시 열고, 다른 제공자로 바꾼 결과는 새 실행 폴더에 따로 쌓기
