# 결정 004. OpenRouter 모델 교체 (Qwen3 8B → Qwen3 32B)

- 상태: 결정 (2026-12-19, 사용자 선택)
- 관련 단계: 5단계 파일럿 준비
- 설정: `configs/models.yaml` 의 `qwen3-8b` 항목을 `qwen3-32b` 로 교체

## 배경

- 계획한 OpenRouter 모델: `qwen/qwen3-8b` · `qwen/qwen3-14b` · `google/gemma-3-12b-it`
- `qwen/qwen3-8b`: 2026-11-08 이후 OpenRouter 제공자 없음 (모델 페이지 표시) → 사용 불가

## 비교한 대안

| 대안 | 장점 | 단점 |
|---|---|---|
| **Qwen3 32B (선택)** | 같은 Qwen3 계열 · thinking 끄기 지원, 모델 범위 4B~32B로 확대, BenchAgent에서 구조 효과가 뒤집힌 모델 | 8B 자리가 빠짐 (vLLM 4B · 14B 와 함께 봐야 함) |
| Qwen3 14B만 사용 | 추가 설정 없음 | 생성 모델 하나 감소 |
| Qwen3 8B를 RunPod vLLM 으로 | 설계 그대로 | GPU 대여 필요 |
| Qwen3 30B-A3B | 같은 계열 | MoE 라 크기 비교가 흐려짐, 제공자 1곳 |

## 제공 상태 (OpenRouter 페이지 · 엔드포인트 정보, 2026-12-19 확인)

| 제공자 | 양자화 | 입력 / 출력 ($ / 1M 토큰) | 문맥 | reasoning 파라미터 |
|---|---|---|---|---|
| DeepInfra | fp8 | 0.08 / 0.28 | 40,960 | 지원 |
| Tenstorrent | fp8 | 0.14 / 0.40 | 20,000 | 지원 |
| SiliconFlow | fp8 | 0.14 / 0.57 | 131,072 | 지원 |

- 결정 002 기준 최대 입력 + 출력 약 14,700 토큰 → 세 제공자 문맥 안
- 엔드포인트 정보는 저장된 사본(2026-10-26) 기준 → 첫 실제 호출에서 `reasoning.enabled=false` 동작 확인 필요

## 예상 비용 (1차 파일럿 전체, 어림값)

- 범위: KCL 282문항 × S0 · S1 · S2 · S3 · S1-B · S2-B × N0 · N1 · N2
- 토큰: 결정 002 · 003 평균으로 어림 → 모델당 입력 약 98M · 출력 약 6M
- Qwen3 32B 약 $10 (비싼 제공자로 가면 약 $19), Qwen3 14B 약 $13, Gemma 3 12B 약 $4 (S1-B · S2-B 없음)
- 스모크 테스트 (10문항, S0~S3, N1): 모델당 약 $0.1
- 재시도 · 형식 재시도로 약 20% 늘 수 있음

## 남은 확인

- **제공자 고정 여부**: OpenRouter 가 요청마다 다른 제공자로 보낼 수 있음. Qwen3 14B 는 NextBit(int4) · DeepInfra(fp8) 처럼 양자화가 달라 결과가 흔들릴 수 있음 → 파일럿 전 제공자 고정(`provider.order`, `allow_fallbacks: false`) 검토
  - → [결정 006](006_provider_pinning.md)에서 Qwen3 두 모델을 DeepInfra fp8 로 고정 (2026-12-26)
- **토크나이저**: `Qwen/Qwen3-32B` 는 usage 가 없을 때만 씀 (Qwen3 계열 토크나이저 공통)
