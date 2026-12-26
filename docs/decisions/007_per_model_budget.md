# 결정 007. 예산 변형 출력 상한을 모델별 S3 평균으로

- 상태: 결정 (2026-12-26, 사용자 선택). 값은 스모크 테스트 뒤에 채움
- 관련 단계: 6단계 스모크 테스트 → 1차 파일럿
- 설정: 실험 설정의 `budget_output` (예: `configs/experiments/pilot1_kcl.yaml`)
- 코드: `rag_lift/runner/config.py`, `rag_lift/runner/runner.py`, `rag_lift/analysis/budget.py`, `scripts/s3_budget.py`
- 이슈: #9

## 배경

- S1-B · S2-B 의 출력 상한 2,000 토큰은 설계서의 "S3 평균 출력" 추정치 (결정 003 4절)
- H5 는 "S3 만큼 출력할 여유를 줘도 S3 가 앞서는지"를 보는 가설 → 상한이 실제 S3 출력과 다르면 비교가 공정하지 않음
- S3 출력량은 모델마다 다를 수 있음

## 비교한 대안

| 대안 | 장점 | 단점 |
|---|---|---|
| **모델별 S3 평균 (선택)** | 모델마다 S3 와 같은 출력량으로 H5 비교 | 모델별 설정 필요 (이번에 추가) |
| 모든 모델 공통 값 하나 | 설정 한 줄 | 모델마다 S3 출력량과 어긋남 |
| 2,000 그대로 | 바로 실행 가능 | 실제 S3 출력과 다르면 예산 비교가 공정하지 않음 |

## 내용

- 실험 설정 `budget_output: {모델: 토큰}` → 그 모델의 S1-B · S2-B 출력 상한(thinking 포함)
  - 없는 모델은 기본값 2,000 (`BudgetConfig.total_output`)
  - 답 몫(`answer_reserve` 512) · S2-B 추가 검색 기준(`min_call` 1,024)은 그대로
- 실행 결과의 `budget.total` 에 실제로 쓴 상한이 남음
- `budget_output` 은 설정 해시에 들어감 → 값이 다른 결과는 한 폴더에 섞이지 않음

## 값 정하는 순서

1. 스모크 테스트 실행 (10문항, S0~S3, N1)
2. `python scripts/s3_budget.py outputs/runs/smoke_kcl` → 모델별 S3 평균 출력(단계 전부 합한 출력 토큰)과 `budget_output` 값(10 단위 올림)
3. thinking 을 켤 수 있는 모델(Qwen3)만 `pilot1_kcl.yaml` 에 붙임. Gemma 3 는 S1-B · S2-B 를 돌리지 않음
4. 이 문서에 값과 표본 수를 적고 1차 파일럿 실행

## 한계

- 스모크는 N1 · 10문항뿐 → N0 · N2 에서 S3 출력량이 다르면 잡음 조건별로는 조금 어긋남
- S3 평균이 `min_call` 1,024 에 가까우면 S2-B 의 추가 검색이 거의 없을 수 있음 → 값이 나오면 함께 확인
