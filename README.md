# ko-rag-lift

한국어 문서 QA에서 RAG와 멀티 에이전트 구조가 정확도에 얼마나 기여하는지(lift) 측정하는 개인 연구 프로젝트입니다.

> 진행 중: 현재 파이프라인 구현 단계이며, 실험 결과는 아직 없습니다.

## 비교하는 구조

| 코드 | 구조 | 호출 수 |
|---|---|---|
| S0 | 근거 없이 바로 답변 | 1 |
| S1 | 검색 근거 8개 + 질문 → 답변 (기본 RAG) | 1 |
| S2 | 검색어 생성 → 검색 → 충분성 판단을 최대 3턴 반복 (에이전트형 RAG) | 2~4 |
| S3 | 계획 → 하위 질문별 검색 · 초안 → 선택 → 합성 → 검증 (멀티 에이전트) | 약 5~7 |
| S1-B, S2-B | S1 · S2에 thinking 을 켜고 출력 총량을 약 2,000 토큰으로 맞춘 비교용 변형 | 1 / 2~4 |

구현 세부와 대체 규칙: [결정 003](docs/decisions/003_structure_details.md), 프롬프트: `prompts/v1/` (고정본, [설명](prompts/README.md))

근거 잡음 조건: N0(정답 근거만), N1(실제 검색 상위 8개), N2(N1 + 방해 조각 5개)

lift = Acc(구조) − Acc(S1), 같은 모델 · 같은 잡음 조건 기준, 문항 bootstrap 95% 신뢰구간

## 데이터

- 1차 파일럿: [KCL MCQA](https://huggingface.co/datasets/lbox/kcl) (`lbox/kcl`, CC BY-NC 4.0)
- 2차 파일럿(예정): [Allganize RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO) 공공 도메인

데이터 원문과 실행 결과는 이 저장소에 포함하지 않습니다. 코드를 실행하면 Hugging Face에서 내려받습니다.

## 설치

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env   # API 키는 .env 에만 입력
.venv\Scripts\python -m pytest
```

## 실행 · 채점

실험 설정은 `configs/experiments/` 에 있습니다. 기본은 모의 모델이라 API 를 부르지 않고, `--live` 를 줘야 실제 모델을 부릅니다. 세부: [결정 005](docs/decisions/005_runner_scoring.md)

```powershell
# 실행 목록만 보기
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml --plan-only
# 모의 모델로 끝까지 돌려 보기 → outputs\runs\smoke_kcl-mock\
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml
# 실제 API (비용 발생, 실행 전 확인) → outputs\runs\smoke_kcl\
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml --live --models qwen3-32b
# 채점 · lift 분석 → outputs\runs\smoke_kcl\analysis\report.md
.venv\Scripts\python scripts\score_run.py outputs\runs\smoke_kcl
```

중단되거나 오류가 난 뒤에는 같은 명령을 다시 실행하면 남은 실행만 돌립니다.

## 폴더 구조

```
configs/      모델 · 실험 설정
prompts/      구조별 프롬프트 (버전별 폴더)
rag_lift/     data · retrieval · llm · structures · runner · scoring · analysis
scripts/      인덱스 생성 · 실행 · 채점 · 보고서
tests/
data/         (git 제외)
outputs/      (git 제외)
```
