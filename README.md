# 한국어 문서 QA에서 RAG와 멀티 에이전트 구조의 정확도 기여 정도(lift) 측정 연구

같은 모델 · 같은 문항에서 구조만 바꿔, RAG와 에이전트 구조가 정확도를 얼마나 올리는지 측정합니다.

> **진행 상황**: 1차 파일럿(KCL MCQA 282문항), 2차 파일럿(Allganize 공공 47문항), 본 실험 T1(7개 모델, KCL 282문항) 실행 완료, 결과 정리 중. 공개한 실험 결과는 아직 없습니다.
> 남은 일정은 [마일스톤](https://github.com/syeonris72/ko-rag-lift/milestones)과 [이슈](https://github.com/syeonris72/ko-rag-lift/issues)에서 관리합니다.

## 실험 설계

**lift = Acc(구조) − Acc(S1)**, 같은 모델 · 같은 잡음 조건 기준, 문항 bootstrap 95% 신뢰구간

### 비교하는 구조

| 코드 | 구조 | 호출 수 |
|---|---|---|
| S0 | 근거 없이 바로 답변 | 1 |
| S1 | 검색 근거 8개 + 질문 → 답변 (기본 RAG, 기준선) | 1 |
| S2 | 검색어 생성 → 검색 → 충분성 판단을 최대 3턴 반복 (에이전트형 RAG) | 2~4 |
| S3 | 계획 → 하위 질문별 검색 · 초안 → 선택 → 합성 → 검증 (멀티 에이전트) | 약 5~7 |
| S3-R | S3에서 검증을 빼고 종합 근거를 12,000자까지 채운 수정판 ([결정 009](docs/decisions/009_t0_pilot2.md)) | 약 4~6 |
| S1-B, S2-B | S1 · S2에 thinking을 켜고 출력 총량을 2,000 토큰으로 묶은 비교용 변형 | 1~2 / 2~4 |

호출 수는 형식 재시도를 뺀 값입니다. 모든 모델에 같은 프롬프트(`prompts/v1/`, [고정본](prompts/README.md))를 씁니다.

### 근거 잡음 조건

| 코드 | 모델에 주는 근거 |
|---|---|
| N0 | 정답 근거만 |
| N1 | 실제 검색 상위 8개 (BGE-M3) |
| N2 | N1 + 방해 조각 5개 |

### 1차 파일럿 모델

| 모델 | 제공자 (OpenRouter) | S1-B · S2-B |
|---|---|---|
| Qwen3 32B | DeepInfra fp8 | 실행 |
| Qwen3 14B | DeepInfra fp8 | 실행 |
| Gemma 3 12B | DeepInfra bf16 | 제외 (thinking 모드 없음) |

## 데이터

| 단계 | 데이터 | 라이선스 |
|---|---|---|
| 1차 파일럿 | [KCL MCQA](https://huggingface.co/datasets/lbox/kcl) (`lbox/kcl`), 282문항 | CC BY-NC 4.0 |
| 2차 파일럿 (준비 중) | [Allganize RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO) 공공 도메인, 47문항 | MIT (원문 PDF는 각 기관 게시물) |

데이터 원문과 실행 결과는 저장소에 포함하지 않습니다. 아래 준비 단계를 실행하면 Hugging Face에서 내려받습니다.

## 시작하기

Python 3.10 이상이 필요합니다. 명령은 Windows PowerShell 기준입니다.

### 1. 설치

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

### 2. 데이터 · 검색 인덱스 준비

```powershell
.venv\Scripts\python scripts\prepare_kcl.py
.venv\Scripts\python scripts\build_index.py
```

2차 파일럿 데이터는 각 기관의 원문 PDF까지 내려받습니다.

```powershell
.venv\Scripts\python scripts\prepare_allganize.py --download
.venv\Scripts\python scripts\build_index.py --passages data\processed\allganize_public_passages.jsonl --out data\index\allganize_public_bge-m3
```

임베딩은 기본으로 CPU에서 계산합니다. GPU가 있으면 `build_index.py`에 `--device cuda`를 붙입니다.

### 3. 모의 실행 (비용 없음)

```powershell
# 실행 목록만 보기
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml --plan-only
# 모의 모델로 끝까지 실행 → outputs\runs\smoke_kcl-mock\
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml
```

### 4. 실제 실행 (API 비용 발생)

`.env.example`을 `.env`로 복사하고 `OPENROUTER_API_KEY`를 입력합니다. 실행기에는 금액 상한이 없으므로 OpenRouter 키에 사용 한도를 걸어 두세요.

```powershell
copy .env.example .env
# 실행 전에 확인을 받음 → outputs\runs\smoke_kcl\
.venv\Scripts\python scripts\run_experiment.py configs\experiments\smoke_kcl.yaml --live --models qwen3-32b
# 채점 · lift 분석 → outputs\runs\smoke_kcl\analysis\report.md
.venv\Scripts\python scripts\score_run.py outputs\runs\smoke_kcl
```

중단되거나 오류가 나면 같은 명령을 다시 실행합니다. 끝난 실행은 건너뛰고 남은 것만 돌립니다.

## 실험 설정

| 설정 (`configs/experiments/`) | 용도 |
|---|---|
| `smoke_kcl.yaml` | 스모크 테스트: 10문항, S0~S3, N1 |
| `pilot1_kcl.yaml` | 1차 파일럿: 282문항, 모든 구조, N0~N2 |
| `pilot_t0.yaml` | GPU 파일럿 T0: 30문항, vLLM 3모델 ([실행 절차](docs/runpod.md)) |
| `smoke_allganize.yaml`, `pilot2_allganize.yaml` | 2차 파일럿: Allganize 공공 서술형, 채점은 `judge_run.py` |
| `s3_replay_kcl.yaml` | S3 확인 실험: 저장된 S3 기록으로 종합 · 검증만 다시 실행, `run_replay.py` · `score_replay.py` 사용 ([결정 008](docs/decisions/008_s3_replay.md)) |
| `smoke_budget_*.yaml`, `smoke_s2b_query_off.yaml` | S1-B · S2-B 출력 상한 시험 ([결정 007](docs/decisions/007_per_model_budget.md)) |

모델과 제공자 설정은 [`configs/models.yaml`](configs/models.yaml)에 있습니다.

## 결정 기록

설계에서 바꾼 점과 그 근거는 [`docs/decisions/`](docs/decisions/README.md)에 남깁니다.

| 주제 | 문서 |
|---|---|
| 검색 · 근거 구성 | [001 리랭커](docs/decisions/001_reranker.md) · [002 N2 문맥 상한](docs/decisions/002_n2_context_cap.md) |
| 구조 구현 · 출력 예산 | [003 구조 세부](docs/decisions/003_structure_details.md) · [007 예산 변형](docs/decisions/007_per_model_budget.md) |
| 모델 · 제공자 | [004 모델 교체](docs/decisions/004_model_swap_qwen3_32b.md) · [006 제공자 고정](docs/decisions/006_provider_pinning.md) |
| 실행 · 채점 | [005 실행기 · 채점](docs/decisions/005_runner_scoring.md) · [009 T0 · 2차 파일럿](docs/decisions/009_t0_pilot2.md) |

## 폴더 구조

```
configs/      모델 · 실험 설정
docs/         결정 기록
prompts/      구조별 프롬프트 (버전별 폴더)
rag_lift/     data · retrieval · llm · structures · runner · scoring · analysis
scripts/      데이터 준비 · 인덱스 생성 · 실행 · 채점
tests/
data/         (git 제외)
outputs/      (git 제외)
```
