# GPU 파일럿 T0 실행 절차 (RunPod)

> **비용 발생**: Pod 을 만드는 순간부터 삭제할 때까지 과금됩니다. 예상 비용을 확인하고 승인한 뒤에만 진행합니다.

## 1. 준비 (비용 없음)

1. 모의 실행으로 요청 기록 생성: `python scripts/run_experiment.py configs/experiments/pilot_t0.yaml`
2. 측정 스크립트 점검: `python scripts/measure_throughput.py qwen3-4b-vllm --fake`
3. Hugging Face 에서 [Gemma 3 12B](https://huggingface.co/google/gemma-3-12b-it) 라이선스 동의, 읽기 전용 토큰 발급
4. 서버용 API 키를 임의의 긴 문자열로 만들어 `.env` 의 `VLLM_API_KEY` 에 저장. RunPod 프록시 주소는 누구나 접속할 수 있어 키가 꼭 필요함
5. 시작 명령 출력: `python scripts/vllm_command.py`

## 2. Pod 생성 (과금 시작)

| 항목 | 값 |
|---|---|
| GPU | L40S 48GB × 1, Secure Cloud, On-Demand |
| Container Image · Start Command | `vllm_command.py` 출력 그대로 |
| CUDA 버전 | 13.2 이상 (vLLM v0.36.0 이미지 요구) |
| Container Disk / Volume | 20GB / 100GB, 마운트 `/workspace` |
| Expose HTTP Ports | 8000 |
| 환경변수 | `VLLM_API_KEY`, `HF_TOKEN` (RunPod Secrets 사용), `HF_HOME=/workspace/hf` |

- 화면에 표시되는 시간당 가격이 `configs/prices.yaml` 과 다르면 진행하기 전에 비용을 다시 계산
- `.env` 의 `VLLM_BASE_URL` 에 `https://<pod-id>-8000.proxy.runpod.net/v1` 입력

## 3. 모델마다 반복

Qwen3 4B → Qwen3 14B → Gemma 3 12B 순서입니다. 서버에는 한 번에 모델 하나만 띄웁니다.

```powershell
.venv\Scripts\python scripts\measure_throughput.py qwen3-4b-vllm
.venv\Scripts\python scripts\run_experiment.py configs\experiments\pilot_t0.yaml --live --models qwen3-4b-vllm
```

- 두 명령 모두 모델 이름 · 문맥 길이 · 인증을 먼저 확인하고, 맞지 않으면 요청을 보내지 않고 멈춤
- HTTP 502 는 보통 모델을 불러오는 중, 404 는 컨테이너가 바뀌는 중. Pod 로그에서 확인
- RunPod 프록시는 100초가 넘는 응답을 끊음(524). 자주 나오면 설정의 `concurrency` 를 낮춤
- 다음 모델: Pod 의 Edit 에서 Start Command 를 바꾸면 다시 시작됨. Gemma 로 바꿀 때는 `HF_TOKEN` 이 그대로 있는지 확인

- 자동 정지 시각을 걸어 두면 PC 가 꺼져도 GPU 요금이 멈춤. 정지 뒤에도 볼륨 요금은 나가므로 삭제는 따로 해야 함

## 4. 마무리 (과금 종료)

1. 결과는 처음부터 PC 의 `outputs/` 에 저장됨. `results.jsonl` 450줄 · `errors.jsonl` 확인
2. Pod **Terminate**. Stop 만 하면 볼륨 요금이 계속 나감
3. Pods · Storage 화면이 비었는지, Billing 의 실제 금액이 얼마인지 확인
4. `python scripts/score_run.py outputs/runs/pilot_t0`

## T1 에서 다른 점

- 설정은 `configs/experiments/t1_kcl.yaml`, 모델은 8개 (결정 010). 절차는 위와 같음
- Gemma 3 27B 는 L40S 에 올라가지 않아 A100 80GB Pod 을 따로 사용
- Gemma 3 1B · 4B · 27B 도 실행 전에 Hugging Face 에서 접근 권한 확인
- 모델마다 결과 1,410줄 (282문항 × 5구조). 「S3 기록이 없어 돌리지 않은 S3-R」 이 나오면 같은 명령을 다시 실행

## 검증 실험 1단계 (결정 012, 이슈 #27)

개발용 30문항 × 2모델(Qwen3 14B, Gemma 3 12B) × 데이터 2개. 설정은 `configs/experiments/validation_dev_koblex.yaml`, `validation_dev_kolongrag.yaml`.

### 1. 준비 (비용 없음, PC)

```powershell
# KoBLEX: GitHub 에서 원본 2개(약 100MB) 받고 변환. 개발용 30문항은 meta.split = dev
.venv\Scripts\python scripts\prepare_koblex.py --download
# Ko-LongRAG: 먼저 구조를 보고 configs/kolongrag.yaml 의 config · split · fields · revision 을 고친 뒤 변환
.venv\Scripts\python scripts\prepare_kolongrag.py --inspect
.venv\Scripts\python scripts\prepare_kolongrag.py
# 확인 항목 초안 → data/checklists/ (저장소에 올리지 않음)
.venv\Scripts\python scripts\make_checklist.py koblex
.venv\Scripts\python scripts\make_checklist.py kolongrag_multi
```

- KoBLEX 확인 항목은 정답 문장을 문장 단위로 나눈 초안. 개발용 30문항(파일 맨 위, `# 개발용`)은 한 문장에 여러 사실이 든 것을 나누고 확인한 뒤 `--freeze`
- `prompts/free_v3` 를 확인한 뒤 `scripts\freeze_prompts.py free_v3` 로 고정 (고정 전에는 모의 실행만 됨)
- 모의 실행: `scripts\run_experiment.py configs\experiments\validation_dev_koblex.yaml` (색인이 있어야 함)

### 2. 색인

| 데이터 | 문서 수 | 만드는 곳 |
|---|---|---|
| Ko-LongRAG | multidocQA 300문항의 위키 문단 (중복 제거, 수천 개 예상) | 준비 결과의 `n_docs` · `n_chars` 를 보고 정함 |
| KoBLEX | 조문 233,544건 (약 2,600만 자) | CPU 는 오래 걸릴 수 있음. GPU 에서 `--device cuda --batch-size 64` |

- GPU 에서 만들 때: 1단계 Pod 을 띄운 김에 vLLM 을 띄우기 전에 저장소를 받아 `pip install -e .` 후 `build_index.py` 실행, `data/index/koblex_bge-m3` 를 PC 로 옮김 (`runpodctl send`). 결정 012 비용에 0.5~1시간(약 $0.55~1.1)으로 들어 있음

### 3. 실행 · 채점 · 점검

- 실행: 위 3절과 같음. 모델마다 두 설정을 이어서 돌림 (`--live --models qwen3-14b-vllm`)
- 채점: `scripts\judge_run.py prepare outputs\runs\validation_dev_koblex` 로 건수 · 예상 비용 확인 → 승인 뒤 `submit --live`. S3 · S3-RV 의 검증 전 답(B · C)도 최종 답과 다르면 따로 채점
- 점검: `scripts\check_stage1.py outputs\runs\validation_dev_koblex outputs\runs\validation_dev_kolongrag`
  - 멈추는 기준(형식 실패 5%, S1 0.90, S0 와 S1 차이 0.05), 구조별 실측 토큰, 모델별 실행 시간
  - 구조 사이의 점수 차이는 1단계에서 보지 않으므로 출력하지 않음

### 비용 멈추는 기준 (2026-12-30 사용자 승인)

| 항목 | 기준 | 넘으면 |
|---|---|---|
| RunPod | 1단계 합계 $3 (예상 상한 $2.4 + 여유) | Pod Terminate, 남은 실행은 다시 계산한 뒤 승인 |
| Pod 자동 정지 | 시작 + 3시간 | 같음 |
| 채점 (OpenAI) | $0.5 (예상 상한 $0.3) | 제출 전 `prepare` 의 예상 비용이 넘으면 제출하지 않음 |
