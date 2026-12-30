# 프롬프트

| 버전 | 상태 | 해시 목록 |
|---|---|---|
| v1 | 고정 (2026-12-17) | `v1/MANIFEST.sha256` |
| free_v1 (서술형) | 고정 (2026-12-27), 스모크 중단 뒤 free_v2 로 교체 | `free_v1/MANIFEST.sha256` |
| free_v2 (서술형) | 고정 (2026-12-27) | `free_v2/MANIFEST.sha256` |
| free_v3 (서술형, 검증 실험) | 고정 (2026-12-30) | `free_v3/MANIFEST.sha256` |
| judge_v1 (서술형 채점) | 고정 (2026-12-27), 스모크 채점 뒤 judge_v2 로 교체 | `judge_v1/MANIFEST.sha256` |
| judge_v2 (서술형 채점) | 고정 (2026-12-27) | `judge_v2/MANIFEST.sha256`, 확인 항목은 `configs/allganize_checklist.sha256` |

- 파일 하나 = 구조의 단계 하나 (`s2_decide.txt` = S2 의 충분성 판단). `{question}` 같은 자리표시자만 채워서 사용
- 고정본은 고치지 않음. 바꿔야 하면 새 버전 폴더를 만들고 이유를 [결정 003](../docs/decisions/003_structure_details.md)에 기록
- 모든 모델이 같은 프롬프트를 씀 (모델별 튜닝 없음, 설계서 3.3)
