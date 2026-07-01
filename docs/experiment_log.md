# 실험 로그

전처리, feature, 모델 실험 이력을 가볍게 기록합니다.

| 날짜 | 단계 | 데이터/Input | 방법 | 주요 결과 | 다음 작업 |
| --- | --- | --- | --- | --- | --- |
| 2026-06-30 | 01 데이터 구조 파악 | `data/raw/predist_dataset` | CSV 파일 목록과 스키마 프로파일링 | 초기 구조 확인 Notebook을 준비했습니다. | Notebook을 실행하고 결과를 02 전처리 설계에 반영합니다. |
| 2026-07-01 | 환경 정리 | `C:\project3.1_test` | 복사본 구조 점검 후 문서/노트북 내부의 원본 프로젝트 경로를 `project3.1_test` 기준으로 정리했습니다. `outputs/share_mvp`는 연구 복사본에서 제외 상태로 유지합니다. | 실험이 원본 MVP 폴더를 직접 참조할 가능성을 줄였고, 연구용 작업 루트를 `project3.1_test`로 고정했습니다. | 이후 실험부터는 결과 저장 경로와 비교 기준 문서를 `project3.1_test` 기준으로 계속 기록합니다. |
| 2026-07-01 | 연구 분석 01 | `faults.csv`, `disturbances.csv` | 제조사별로 `disturbances(type=fault)`를 분리하고, `faults.csv`의 `Report date`와 같은 `substation ID`의 최근접 `Event start`를 비교했습니다. 결과는 재사용 가능한 `src/research_events.py`와 연구 노트북으로 저장했습니다. | 두 제조사 모두에서 `faults.csv` 이벤트가 `disturbances(type=fault)`에 100% 정확 시각 매칭되었고, `disturbances(type=fault)`에는 추가 fault 이벤트가 더 존재했습니다. | 추가 fault 이벤트가 어떤 운영 상황을 반영하는지 확인하고, `task/activity`를 시간 누수 없이 사용할 수 있는 파생 변수 설계를 검토합니다. |
| 2026-07-01 | 연구 분석 02 | `disturbances(type=fault) - faults.csv` | 추가 fault 이벤트를 추출한 뒤 운영 데이터 존재 여부, 24시간 pre_fault 이력, 1시간 uncertain 이력, 실제 window/feature 생성 가능성을 점검했습니다. 결과는 `src/research_dataset_extension.py`와 연구 노트북으로 저장했습니다. | manufacturer 1은 추가 fault 34건이 모두 엄격 기준을 통과했고, manufacturer 2는 48건 중 37건이 엄격 기준을 통과했습니다. 예상 window 증가량은 총 9,044건으로 현재 MVP dataset 대비 약 109.8% 규모입니다. | 추가 fault 라벨의 품질 검토와 manufacturer 2 미커버 이벤트 원인 확인 후 Research 03에서 확장 라벨셋 설계를 검토합니다. |
