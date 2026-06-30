# 지역난방 AIoT 파이프라인

PreDist 데이터셋을 활용해 지역난방 운영 보조 AIoT Agent를 위한 머신러닝 파이프라인을 구축하는 프로젝트입니다.

이 저장소는 약 1개월 동안 진행하는 MVP/프로토타입 프로젝트입니다. 무거운 운영 시스템보다 재현 가능하고 설명 가능한 연구용/발표용 워크플로우를 우선합니다.

## 전체 파이프라인

1. 데이터 구조 파악
2. 전처리
3. 라벨 구간 정렬
4. 학습용 윈도우 데이터 생성
5. 윈도우 단위 Feature Engineering
6. 시간 기준 Train / Validation / Test 분리
7. Baseline 모델 학습
8. Isolation Forest 학습
9. LightGBM 또는 대안 모델 학습
10. 리드타임 평가
11. Agent용 결과 DB 구조 설계

## 디렉터리 구조

- `data/raw`: 원본 데이터입니다. 이 디렉터리의 파일은 수정하지 않습니다.
- `data/interim`: 전처리 중간 산출물을 저장합니다.
- `data/processed`: 최종 학습용 데이터를 저장합니다.
- `notebooks`: 단계별 분석, 설명, 실험 Notebook을 저장합니다.
- `src`: Notebook에서 재사용하는 구현 모듈을 저장합니다.
- `outputs/models`: 학습된 모델 artifact를 저장합니다.
- `outputs/figures`: 그림과 시각화 결과를 저장합니다.
- `outputs/reports`: 단계별 요약 보고서를 저장합니다.
- `docs`: 프로젝트 개발 원칙과 가벼운 로그 문서를 저장합니다.

## Notebook 구성

- `01_data_structure_check.ipynb`: 파일 목록, 스키마, 결측치, 라벨, 제조사별 차이를 확인합니다.
- `02_preprocessing.ipynb`: 원본 운영 데이터와 라벨 데이터를 정제하고 표준화합니다.
- `03_label_alignment.ipynb`: 라벨 구간을 시계열 데이터와 정렬합니다.
- `04_window_dataset.ipynb`: 학습용 윈도우 데이터를 생성합니다.
- `05_feature_engineering.ipynb`: 윈도우 단위 feature를 생성합니다.
- `06_train_valid_test_split.ipynb`: 시간 기준으로 데이터를 분리합니다.
- `07_baseline_model.ipynb`: 단순 Baseline 모델을 학습합니다.
- `08_isolation_forest.ipynb`: 이상 탐지 모델을 학습합니다.
- `09_lightgbm_or_alternative.ipynb`: LightGBM 또는 대안 모델을 학습합니다.
- `10_leadtime_evaluation.ipynb`: 리드타임과 알림 품질을 평가합니다.
- `11_agent_db_design.ipynb`: Agent가 해석할 수 있는 결과 저장 구조를 설계합니다.

## 개발 원칙

새로운 Notebook 또는 모듈을 추가하기 전에 `docs/development_principles.md`를 확인합니다.

핵심 원칙은 다음과 같습니다.

- 원본 데이터는 수정하지 않습니다.
- Notebook은 분석과 설명을 담당합니다.
- 재사용 로직은 `src`에 구현합니다.
- 공통 경로와 상수는 `src/config.py`에서 관리합니다.
- 시계열 모델링에서는 시간 기준 분할을 우선합니다.
- 라벨이 없는 구간을 무조건 정상으로 간주하지 않습니다.
- 모델 평가는 Accuracy보다 리드타임, 오탐 빈도, 고장 전 탐지 성공률을 중점으로 봅니다.
- 모든 Notebook은 다음 단계로 넘어가기 전에 최소 1회 sample 실행으로 import, 경로, 출력 파일, 요약 보고서 생성을 검증합니다.

## 언어 정책

- Python 파일명, 함수명, 클래스명, 변수명은 영어를 사용합니다.
- Notebook Markdown, `README.md`, `docs/*.md`, `outputs/reports/*.md`는 한국어를 사용합니다.
- Python 주석, Notebook 설명, 요약 보고서 설명은 한국어를 사용합니다.

## 로그 문서

- `docs/decision_log.md`: 주요 설계 결정 기록
- `docs/experiment_log.md`: 실험 이력 기록
- `docs/feature_log.md`: 생성 feature 기록
- `docs/model_log.md`: 모델 설정과 결과 기록
