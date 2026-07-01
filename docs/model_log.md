# 모델 로그

모델 구성, 주요 파라미터, 성능, 산출물을 기록합니다.

| 날짜 | 모델 | 데이터셋 | 주요 파라미터 | 리드타임 결과 | 오탐 관련 메모 | Artifact |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-06-30 | 대기 | 대기 | 대기 | 대기 | 대기 | 대기 |
| 2026-07-01 | LightGBM (MVP 재현) | `training_dataset_expanded.csv` (8,235행) | binary/gbdt, lr=0.03, num_leaves=31, class_weight=balanced, seed=42, threshold=0.5 | Research 07 예정 | Test FP 94, pre_fault Recall 0.8759 — MVP 기록값 정확 재현 | `outputs/models/09_lightgbm_model.joblib` (기존) |
| 2026-07-01 | LightGBM (Research 06, Version B) | `research_training_dataset_overlap_excluded.csv` (15,904행) | 동일 파라미터, seed=42, feature 354 고정, threshold=0.5 | Research 07 예정 | Test FP 48(-46), pre_fault Recall 0.9779(+0.1021), F1 0.9503(+0.0910) — 단 test split 구성이 MVP와 상이 | `outputs/models/research_06_lightgbm_version_b.joblib` |
| 2026-07-01 | LightGBM (Research 06, Version A) | `research_training_dataset_overlap_included.csv` (16,623행) | 동일 파라미터, seed=42, feature 354 고정, threshold=0.6 | Research 07 예정 | Test FP 43, pre_fault Recall 0.9788, F1 0.9398 — overlap 민감도 비교용 | `outputs/models/research_06_lightgbm_version_a.joblib` |
| 2026-07-01 | LightGBM (Research 07, Version B, 공통 test) | Version B에서 공통 test event/window 제외 후 학습 | 동일 파라미터, seed=42, feature 354 고정, threshold=0.5 | 공통 test fault 이벤트 11개 중 9개 탐지, 평균 lead time 약 1,417분 | 공통 MVP test set 기준 FP 144(MVP 94 대비 +50), pre_fault Recall 0.9977, F1 0.9166 — 오탐 증가 동반 | `outputs/models/research_07_lightgbm_version_b_common.joblib` |
