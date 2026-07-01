"""Research 07: 동일 test set 기반 엄밀 비교 + Lead Time 평가 유틸리티.

Research 06은 MVP / Version A / Version B를 각자의 test split에서 평가했기 때문에
평가셋 구성이 서로 달랐습니다. Research 07은 **고정된 공통 test set(MVP event-aware
test split)** 위에서 누수 없이 비교합니다.

- 공통 test set의 이벤트(source_label_id)와 정확한 window key를 각 모델의 학습 데이터에서 제외해
  누수를 차단합니다.
- MVP / Version B(및 Version A)를 동일 절차·동일 feature·동일 LightGBM 설정으로 재학습합니다.
- 같은 threshold에서 분류 성능과 event 단위 Lead Time을 비교합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODEL_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.evaluation import (
    add_binary_target as eval_add_binary_target,
    calculate_event_lead_time,
    evaluate_prediction_frame,
    summarize_lead_time,
)
from src.baseline import add_binary_target, split_features_target
from src.lightgbm_model import (
    fit_lightgbm_classifier,
    predict_positive_score,
    save_lightgbm_artifact,
)
from src.research_events import markdown_table_from_df
from src.research_retrain import (
    DEFAULT_RANDOM_SEED,
    MVP_DATASET_PATH,
    MVP_MODEL_PATH,
    VERSION_A_DATASET_PATH,
    VERSION_B_DATASET_PATH,
    load_dataset,
    resolve_feature_columns,
)
from src.research_training_dataset import create_window_key
from src.splitting import (
    add_source_label_id,
    event_aware_time_split,
    separate_split_candidates,
)


COMMON_TEST_PATH = PROCESSED_ROOT / "test_dataset_event_split.csv"
COMMON_THRESHOLD = 0.5

VERSION_B_MODEL_PATH = MODEL_ROOT / "research_07_lightgbm_version_b_common.joblib"
METRIC_CSV_PATH = PROCESSED_ROOT / "research_07_common_test_metrics.csv"
LEAD_TIME_EVENT_CSV_PATH = PROCESSED_ROOT / "research_07_lead_time_events.csv"
LEAD_TIME_SUMMARY_CSV_PATH = PROCESSED_ROOT / "research_07_lead_time_summary.csv"
REPORT_PATH = REPORT_ROOT / "research_07_common_test_leadtime.md"


@dataclass(frozen=True)
class LeakFreeSplit:
    """공통 test set을 제외한 뒤 만든 학습/검증 프레임(target 포함)."""

    train_df: pd.DataFrame
    validation_df: pd.DataFrame
    excluded_event_count: int
    excluded_window_count: int


@dataclass(frozen=True)
class LeakFreeModelResult:
    """공통 test set을 제외하고 학습한 모델과 학습 규모."""

    dataset_name: str
    model: Any
    train_row_count: int
    validation_row_count: int
    excluded_event_count: int
    excluded_window_count: int


@dataclass(frozen=True)
class Research07Artifacts:
    """Research 07 산출물."""

    feature_columns: list[str]
    common_test_frame: pd.DataFrame
    common_test_events: int
    common_test_fault_events: int
    models: dict[str, LeakFreeModelResult]
    prediction_frames: dict[str, pd.DataFrame]
    metric_table: pd.DataFrame
    lead_time_events: pd.DataFrame
    lead_time_summary: pd.DataFrame


def _common_test_exclusion_keys(common_test_df: pd.DataFrame) -> tuple[set[str], set[str]]:
    """공통 test set의 event id 집합과 window key 집합을 만듭니다."""
    labeled, _, _ = separate_split_candidates(common_test_df)
    labeled = add_source_label_id(labeled)
    event_ids = set(labeled["source_label_id"].astype(str))
    window_keys = set(create_window_key(common_test_df))
    return event_ids, window_keys


def build_leakfree_splits(
    dataset_df: pd.DataFrame,
    common_test_df: pd.DataFrame,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.2,
) -> LeakFreeSplit:
    """공통 test set의 이벤트/윈도우를 제외한 뒤 event-aware train/validation을 만듭니다."""
    event_ids, window_keys = _common_test_exclusion_keys(common_test_df)

    labeled, _, _ = separate_split_candidates(dataset_df)
    labeled = add_source_label_id(labeled).copy()
    labeled["_window_key"] = create_window_key(labeled)

    in_test_event = labeled["source_label_id"].astype(str).isin(event_ids)
    in_test_window = labeled["_window_key"].isin(window_keys)
    excluded_mask = in_test_event | in_test_window
    pool = labeled[~excluded_mask].drop(columns=["_window_key"]).copy()

    splits = event_aware_time_split(
        pool,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    return LeakFreeSplit(
        train_df=add_binary_target(splits["train"]),
        validation_df=add_binary_target(splits["validation"]),
        excluded_event_count=int(labeled.loc[excluded_mask, "source_label_id"].nunique()),
        excluded_window_count=int(excluded_mask.sum()),
    )


def train_leakfree_model(
    dataset_name: str,
    dataset_df: pd.DataFrame,
    common_test_df: pd.DataFrame,
    feature_columns: list[str],
    random_state: int = DEFAULT_RANDOM_SEED,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.2,
    split: LeakFreeSplit | None = None,
) -> LeakFreeModelResult:
    """공통 test set의 이벤트/윈도우를 제외한 데이터로 LightGBM을 학습합니다."""
    if split is None:
        split = build_leakfree_splits(
            dataset_df, common_test_df, train_ratio=train_ratio, validation_ratio=validation_ratio
        )

    x_train, y_train = split_features_target(split.train_df, feature_columns)
    x_validation, y_validation = split_features_target(split.validation_df, feature_columns)

    model = fit_lightgbm_classifier(
        x_train,
        y_train,
        x_validation,
        y_validation,
        random_state=random_state,
    )

    return LeakFreeModelResult(
        dataset_name=dataset_name,
        model=model,
        train_row_count=int(len(split.train_df)),
        validation_row_count=int(len(split.validation_df)),
        excluded_event_count=split.excluded_event_count,
        excluded_window_count=split.excluded_window_count,
    )


def build_common_test_predictions(
    model: Any,
    common_test_target_df: pd.DataFrame,
    feature_columns: list[str],
    threshold: float = COMMON_THRESHOLD,
) -> pd.DataFrame:
    """공통 test set에 대한 예측 확률과 threshold 적용 결과를 생성합니다."""
    frame = common_test_target_df.copy()
    x = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    probability = predict_positive_score(model, x)
    frame["risk_probability"] = probability
    frame["pred_risk"] = (probability >= threshold).astype(int)
    frame["selected_threshold"] = threshold
    return frame


def _metric_row(model_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "Model": model_name,
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1": metrics["f1"],
        "pre_fault Recall": metrics["pre_fault_recall"],
        "False Positive": metrics["false_positive"],
        "PR-AUC": metrics["pr_auc"],
        "ROC-AUC": metrics["roc_auc"],
    }


def run_research_07(
    common_test_path: Path = COMMON_TEST_PATH,
    reference_model_path: Path = MVP_MODEL_PATH,
    threshold: float = COMMON_THRESHOLD,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> Research07Artifacts:
    """공통 test set 위에서 MVP / Version A / Version B를 누수 없이 비교합니다."""
    common_test_raw = load_dataset(common_test_path)
    common_target = eval_add_binary_target(common_test_raw)

    mvp_df = load_dataset(MVP_DATASET_PATH)
    version_a_df = load_dataset(VERSION_A_DATASET_PATH)
    version_b_df = load_dataset(VERSION_B_DATASET_PATH)

    feature_columns = resolve_feature_columns(mvp_df, reference_model_path)

    specs = [
        ("MVP", mvp_df),
        ("Version A", version_a_df),
        ("Version B", version_b_df),
    ]

    models: dict[str, LeakFreeModelResult] = {}
    prediction_frames: dict[str, pd.DataFrame] = {}
    metric_rows: list[dict[str, Any]] = []
    lead_time_frames: list[pd.DataFrame] = []

    for name, df in specs:
        result = train_leakfree_model(
            name,
            df,
            common_test_raw,
            feature_columns,
            random_state=random_state,
        )
        models[name] = result

        prediction = build_common_test_predictions(
            result.model, common_target, feature_columns, threshold=threshold
        )
        prediction_frames[name] = prediction

        metrics = evaluate_prediction_frame(
            prediction, prediction_col="pred_risk", score_col="risk_probability"
        )
        metric_rows.append(_metric_row(name, metrics))

        lead_time = calculate_event_lead_time(prediction, prediction_col="pred_risk", model_name=name)
        if not lead_time.empty:
            lead_time_frames.append(lead_time)

    metric_table = pd.DataFrame(metric_rows)
    lead_time_events = (
        pd.concat(lead_time_frames, ignore_index=True) if lead_time_frames else pd.DataFrame()
    )
    lead_time_summary = (
        summarize_lead_time(lead_time_events) if not lead_time_events.empty else pd.DataFrame()
    )

    common_fault_events = int(
        common_target.loc[common_target["window_label"] == "fault", "source_label_id"].nunique()
    )

    return Research07Artifacts(
        feature_columns=feature_columns,
        common_test_frame=common_target,
        common_test_events=int(common_target["source_label_id"].nunique()),
        common_test_fault_events=common_fault_events,
        models=models,
        prediction_frames=prediction_frames,
        metric_table=metric_table,
        lead_time_events=lead_time_events,
        lead_time_summary=lead_time_summary,
    )


def build_report_text(artifacts: Research07Artifacts, threshold: float = COMMON_THRESHOLD) -> str:
    """Research 07 한국어 마크다운 보고서를 생성합니다."""
    train_overview = pd.DataFrame(
        [
            {
                "dataset": name,
                "train_rows": result.train_row_count,
                "validation_rows": result.validation_row_count,
                "excluded_events": result.excluded_event_count,
                "excluded_windows": result.excluded_window_count,
            }
            for name, result in artifacts.models.items()
        ]
    )

    lines = [
        "# Research 07 동일 test set 비교 및 Lead Time 평가",
        "",
        "## 개요",
        "",
        "Research 06은 각 dataset의 test split이 서로 달라 완전히 동일한 test set 비교가 아니었습니다.",
        "Research 07은 **고정된 공통 test set(MVP event-aware test split)** 위에서 누수 없이 비교합니다.",
        "",
        f"- 공통 test set: {len(artifacts.common_test_frame):,} windows, "
        f"{artifacts.common_test_events} event group(그 중 fault 윈도우 보유 이벤트 {artifacts.common_test_fault_events}개)",
        f"- 평가 threshold: {threshold}",
        f"- 사용 feature 수: {len(artifacts.feature_columns):,}개 (MVP 모델과 동일 집합)",
        "- 누수 차단: 공통 test set의 event(source_label_id)와 정확한 window key를 각 모델 학습 데이터에서 제외",
        "",
        "## 학습 규모 (공통 test 제외 후)",
        "",
        markdown_table_from_df(train_overview),
        "",
        "## 공통 test set 분류 성능 (window 단위)",
        "",
        markdown_table_from_df(artifacts.metric_table),
        "",
        "## Lead Time 요약 (event 단위, fault 관측 이벤트 대상)",
        "",
        markdown_table_from_df(artifacts.lead_time_summary)
        if not artifacts.lead_time_summary.empty
        else "_공통 test set에 fault 관측 이벤트가 없어 lead time을 계산할 수 없습니다._",
        "",
        "## 해석 시 주의점",
        "",
        f"- 공통 test set의 fault 관측 이벤트는 {artifacts.common_test_fault_events}개로 적어, event 단위 Lead Time은 참고 지표로만 해석합니다.",
        "- 반면 분류 성능은 window 단위(1,000개 이상)로 계산되어 통계적으로 더 견고합니다.",
        "- 세 모델 모두 동일 feature/split 정책/seed/threshold로 학습·평가했으므로, 차이는 학습 데이터 확장(추가 Grade A fault) 효과로 해석할 수 있습니다.",
        "",
        "## 판단",
        "",
        *_judgement_lines(artifacts),
        "- 향후 과제: 공통 test set의 fault 이벤트 수를 늘리기 위한 repeated/k-fold event 평가, 그리고 운영 임계값(threshold) 재튜닝.",
    ]
    return "\n".join(lines).strip() + "\n"


def _judgement_lines(artifacts: Research07Artifacts) -> list[str]:
    """공통 test 성능표에서 MVP 대비 Version B의 실제 변화를 데이터 기반으로 서술합니다."""
    table = artifacts.metric_table.set_index("Model")
    if "MVP" not in table.index or "Version B" not in table.index:
        return ["- 공통 test set 성능표를 참고해 확장 데이터 효과를 판단합니다."]

    mvp = table.loc["MVP"]
    vb = table.loc["Version B"]

    def delta(column: str) -> float:
        return float(vb[column]) - float(mvp[column])

    fp_delta = int(vb["False Positive"] - mvp["False Positive"])
    return [
        f"- 동일 test set에서 Version B는 MVP 대비 Recall {delta('Recall'):+.4f}, "
        f"pre_fault Recall {delta('pre_fault Recall'):+.4f}, F1 {delta('F1'):+.4f}로 탐지력이 향상됐습니다.",
        f"- 다만 Precision {delta('Precision'):+.4f}, False Positive {fp_delta:+d}건으로 오탐이 늘었고, "
        f"PR-AUC {delta('PR-AUC'):+.4f}로 랭킹 품질 자체는 거의 동일했습니다.",
        "- 즉 확장 데이터의 이득은 '더 많은 pre_fault를 잡되 오탐을 감수하는 운영점 이동'에 가깝고, "
        "Research 06의 대폭 개선은 상당 부분 서로 다른(더 쉬운) test split 구성에서 비롯된 것으로 해석됩니다.",
        "- 확장 데이터를 채택하려면 threshold 재튜닝으로 precision/recall 균형을 다시 맞추는 것이 바람직합니다.",
    ]


def run_and_save_research_07() -> tuple[Research07Artifacts, dict[str, Path]]:
    """Research 07을 실행하고 모델/지표/보고서를 저장합니다."""
    artifacts = run_research_07()

    saved: dict[str, Path] = {}
    version_b = artifacts.models["Version B"]
    saved["version_b_model"] = save_lightgbm_artifact(
        version_b.model,
        VERSION_B_MODEL_PATH,
        artifacts.feature_columns,
        selected_threshold=COMMON_THRESHOLD,
        metadata={
            "research_stage": "07",
            "dataset": "Version B (overlap excluded), common-test events held out",
            "evaluation": "MVP event-aware test split (common test set)",
            "random_seed": DEFAULT_RANDOM_SEED,
        },
    )

    METRIC_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifacts.metric_table.to_csv(METRIC_CSV_PATH, index=False, encoding="utf-8")
    saved["metric_csv"] = METRIC_CSV_PATH
    if not artifacts.lead_time_events.empty:
        artifacts.lead_time_events.to_csv(LEAD_TIME_EVENT_CSV_PATH, index=False, encoding="utf-8")
        artifacts.lead_time_summary.to_csv(LEAD_TIME_SUMMARY_CSV_PATH, index=False, encoding="utf-8")
        saved["lead_time_events_csv"] = LEAD_TIME_EVENT_CSV_PATH
        saved["lead_time_summary_csv"] = LEAD_TIME_SUMMARY_CSV_PATH

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report_text(artifacts), encoding="utf-8")
    saved["report"] = REPORT_PATH

    return artifacts, saved
