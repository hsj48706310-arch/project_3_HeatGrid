"""10 Model Evaluation 재사용 유틸리티."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


RISK_LABELS = ["pre_fault", "fault", "disturbance_marker"]
NORMAL_LABEL = "normal_candidate"


def load_csv_with_time(file_path: Path) -> pd.DataFrame:
    """CSV 파일을 로딩하고 주요 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["window_start", "window_end", "first_timestamp", "last_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def add_binary_target(df: pd.DataFrame, label_col: str = "window_label") -> pd.DataFrame:
    """평가 대상 라벨만 남기고 normal=0, risk=1 target을 생성합니다."""
    label_map = {NORMAL_LABEL: 0, **{label: 1 for label in RISK_LABELS}}
    result = df[df[label_col].isin(label_map)].copy()
    result["target"] = result[label_col].map(label_map).astype(int)
    return result


def load_model_artifact(file_path: Path) -> dict[str, Any]:
    """joblib 모델 artifact를 로딩합니다."""
    return joblib.load(file_path)


def build_random_forest_results(
    df: pd.DataFrame,
    artifact: dict[str, Any],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """RandomForest artifact를 이용해 평가용 예측 결과를 생성합니다."""
    result = add_binary_target(df)
    feature_columns = artifact["feature_columns"]
    model = artifact["model"]
    x = result[feature_columns].replace([np.inf, -np.inf], np.nan)
    probability = model.predict_proba(x)[:, 1]
    result["risk_probability"] = probability
    result["pred_risk"] = (probability >= threshold).astype(int)
    result["selected_threshold"] = threshold
    return result


def evaluate_prediction_frame(
    df: pd.DataFrame,
    prediction_col: str,
    score_col: str | None = None,
    label_col: str = "window_label",
    target_col: str = "target",
) -> dict[str, Any]:
    """예측 결과 DataFrame을 binary classification 관점에서 평가합니다."""
    y_true = df[target_col].astype(int)
    y_pred = df[prediction_col].astype(int)
    confusion = confusion_matrix(y_true, y_pred, labels=[0, 1])
    false_positive = int(confusion[0, 1])
    pre_fault_mask = df[label_col].eq("pre_fault")
    pre_fault_count = int(pre_fault_mask.sum())
    pre_fault_detected = int((pre_fault_mask & df[prediction_col].eq(1)).sum())

    metrics: dict[str, Any] = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pre_fault_recall": np.nan if pre_fault_count == 0 else pre_fault_detected / pre_fault_count,
        "pre_fault_detected": pre_fault_detected,
        "pre_fault_count": pre_fault_count,
        "false_positive": false_positive,
        "confusion_matrix": confusion,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["normal_candidate", "risk"],
            zero_division=0,
            output_dict=True,
        ),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if score_col is not None and score_col in df.columns and y_true.nunique() == 2:
        y_score = df[score_col].astype(float)
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


def summarize_model_metrics(metrics_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """모델별 핵심 성능 지표를 표로 정리합니다."""
    rows = []
    for model_name, metrics in metrics_by_model.items():
        rows.append(
            {
                "Model": model_name,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "pre_fault Recall": metrics["pre_fault_recall"],
                "False Positive": metrics["false_positive"],
                "PR-AUC": metrics["pr_auc"],
                "ROC-AUC": metrics["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def build_threshold_comparison(
    df: pd.DataFrame,
    threshold_cols: dict[float, str],
    score_col: str = "risk_probability",
) -> pd.DataFrame:
    """LightGBM threshold별 성능표를 생성합니다."""
    rows = []
    for threshold, prediction_col in threshold_cols.items():
        metrics = evaluate_prediction_frame(df, prediction_col=prediction_col, score_col=score_col)
        rows.append(
            {
                "threshold": threshold,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "pre_fault Recall": metrics["pre_fault_recall"],
                "False Positive": metrics["false_positive"],
                "PR-AUC": metrics["pr_auc"],
                "ROC-AUC": metrics["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def calculate_event_lead_time(
    df: pd.DataFrame,
    prediction_col: str,
    model_name: str,
    event_col: str = "source_label_id",
    time_col: str = "window_start",
    label_col: str = "window_label",
) -> pd.DataFrame:
    """event별 fault 이전 최초 위험 탐지 시각과 lead time을 계산합니다."""
    rows = []
    required_columns = {event_col, time_col, label_col, prediction_col}
    if not required_columns.issubset(df.columns):
        return pd.DataFrame()

    sorted_df = df.copy()
    sorted_df[time_col] = pd.to_datetime(sorted_df[time_col], errors="coerce")
    for event_id, event_df in sorted_df.sort_values(time_col).groupby(event_col):
        fault_df = event_df[event_df[label_col] == "fault"]
        if fault_df.empty:
            continue
        fault_time = fault_df[time_col].min()
        before_fault = event_df[event_df[time_col] < fault_time]
        detected_df = before_fault[before_fault[prediction_col] == 1]
        first_detection_time = detected_df[time_col].min() if not detected_df.empty else pd.NaT
        lead_time_minutes = (
            (fault_time - first_detection_time).total_seconds() / 60
            if pd.notna(first_detection_time)
            else np.nan
        )
        rows.append(
            {
                "Model": model_name,
                "source_label_id": event_id,
                "fault_time": fault_time,
                "first_detection_time": first_detection_time,
                "lead_time_minutes": lead_time_minutes,
                "detected_before_fault": pd.notna(first_detection_time),
                "pre_fault_window_count": int((before_fault[label_col] == "pre_fault").sum()),
                "detected_pre_fault_window_count": int(
                    ((before_fault[label_col] == "pre_fault") & before_fault[prediction_col].eq(1)).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_lead_time(lead_time_df: pd.DataFrame) -> pd.DataFrame:
    """모델별 lead time 평균/중앙값/최소/최대와 탐지 이벤트 수를 요약합니다."""
    rows = []
    for model_name, model_df in lead_time_df.groupby("Model"):
        detected = model_df[model_df["detected_before_fault"]].copy()
        rows.append(
            {
                "Model": model_name,
                "Event Count": int(model_df["source_label_id"].nunique()),
                "Detected Event Count": int(detected["source_label_id"].nunique()),
                "Missed Event Count": int((~model_df["detected_before_fault"]).sum()),
                "Detection Rate": (
                    detected["source_label_id"].nunique() / model_df["source_label_id"].nunique()
                    if model_df["source_label_id"].nunique() > 0
                    else np.nan
                ),
                "Avg Lead Time": detected["lead_time_minutes"].mean(),
                "Median Lead Time": detected["lead_time_minutes"].median(),
                "Min Lead Time": detected["lead_time_minutes"].min(),
                "Max Lead Time": detected["lead_time_minutes"].max(),
            }
        )
    return pd.DataFrame(rows)


def merge_metric_and_lead_time(
    metric_df: pd.DataFrame,
    lead_time_summary: pd.DataFrame,
    recommendations: dict[str, str],
) -> pd.DataFrame:
    """최종 운영 모델 비교표를 생성합니다."""
    final_df = metric_df.merge(
        lead_time_summary[["Model", "Avg Lead Time", "Median Lead Time"]],
        on="Model",
        how="left",
    )
    final_df["Recommendation"] = final_df["Model"].map(recommendations).fillna("")
    return final_df


def confusion_matrix_to_frame(matrix: np.ndarray) -> pd.DataFrame:
    """Confusion matrix를 DataFrame으로 변환합니다."""
    return pd.DataFrame(
        matrix,
        index=["actual_normal_candidate", "actual_risk"],
        columns=["pred_normal_candidate", "pred_risk"],
    )


def classification_report_to_frame(report: dict[str, Any]) -> pd.DataFrame:
    """classification_report dict를 DataFrame으로 변환합니다."""
    return pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})
