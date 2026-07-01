"""08 Isolation Forest 이상 탐지 유틸리티."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.baseline import NORMAL_LABEL, RISK_LABELS, TARGET_COLUMN


def load_feature_columns_from_artifact(artifact_path: Path) -> list[str]:
    """07 RandomForest artifact에서 feature 컬럼 목록을 로딩합니다."""
    artifact = joblib.load(artifact_path)
    return list(artifact["feature_columns"])


def filter_modeling_labels(
    df: pd.DataFrame,
    label_col: str = "window_label",
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """평가 가능한 라벨만 남기고 normal=0, risk=1 target을 생성합니다."""
    label_map = {NORMAL_LABEL: 0, **{label: 1 for label in RISK_LABELS}}
    result = df[df[label_col].isin(label_map)].copy()
    result[target_col] = result[label_col].map(label_map).astype(int)
    return result


def select_normal_training_data(
    df: pd.DataFrame,
    label_col: str = "window_label",
) -> pd.DataFrame:
    """Isolation Forest 학습에 사용할 normal_candidate 행만 선택합니다."""
    return df[df[label_col] == NORMAL_LABEL].copy()


def split_features(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """feature matrix를 만들고 inf 값을 결측으로 정리합니다."""
    return df[feature_columns].replace([np.inf, -np.inf], np.nan)


def build_isolation_forest_model(random_state: int = 42) -> Pipeline:
    """Median imputer와 IsolationForest로 구성된 pipeline을 생성합니다."""
    detector = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", detector),
        ]
    )


def fit_isolation_forest(
    x_train_normal: pd.DataFrame,
    random_state: int = 42,
) -> Pipeline:
    """정상 데이터만 사용해 Isolation Forest를 학습합니다."""
    model = build_isolation_forest_model(random_state=random_state)
    model.fit(x_train_normal)
    return model


def add_anomaly_predictions(
    model: Pipeline,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """anomaly_score와 is_anomaly 컬럼을 추가합니다.

    IsolationForest decision_function은 값이 클수록 정상에 가깝습니다. 분석 편의를 위해
    anomaly_score는 부호를 반대로 하여 값이 클수록 이상에 가깝게 정의합니다.
    """
    result = df.copy()
    x = split_features(result, feature_columns)
    decision_score = model.decision_function(x)
    prediction = model.predict(x)
    result["anomaly_score"] = -decision_score
    result["is_anomaly"] = (prediction == -1).astype(int)
    return result


def evaluate_anomaly_detection(
    result_df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    prediction_col: str = "is_anomaly",
    score_col: str = "anomaly_score",
    label_col: str = "window_label",
) -> dict[str, Any]:
    """이상 탐지 결과를 binary classification 관점에서 평가합니다."""
    y_true = result_df[target_col].astype(int)
    y_pred = result_df[prediction_col].astype(int)
    y_score = result_df[score_col].astype(float)

    normal_count = int((y_true == 0).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    pre_fault_mask = result_df[label_col].eq("pre_fault")
    pre_fault_count = int(pre_fault_mask.sum())
    pre_fault_detected = int((pre_fault_mask & result_df[prediction_col].eq(1)).sum())

    metrics: dict[str, Any] = {
        "row_count": len(result_df),
        "anomaly_count": int(y_pred.sum()),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "pre_fault_detection_rate": np.nan if pre_fault_count == 0 else pre_fault_detected / pre_fault_count,
        "pre_fault_count": pre_fault_count,
        "pre_fault_detected": pre_fault_detected,
        "false_positive": false_positive,
        "false_positive_rate": np.nan if normal_count == 0 else false_positive / normal_count,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["normal_candidate", "risk"],
            zero_division=0,
            output_dict=True,
        ),
    }
    if y_true.nunique() == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


def summarize_metrics(metrics_by_split: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """split별 주요 이상 탐지 metric을 표로 정리합니다."""
    rows = []
    for split_name, metrics in metrics_by_split.items():
        rows.append(
            {
                "split": split_name,
                "row_count": metrics["row_count"],
                "anomaly_count": metrics["anomaly_count"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "pre_fault_detection_rate": metrics["pre_fault_detection_rate"],
                "pre_fault_detected": metrics["pre_fault_detected"],
                "pre_fault_count": metrics["pre_fault_count"],
                "false_positive": metrics["false_positive"],
                "false_positive_rate": metrics["false_positive_rate"],
            }
        )
    return pd.DataFrame(rows)


def summarize_anomaly_score_distribution(
    result_df: pd.DataFrame,
    split_name: str,
    label_col: str = "window_label",
    score_col: str = "anomaly_score",
) -> pd.DataFrame:
    """라벨별 anomaly_score 분포를 요약합니다."""
    summary = (
        result_df.groupby(label_col)[score_col]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
        .rename(columns={label_col: "window_label"})
    )
    summary.insert(0, "split", split_name)
    return summary


def summarize_pre_fault_sequence(
    result_df: pd.DataFrame,
    event_col: str = "source_label_id",
    time_col: str = "window_start",
) -> pd.DataFrame:
    """pre_fault가 fault 이전에 이상으로 감지되는지 이벤트 단위로 요약합니다."""
    required_columns = {event_col, time_col, "window_label", "is_anomaly", "anomaly_score"}
    if not required_columns.issubset(result_df.columns):
        return pd.DataFrame()

    rows = []
    for event_id, event_df in result_df.sort_values(time_col).groupby(event_col):
        fault_df = event_df[event_df["window_label"] == "fault"]
        pre_fault_df = event_df[event_df["window_label"] == "pre_fault"]
        if fault_df.empty or pre_fault_df.empty:
            continue
        first_fault_time = fault_df[time_col].min()
        before_fault = pre_fault_df[pre_fault_df[time_col] < first_fault_time]
        if before_fault.empty:
            continue
        detected_before_fault = before_fault[before_fault["is_anomaly"] == 1]
        rows.append(
            {
                "source_label_id": event_id,
                "first_fault_time": first_fault_time,
                "pre_fault_before_fault_count": len(before_fault),
                "detected_pre_fault_before_fault_count": len(detected_before_fault),
                "detected_before_fault": len(detected_before_fault) > 0,
                "first_detected_pre_fault_time": (
                    detected_before_fault[time_col].min() if not detected_before_fault.empty else pd.NaT
                ),
                "mean_pre_fault_anomaly_score": before_fault["anomaly_score"].mean(),
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_to_frame(matrix: np.ndarray) -> pd.DataFrame:
    """Confusion matrix를 DataFrame으로 변환합니다."""
    return pd.DataFrame(
        matrix,
        index=["actual_normal_candidate", "actual_risk"],
        columns=["pred_normal_candidate", "pred_anomaly"],
    )


def classification_report_to_frame(report: dict[str, Any]) -> pd.DataFrame:
    """classification_report dict를 DataFrame으로 변환합니다."""
    return pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})


def save_isolation_forest_artifact(
    model: Pipeline,
    output_path: Path,
    feature_columns: list[str],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Isolation Forest 모델과 feature metadata를 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "score_policy": "anomaly_score = -decision_function; larger means more anomalous",
        "metadata": metadata or {},
    }
    joblib.dump(artifact, output_path)
    return output_path
