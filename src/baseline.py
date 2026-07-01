"""07 Baseline 모델 학습과 평가 유틸리티."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


NORMAL_LABEL = "normal_candidate"
RISK_LABELS = ["pre_fault", "fault", "disturbance_marker"]
EXCLUDED_LABELS = ["uncertain", "unlabeled"]
TARGET_COLUMN = "target"

METADATA_COLUMNS = {
    "window_id",
    "manufacturer",
    "substation_id",
    "window_start",
    "window_end",
    "window_size_minutes",
    "stride_minutes",
    "first_timestamp",
    "last_timestamp",
    "window_label",
    "matched_interval_type",
    "matched_event_id",
    "matched_fault_type",
    "overlap_count",
    "source_label_id",
    "recommended_for_training",
    "exclude_reason",
    "split",
    TARGET_COLUMN,
}


def load_event_split_dataset(file_path: Path) -> pd.DataFrame:
    """Event-aware split CSV를 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["window_start", "window_end", "first_timestamp", "last_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def add_binary_target(
    df: pd.DataFrame,
    label_col: str = "window_label",
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """normal_candidate=0, 위험 라벨=1로 변환하고 제외 라벨은 제거합니다."""
    label_map = {NORMAL_LABEL: 0, **{label: 1 for label in RISK_LABELS}}
    result = df[df[label_col].isin(label_map)].copy()
    result[target_col] = result[label_col].map(label_map).astype(int)
    return result


def select_feature_columns(
    df: pd.DataFrame,
    metadata_columns: set[str] | None = None,
) -> list[str]:
    """모델 입력으로 사용할 숫자형 feature 컬럼을 선택합니다."""
    excluded_columns = metadata_columns or METADATA_COLUMNS
    numeric_columns = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    return [column for column in numeric_columns if column not in excluded_columns]


def split_features_target(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Feature matrix와 target vector를 분리합니다."""
    x = df[feature_columns].replace([np.inf, -np.inf], np.nan)
    y = df[target_col].astype(int)
    return x, y


def build_dummy_classifier(random_state: int = 42) -> DummyClassifier:
    """다수 클래스를 예측하는 DummyClassifier를 생성합니다."""
    return DummyClassifier(strategy="most_frequent", random_state=random_state)


def build_random_forest_baseline(random_state: int = 42) -> Pipeline:
    """Median imputer와 RandomForestClassifier로 구성된 baseline pipeline을 생성합니다."""
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", classifier),
        ]
    )


def fit_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """DummyClassifier와 RandomForest baseline 모델을 학습합니다."""
    dummy_model = build_dummy_classifier(random_state=random_state)
    random_forest_model = build_random_forest_baseline(random_state=random_state)

    dummy_model.fit(x_train, y_train)
    random_forest_model.fit(x_train, y_train)
    return {
        "dummy": dummy_model,
        "random_forest": random_forest_model,
    }


def evaluate_binary_classifier(
    model: Any,
    x: pd.DataFrame,
    y_true: pd.Series,
    original_labels: pd.Series,
) -> dict[str, Any]:
    """Binary classifier 성능과 pre_fault recall을 계산합니다."""
    y_pred = model.predict(x)
    y_score = _predict_positive_score(model, x)

    metrics: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "pre_fault_recall": calculate_pre_fault_recall(y_pred, original_labels),
        "pre_fault_count": int((original_labels == "pre_fault").sum()),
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
    if y_score is not None and y_true.nunique() == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


def calculate_pre_fault_recall(
    y_pred: np.ndarray,
    original_labels: pd.Series,
) -> float:
    """pre_fault 원본 라벨 중 위험으로 예측한 비율을 계산합니다."""
    pre_fault_mask = original_labels.reset_index(drop=True).eq("pre_fault")
    if int(pre_fault_mask.sum()) == 0:
        return float("nan")
    return float(np.asarray(y_pred)[pre_fault_mask.to_numpy()].mean())


def summarize_metrics(metrics_by_split: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """split별 주요 scalar metric을 표로 정리합니다."""
    rows = []
    for split_name, metrics in metrics_by_split.items():
        rows.append(
            {
                "split": split_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "pre_fault_recall": metrics["pre_fault_recall"],
                "pre_fault_count": metrics["pre_fault_count"],
            }
        )
    return pd.DataFrame(rows)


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


def get_feature_importance(
    model: Pipeline,
    feature_columns: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """RandomForest feature importance 상위 feature를 반환합니다."""
    classifier = model.named_steps["model"]
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": classifier.feature_importances_,
        }
    )
    return importance_df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def save_model_artifact(
    model: Any,
    output_path: Path,
    feature_columns: list[str],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """모델과 feature metadata를 joblib 파일로 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "label_policy": {
            NORMAL_LABEL: 0,
            **{label: 1 for label in RISK_LABELS},
            **{label: "excluded" for label in EXCLUDED_LABELS},
        },
        "metadata": metadata or {},
    }
    joblib.dump(artifact, output_path)
    return output_path


def _predict_positive_score(model: Any, x: pd.DataFrame) -> np.ndarray | None:
    """ROC-AUC/PR-AUC 계산을 위한 positive class score를 반환합니다."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        if probabilities.shape[1] >= 2:
            return probabilities[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return None
