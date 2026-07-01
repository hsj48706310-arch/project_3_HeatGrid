"""09 LightGBM 이진 분류 모델 유틸리티."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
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


def build_lightgbm_classifier(random_state: int = 42) -> lgb.LGBMClassifier:
    """MVP baseline용 LightGBM 이진 분류 모델을 생성합니다."""
    return lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def fit_lightgbm_classifier(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    random_state: int = 42,
    early_stopping_rounds: int = 50,
) -> lgb.LGBMClassifier:
    """Validation set 기준 early stopping을 적용해 LightGBM을 학습합니다."""
    model = build_lightgbm_classifier(random_state=random_state)
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_validation, y_validation)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    return model


def predict_positive_score(
    model: lgb.LGBMClassifier,
    x: pd.DataFrame,
) -> np.ndarray:
    """위험 class 확률을 반환합니다."""
    return model.predict_proba(x)[:, 1]


def evaluate_threshold(
    y_true: pd.Series,
    y_score: np.ndarray,
    original_labels: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """주어진 threshold에서 이진 분류 성능을 평가합니다."""
    y_pred = (y_score >= threshold).astype(int)
    pre_fault_mask = original_labels.reset_index(drop=True).eq("pre_fault")
    pre_fault_count = int(pre_fault_mask.sum())
    pre_fault_detected = int(y_pred[pre_fault_mask.to_numpy()].sum()) if pre_fault_count > 0 else 0
    confusion = confusion_matrix(y_true, y_pred, labels=[0, 1])
    false_positive = int(confusion[0, 1])
    normal_count = int((y_true == 0).sum())

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "pre_fault_recall": np.nan if pre_fault_count == 0 else pre_fault_detected / pre_fault_count,
        "pre_fault_detected": pre_fault_detected,
        "pre_fault_count": pre_fault_count,
        "false_positive": false_positive,
        "false_positive_rate": np.nan if normal_count == 0 else false_positive / normal_count,
        "confusion_matrix": confusion,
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


def compare_thresholds(
    y_true: pd.Series,
    y_score: np.ndarray,
    original_labels: pd.Series,
    thresholds: list[float],
) -> pd.DataFrame:
    """여러 threshold의 주요 성능을 비교합니다."""
    rows = []
    for threshold in thresholds:
        metrics = evaluate_threshold(y_true, y_score, original_labels, threshold)
        rows.append(
            {
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "pre_fault_recall": metrics["pre_fault_recall"],
                "false_positive": metrics["false_positive"],
                "false_positive_rate": metrics["false_positive_rate"],
            }
        )
    return pd.DataFrame(rows)


def build_prediction_results(
    df: pd.DataFrame,
    y_score: np.ndarray,
    selected_threshold: float,
    thresholds: list[float],
    score_col: str = "risk_probability",
) -> pd.DataFrame:
    """10단계 평가에서 재사용할 probability와 threshold별 예측 결과를 생성합니다."""
    result = df.copy()
    result[score_col] = y_score
    result["selected_threshold"] = selected_threshold
    result["pred_risk"] = (y_score >= selected_threshold).astype(int)

    for threshold in thresholds:
        threshold_suffix = f"{threshold:.2f}".replace(".", "_")
        result[f"pred_risk_threshold_{threshold_suffix}"] = (y_score >= threshold).astype(int)
    return result


def select_threshold(
    threshold_table: pd.DataFrame,
    min_pre_fault_recall: float = 0.85,
) -> float:
    """pre_fault recall 최소 기준을 만족하는 후보 중 오탐이 적은 threshold를 선택합니다."""
    candidates = threshold_table[threshold_table["pre_fault_recall"] >= min_pre_fault_recall].copy()
    if candidates.empty:
        candidates = threshold_table.copy()
    candidates = candidates.sort_values(
        ["false_positive", "f1", "precision", "pre_fault_recall"],
        ascending=[True, False, False, False],
    )
    return float(candidates.iloc[0]["threshold"])


def summarize_metrics(metrics_by_split: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """split별 주요 metric을 표로 정리합니다."""
    rows = []
    for split_name, metrics in metrics_by_split.items():
        rows.append(
            {
                "split": split_name,
                "threshold": metrics["threshold"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "pre_fault_recall": metrics["pre_fault_recall"],
                "false_positive": metrics["false_positive"],
                "false_positive_rate": metrics["false_positive_rate"],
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
    model: lgb.LGBMClassifier,
    feature_columns: list[str],
    top_n: int = 20,
    importance_type: str = "gain",
) -> pd.DataFrame:
    """LightGBM feature importance 상위 feature를 반환합니다."""
    booster = model.booster_
    importance = booster.feature_importance(importance_type=importance_type)
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": importance,
        }
    )
    return importance_df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def save_lightgbm_artifact(
    model: lgb.LGBMClassifier,
    output_path: Path,
    feature_columns: list[str],
    selected_threshold: float,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """LightGBM 모델과 threshold, feature metadata를 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "selected_threshold": selected_threshold,
        "label_policy": {
            "normal_candidate": 0,
            "pre_fault": 1,
            "fault": 1,
            "disturbance_marker": 1,
            "uncertain": "excluded",
            "unlabeled": "excluded",
        },
        "metadata": metadata or {},
    }
    joblib.dump(artifact, output_path)
    return output_path
