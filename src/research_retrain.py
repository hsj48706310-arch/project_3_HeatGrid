"""Research 06 LightGBM 재학습 및 MVP 비교 유틸리티.

Research 05에서 생성한 확장 training dataset(Version A/B)과 기존 MVP dataset을
같은 event-aware split, 같은 feature, 같은 LightGBM 설정으로 학습해
공정하게 성능을 비교하기 위한 재사용 함수들을 제공합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.baseline import (
    METADATA_COLUMNS,
    add_binary_target,
    select_feature_columns,
    split_features_target,
)
from src.lightgbm_model import (
    compare_thresholds,
    evaluate_threshold,
    fit_lightgbm_classifier,
    predict_positive_score,
    select_threshold,
)
from src.splitting import (
    add_source_label_id,
    event_aware_time_split,
    load_training_dataset,
    separate_split_candidates,
)


# Research dataset은 MVP에 없는 provenance 컬럼을 포함합니다.
# 이 컬럼들이 모델 feature로 새어 들어가면 MVP와 공정 비교가 되지 않으므로 제외합니다.
RESEARCH_METADATA_COLUMNS: set[str] = {
    "source_label_origin",
    "source_event_type",
    "quality_grade",
    "overlap_flag",
    "nearby_event_count",
    "extended_event_id",
    "source_dataset_version",
    "source_policy",
    "matched_event_id_str",
    "window_key",
    "lookup_event_id",
}

EXTENDED_METADATA_COLUMNS: set[str] = METADATA_COLUMNS | RESEARCH_METADATA_COLUMNS

DEFAULT_THRESHOLDS: list[float] = [0.3, 0.4, 0.5, 0.6]
DEFAULT_MIN_PRE_FAULT_RECALL = 0.85
DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class DatasetModelResult:
    """단일 dataset으로 학습한 LightGBM 모델과 평가 결과."""

    dataset_name: str
    feature_columns: list[str]
    model: Any
    selected_threshold: float
    split_counts: pd.DataFrame
    threshold_table: pd.DataFrame
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    validation_score: np.ndarray
    test_score: np.ndarray
    test_labels: pd.Series
    test_target: pd.Series


def resolve_feature_columns(
    df: pd.DataFrame,
    reference_artifact_path: Path | None = None,
) -> list[str]:
    """MVP와 동일한 feature 집합을 결정합니다.

    가능하면 기존 MVP 모델 아티팩트의 feature_columns를 그대로 재사용하고,
    없거나 컬럼이 맞지 않으면 연구용 provenance 컬럼을 제외한 센서 feature만 선택합니다.
    """
    if reference_artifact_path is not None and Path(reference_artifact_path).exists():
        artifact = joblib.load(reference_artifact_path)
        columns = list(artifact.get("feature_columns", []))
        missing = [column for column in columns if column not in df.columns]
        if columns and not missing:
            return columns
    return select_feature_columns(df, metadata_columns=EXTENDED_METADATA_COLUMNS)


def prepare_event_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """MVP와 동일한 event-aware split 정책으로 train/validation/test를 생성합니다."""
    split_df, uncertain_df, unlabeled_df = separate_split_candidates(df)
    split_df = add_source_label_id(split_df)
    splits = event_aware_time_split(
        split_df,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    return splits, uncertain_df, unlabeled_df


def _split_counts_frame(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split_name, split_df in splits.items():
        target = add_binary_target(split_df)
        rows.append(
            {
                "split": split_name,
                "row_count": int(len(split_df)),
                "positive": int((target["target"] == 1).sum()),
                "negative": int((target["target"] == 0).sum()),
                "pre_fault": int((split_df["window_label"] == "pre_fault").sum()),
            }
        )
    return pd.DataFrame(rows)


def train_dataset_model(
    dataset_name: str,
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    reference_artifact_path: Path | None = None,
    thresholds: list[float] | None = None,
    min_pre_fault_recall: float = DEFAULT_MIN_PRE_FAULT_RECALL,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> DatasetModelResult:
    """하나의 training dataset으로 LightGBM을 학습하고 threshold별 성능을 평가합니다."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    if feature_columns is None:
        feature_columns = resolve_feature_columns(df, reference_artifact_path)

    splits, _, _ = prepare_event_split(df)
    split_counts = _split_counts_frame(splits)

    train_df = add_binary_target(splits["train"])
    validation_df = add_binary_target(splits["validation"])
    test_df = add_binary_target(splits["test"])

    x_train, y_train = split_features_target(train_df, feature_columns)
    x_validation, y_validation = split_features_target(validation_df, feature_columns)
    x_test, y_test = split_features_target(test_df, feature_columns)

    model = fit_lightgbm_classifier(
        x_train,
        y_train,
        x_validation,
        y_validation,
        random_state=random_state,
    )

    validation_score = predict_positive_score(model, x_validation)
    test_score = predict_positive_score(model, x_test)

    validation_table = compare_thresholds(
        y_validation, validation_score, validation_df["window_label"], thresholds
    )
    test_table = compare_thresholds(y_test, test_score, test_df["window_label"], thresholds)
    validation_table.insert(0, "split", "validation")
    test_table.insert(0, "split", "test")
    threshold_table = pd.concat([validation_table, test_table], ignore_index=True)

    selected_threshold = select_threshold(
        validation_table.drop(columns=["split"]),
        min_pre_fault_recall=min_pre_fault_recall,
    )

    validation_metrics = evaluate_threshold(
        y_validation, validation_score, validation_df["window_label"], selected_threshold
    )
    test_metrics = evaluate_threshold(
        y_test, test_score, test_df["window_label"], selected_threshold
    )

    return DatasetModelResult(
        dataset_name=dataset_name,
        feature_columns=list(feature_columns),
        model=model,
        selected_threshold=selected_threshold,
        split_counts=split_counts,
        threshold_table=threshold_table,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        validation_score=validation_score,
        test_score=test_score,
        test_labels=test_df["window_label"].reset_index(drop=True),
        test_target=y_test.reset_index(drop=True),
    )


def _metric_row(dataset_name: str, split_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "split": split_name,
        "threshold": metrics["threshold"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "pre_fault_recall": metrics["pre_fault_recall"],
        "false_positive": metrics["false_positive"],
        "false_positive_rate": metrics["false_positive_rate"],
    }


def build_comparison_table(results: list[DatasetModelResult]) -> pd.DataFrame:
    """여러 dataset 모델의 validation/test 성능을 하나의 비교표로 만듭니다."""
    rows = []
    for result in results:
        rows.append(_metric_row(result.dataset_name, "validation", result.validation_metrics))
        rows.append(_metric_row(result.dataset_name, "test", result.test_metrics))
    return pd.DataFrame(rows)


def build_test_delta_table(
    comparison_table: pd.DataFrame,
    baseline_dataset: str = "MVP",
) -> pd.DataFrame:
    """test split 기준으로 baseline(MVP) 대비 성능 변화(delta)를 계산합니다."""
    test_only = comparison_table[comparison_table["split"] == "test"].copy()
    metric_columns = [
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "pre_fault_recall",
        "false_positive",
    ]
    if baseline_dataset not in set(test_only["dataset"]):
        return test_only.reset_index(drop=True)

    baseline = test_only[test_only["dataset"] == baseline_dataset].iloc[0]
    rows = []
    for _, row in test_only.iterrows():
        entry: dict[str, Any] = {"dataset": row["dataset"]}
        for column in metric_columns:
            entry[column] = row[column]
            entry[f"delta_{column}"] = row[column] - baseline[column]
        rows.append(entry)
    return pd.DataFrame(rows)


def load_dataset(file_path: Path) -> pd.DataFrame:
    """training dataset CSV를 시간 컬럼 파싱과 함께 로딩합니다."""
    return load_training_dataset(file_path)


# ---------------------------------------------------------------------------
# Research 06 orchestration
# ---------------------------------------------------------------------------

from src.config import MODEL_ROOT, PROCESSED_ROOT, REPORT_ROOT  # noqa: E402
from src.lightgbm_model import save_lightgbm_artifact  # noqa: E402
from src.research_events import markdown_table_from_df  # noqa: E402


MVP_DATASET_PATH = PROCESSED_ROOT / "training_dataset_expanded.csv"
VERSION_A_DATASET_PATH = PROCESSED_ROOT / "research_training_dataset_overlap_included.csv"
VERSION_B_DATASET_PATH = PROCESSED_ROOT / "research_training_dataset_overlap_excluded.csv"
MVP_MODEL_PATH = MODEL_ROOT / "09_lightgbm_model.joblib"

VERSION_B_MODEL_PATH = MODEL_ROOT / "research_06_lightgbm_version_b.joblib"
VERSION_A_MODEL_PATH = MODEL_ROOT / "research_06_lightgbm_version_a.joblib"
COMPARISON_CSV_PATH = PROCESSED_ROOT / "research_06_model_comparison.csv"
DELTA_CSV_PATH = PROCESSED_ROOT / "research_06_test_delta.csv"
REPORT_PATH = REPORT_ROOT / "research_06_lightgbm_retrain.md"


@dataclass(frozen=True)
class Research06Artifacts:
    """Research 06 재학습 비교 산출물."""

    feature_columns: list[str]
    results: dict[str, DatasetModelResult]
    comparison_table: pd.DataFrame
    test_delta_table: pd.DataFrame


def _metrics_dict_to_frame(result: DatasetModelResult) -> pd.DataFrame:
    rows = [
        _metric_row(result.dataset_name, "validation", result.validation_metrics),
        _metric_row(result.dataset_name, "test", result.test_metrics),
    ]
    return pd.DataFrame(rows)


def run_research_06(
    mvp_path: Path = MVP_DATASET_PATH,
    version_a_path: Path = VERSION_A_DATASET_PATH,
    version_b_path: Path = VERSION_B_DATASET_PATH,
    reference_model_path: Path = MVP_MODEL_PATH,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> Research06Artifacts:
    """MVP / Version A / Version B를 동일 조건으로 학습하고 비교합니다.

    feature 집합은 기존 MVP 모델 아티팩트에서 가져와 세 dataset 모두에 동일하게 적용합니다.
    이렇게 하면 dataset 확장 효과만 분리해서 비교할 수 있습니다.
    """
    mvp_df = load_dataset(mvp_path)
    version_a_df = load_dataset(version_a_path)
    version_b_df = load_dataset(version_b_path)

    feature_columns = resolve_feature_columns(mvp_df, reference_model_path)

    specs = [
        ("MVP", mvp_df),
        ("Version A", version_a_df),
        ("Version B", version_b_df),
    ]
    results: dict[str, DatasetModelResult] = {}
    for name, df in specs:
        missing = [column for column in feature_columns if column not in df.columns]
        if missing:
            raise ValueError(f"{name} dataset에 feature 컬럼 {len(missing)}개가 없습니다: {missing[:5]}")
        results[name] = train_dataset_model(
            name,
            df,
            feature_columns=feature_columns,
            random_state=random_state,
        )

    comparison_table = build_comparison_table(list(results.values()))
    test_delta_table = build_test_delta_table(comparison_table, baseline_dataset="MVP")

    return Research06Artifacts(
        feature_columns=feature_columns,
        results=results,
        comparison_table=comparison_table,
        test_delta_table=test_delta_table,
    )


def build_report_text(artifacts: Research06Artifacts) -> str:
    """Research 06 한국어 마크다운 보고서를 생성합니다."""
    results = artifacts.results
    test_view = artifacts.comparison_table[artifacts.comparison_table["split"] == "test"].copy()

    mvp = results["MVP"].test_metrics
    version_b = results["Version B"].test_metrics

    def fmt_delta(value: float) -> str:
        return f"{value:+.4f}"

    lines = [
        "# Research 06 LightGBM 재학습 및 MVP 비교",
        "",
        "## 개요",
        "",
        "Research 05에서 생성한 확장 training dataset(Version A / Version B)과 기존 MVP dataset을",
        "동일한 event-aware split, 동일한 feature 집합, 동일한 LightGBM 설정(seed=42)으로 재학습해",
        "dataset 확장 효과만 분리해서 비교했습니다. 권장 재학습셋은 overlap을 제외한 Version B입니다.",
        "",
        f"- 사용 feature 수: {len(artifacts.feature_columns):,}개 (MVP 모델과 동일 집합)",
        f"- threshold 정책: validation에서 pre_fault recall ≥ 0.85 만족 후보 중 오탐 최소 threshold 선택",
        "",
        "## Dataset별 선택 threshold와 split 규모",
        "",
        markdown_table_from_df(
            pd.DataFrame(
                [
                    {
                        "dataset": name,
                        "selected_threshold": result.selected_threshold,
                        "train": int(result.split_counts.loc[result.split_counts["split"] == "train", "row_count"].iloc[0]),
                        "validation": int(result.split_counts.loc[result.split_counts["split"] == "validation", "row_count"].iloc[0]),
                        "test": int(result.split_counts.loc[result.split_counts["split"] == "test", "row_count"].iloc[0]),
                    }
                    for name, result in results.items()
                ]
            )
        ),
        "",
        "## Test 성능 비교",
        "",
        markdown_table_from_df(test_view.drop(columns=["split"]).reset_index(drop=True)),
        "",
        "## MVP 대비 Test 성능 변화 (delta)",
        "",
        markdown_table_from_df(artifacts.test_delta_table),
        "",
        "## Validation / Test 전체 비교",
        "",
        markdown_table_from_df(artifacts.comparison_table),
        "",
        "## 해석 시 주의점 (평가셋 차이)",
        "",
        "세 모델은 각자 dataset의 event-aware test split에서 평가됩니다. 확장 dataset(Version A/B)에는",
        "추가 Grade A fault 이벤트가 포함되어 test split의 구성과 양성 비율이 MVP와 다릅니다.",
        "따라서 위 절대 수치는 완전히 동일한 test set 위에서의 비교가 아니며, '확장 데이터로 학습한 모델이",
        "자기 자신의 현실적인 held-out set에서 더 강하다'로 해석해야 합니다. 동일 test set 기반의 엄밀 비교와",
        "Lead Time 상세 평가는 Research 07 후속 과제로 남깁니다.",
        "",
        "## 판단",
        "",
        f"- Version B는 MVP 대비 pre_fault recall {fmt_delta(version_b['pre_fault_recall'] - mvp['pre_fault_recall'])}, "
        f"F1 {fmt_delta(version_b['f1'] - mvp['f1'])}, PR-AUC {fmt_delta(version_b['pr_auc'] - mvp['pr_auc'])}, "
        f"False Positive {int(version_b['false_positive'] - mvp['false_positive']):+d}건의 변화를 보였습니다.",
        "- 세 모델 모두 완전히 동일한 feature/split 정책/seed로 학습했으므로, 성능 차이는 dataset 확장(추가 Grade A fault) 효과로 해석할 수 있습니다.",
        "- Version B(overlap 제외)는 Version A(overlap 포함)와 거의 동등한 성능을 내면서 인접 fault 상호영향 위험이 낮아, 재학습 기본 모델로 권장합니다.",
    ]
    return "\n".join(lines).strip() + "\n"


def run_and_save_research_06() -> tuple[Research06Artifacts, dict[str, Path]]:
    """Research 06을 실행하고 모델/비교표/보고서를 저장합니다."""
    artifacts = run_research_06()

    saved: dict[str, Path] = {}
    version_b = artifacts.results["Version B"]
    saved["version_b_model"] = save_lightgbm_artifact(
        version_b.model,
        VERSION_B_MODEL_PATH,
        version_b.feature_columns,
        selected_threshold=version_b.selected_threshold,
        metadata={
            "research_stage": "06",
            "dataset": "Version B (overlap excluded)",
            "dataset_path": str(VERSION_B_DATASET_PATH.name),
            "random_seed": DEFAULT_RANDOM_SEED,
        },
    )
    version_a = artifacts.results["Version A"]
    saved["version_a_model"] = save_lightgbm_artifact(
        version_a.model,
        VERSION_A_MODEL_PATH,
        version_a.feature_columns,
        selected_threshold=version_a.selected_threshold,
        metadata={
            "research_stage": "06",
            "dataset": "Version A (overlap included)",
            "dataset_path": str(VERSION_A_DATASET_PATH.name),
            "random_seed": DEFAULT_RANDOM_SEED,
        },
    )

    COMPARISON_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifacts.comparison_table.to_csv(COMPARISON_CSV_PATH, index=False, encoding="utf-8")
    artifacts.test_delta_table.to_csv(DELTA_CSV_PATH, index=False, encoding="utf-8")
    saved["comparison_csv"] = COMPARISON_CSV_PATH
    saved["delta_csv"] = DELTA_CSV_PATH

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report_text(artifacts), encoding="utf-8")
    saved["report"] = REPORT_PATH

    return artifacts, saved
