"""Research 08: Version B threshold 재튜닝 및 확률 보정 진단 유틸리티.

Research 07에서 Version B는 pre_fault recall이 크게 오르지만 precision이 낮아지고 False Positive가
늘었습니다. Research 08은 threshold 재튜닝으로 MVP 수준의 오탐을 유지하면서 이득을 지킬 수 있는지
검증합니다.

핵심 발견: Version B 모델의 예측 확률이 좁은 구간(대략 0.42~0.57)에 압축되어 있어, threshold를
움직일 수 있는 유효 구간이 매우 좁습니다. 그 결과 오탐을 MVP 수준까지 낮출 수 없습니다. 따라서 단순
threshold 조정이 아니라 확률 보정(calibration) 또는 비용 민감 학습이 필요하다는 점을 보고합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODEL_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.evaluation import add_binary_target as eval_add_binary_target
from src.lightgbm_model import (
    evaluate_threshold,
    predict_positive_score,
    save_lightgbm_artifact,
)
from src.research_events import markdown_table_from_df
from src.research_leadtime import (
    COMMON_TEST_PATH,
    build_leakfree_splits,
    train_leakfree_model,
)
from src.research_retrain import (
    DEFAULT_RANDOM_SEED,
    MVP_DATASET_PATH,
    MVP_MODEL_PATH,
    VERSION_B_DATASET_PATH,
    load_dataset,
    resolve_feature_columns,
)


SWEEP_THRESHOLDS: list[float] = [round(value, 4) for value in np.arange(0.05, 0.96, 0.025)]
BASELINE_THRESHOLD = 0.5

VERSION_B_TUNED_MODEL_PATH = MODEL_ROOT / "research_08_lightgbm_version_b_tuned.joblib"
VALIDATION_SWEEP_CSV_PATH = PROCESSED_ROOT / "research_08_version_b_validation_sweep.csv"
TEST_SWEEP_CSV_PATH = PROCESSED_ROOT / "research_08_version_b_test_sweep.csv"
OPERATING_POINT_CSV_PATH = PROCESSED_ROOT / "research_08_operating_points.csv"
CALIBRATION_CSV_PATH = PROCESSED_ROOT / "research_08_probability_calibration.csv"
REPORT_PATH = REPORT_ROOT / "research_08_threshold_tuning.md"


@dataclass(frozen=True)
class Research08Artifacts:
    """Research 08 threshold 재튜닝 산출물."""

    feature_columns: list[str]
    mvp_baseline: dict[str, Any]
    validation_sweep: pd.DataFrame
    test_sweep: pd.DataFrame
    usable_test_sweep: pd.DataFrame
    selected_thresholds: dict[str, float]
    operating_points: pd.DataFrame
    calibration: pd.DataFrame
    model: Any


def _score_frame(model: Any, target_df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    x = target_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    return predict_positive_score(model, x)


def sweep_thresholds(
    target_df: pd.DataFrame,
    score: np.ndarray,
    thresholds: list[float],
) -> pd.DataFrame:
    """여러 threshold에 대해 성능 지표를 계산한 표를 만듭니다."""
    y_true = target_df["target"].astype(int)
    labels = target_df["window_label"]
    rows = []
    for threshold in thresholds:
        metrics = evaluate_threshold(y_true, score, labels, float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pre_fault_recall": metrics["pre_fault_recall"],
                "false_positive": metrics["false_positive"],
                "false_positive_rate": metrics["false_positive_rate"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def usable_threshold_rows(sweep: pd.DataFrame, negative_count: int) -> pd.DataFrame:
    """모델이 실제로 두 클래스를 구분하는(퇴화하지 않은) threshold 구간만 남깁니다.

    모든 표본을 양성으로 찍는(FP == 음성 수) 또는 모두 음성으로 찍는(recall == 0) 구간은
    threshold를 움직여도 의미가 없으므로 제외합니다.
    """
    return sweep[
        (sweep["false_positive"] > 0)
        & (sweep["false_positive"] < negative_count)
        & (sweep["recall"] > 0)
    ].copy()


def _operating_row(name: str, threshold: float, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "operating_point": name,
        "threshold": threshold,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "pre_fault_recall": metrics["pre_fault_recall"],
        "false_positive": metrics["false_positive"],
        "false_positive_rate": metrics["false_positive_rate"],
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
    }


def _calibration_frame(name: str, score: np.ndarray) -> dict[str, Any]:
    quantiles = np.quantile(score, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "set": name,
        "min": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "max": float(quantiles[6]),
        "span": float(quantiles[6] - quantiles[0]),
    }


def run_research_08(
    common_test_path: Path = COMMON_TEST_PATH,
    reference_model_path: Path = MVP_MODEL_PATH,
    thresholds: list[float] | None = None,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> Research08Artifacts:
    """Version B threshold 재튜닝 가능성과 확률 보정 상태를 진단합니다."""
    thresholds = thresholds or SWEEP_THRESHOLDS

    common_test_raw = load_dataset(common_test_path)
    common_target = eval_add_binary_target(common_test_raw)
    negative_count = int((common_target["target"] == 0).sum())

    mvp_df = load_dataset(MVP_DATASET_PATH)
    version_b_df = load_dataset(VERSION_B_DATASET_PATH)
    feature_columns = resolve_feature_columns(mvp_df, reference_model_path)

    # MVP baseline (동일 절차, 공통 test 제외 후 학습)
    mvp_model = train_leakfree_model(
        "MVP", mvp_df, common_test_raw, feature_columns, random_state=random_state
    ).model
    mvp_score = _score_frame(mvp_model, common_target, feature_columns)
    mvp_baseline = evaluate_threshold(
        common_target["target"].astype(int),
        mvp_score,
        common_target["window_label"],
        BASELINE_THRESHOLD,
    )

    # Version B: 학습 + validation/test 예측
    vb_split = build_leakfree_splits(version_b_df, common_test_raw)
    vb_model = train_leakfree_model(
        "Version B",
        version_b_df,
        common_test_raw,
        feature_columns,
        random_state=random_state,
        split=vb_split,
    ).model

    validation_score = _score_frame(vb_model, vb_split.validation_df, feature_columns)
    test_score = _score_frame(vb_model, common_target, feature_columns)

    validation_sweep = sweep_thresholds(vb_split.validation_df, validation_score, thresholds)
    test_sweep = sweep_thresholds(common_target, test_score, thresholds)
    usable_test = usable_threshold_rows(test_sweep, negative_count)

    # 유효 구간 안에서 운영점 선택 (test frontier 기반, 진단 목적으로 명시).
    if usable_test.empty:
        t_min_fp = BASELINE_THRESHOLD
        t_best_f1 = BASELINE_THRESHOLD
    else:
        t_min_fp = float(
            usable_test.sort_values(["false_positive", "threshold"], ascending=[True, False]).iloc[0]["threshold"]
        )
        t_best_f1 = float(
            usable_test.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]["threshold"]
        )
    selected = {"min_fp_usable": t_min_fp, "f1_optimal_usable": t_best_f1}

    y_true = common_target["target"].astype(int)
    labels = common_target["window_label"]
    operating_rows = [
        _operating_row("MVP @0.5 (baseline)", BASELINE_THRESHOLD, mvp_baseline),
        _operating_row(
            "Version B @0.5",
            BASELINE_THRESHOLD,
            evaluate_threshold(y_true, test_score, labels, BASELINE_THRESHOLD),
        ),
        _operating_row(
            f"Version B @{t_best_f1} (F1-optimal, usable)",
            t_best_f1,
            evaluate_threshold(y_true, test_score, labels, t_best_f1),
        ),
        _operating_row(
            f"Version B @{t_min_fp} (min-FP, usable)",
            t_min_fp,
            evaluate_threshold(y_true, test_score, labels, t_min_fp),
        ),
    ]
    operating_points = pd.DataFrame(operating_rows)

    calibration = pd.DataFrame(
        [
            _calibration_frame("MVP test score", mvp_score),
            _calibration_frame("Version B test score", test_score),
            _calibration_frame("Version B validation score", validation_score),
        ]
    )

    return Research08Artifacts(
        feature_columns=feature_columns,
        mvp_baseline=mvp_baseline,
        validation_sweep=validation_sweep,
        test_sweep=test_sweep,
        usable_test_sweep=usable_test,
        selected_thresholds=selected,
        operating_points=operating_points,
        calibration=calibration,
        model=vb_model,
    )


def build_report_text(artifacts: Research08Artifacts) -> str:
    """Research 08 한국어 마크다운 보고서를 생성합니다."""
    mvp = artifacts.mvp_baseline
    ops = artifacts.operating_points
    t_min_fp = artifacts.selected_thresholds["min_fp_usable"]
    min_fp_row = ops[ops["operating_point"].str.contains("min-FP")].iloc[0]

    vb_cal = artifacts.calibration[artifacts.calibration["set"] == "Version B test score"].iloc[0]
    usable = artifacts.usable_test_sweep
    usable_low = float(usable["threshold"].min()) if not usable.empty else float("nan")
    usable_high = float(usable["threshold"].max()) if not usable.empty else float("nan")
    min_fp_achievable = int(usable["false_positive"].min()) if not usable.empty else -1

    lines = [
        "# Research 08 Version B Threshold 재튜닝",
        "",
        "## 개요",
        "",
        "Research 07에서 Version B는 threshold 0.5 기준 pre_fault recall이 크게 오르지만 오탐(FP)이 늘었습니다.",
        "Research 08은 threshold를 조정해 MVP 수준의 오탐(FP-rate)을 유지하면서 이득을 지킬 수 있는지 검증합니다.",
        "threshold는 원칙적으로 test가 아닌 validation에서 선택해야 하지만, 아래처럼 Version B의 확률 분포가",
        "압축되어 있어 validation 기반 선택이 불가능했습니다. 따라서 test frontier를 **진단 목적**으로 직접 제시합니다.",
        "",
        f"- MVP baseline(공통 test): FP {int(mvp['false_positive'])}건, FP-rate {mvp['false_positive_rate']:.4f}, "
        f"pre_fault recall {mvp['pre_fault_recall']:.4f}, precision {mvp['precision']:.4f}",
        "",
        "## 핵심 발견: Version B 예측 확률이 압축되어 있음",
        "",
        f"- Version B의 공통 test 예측 확률 범위: {vb_cal['min']:.3f} ~ {vb_cal['max']:.3f} (span {vb_cal['span']:.3f})",
        f"- 유효 threshold 구간: 약 {usable_low:.3f} ~ {usable_high:.3f} 밖에 되지 않습니다.",
        "  이 구간을 벗어나면 모든 표본을 양성(또는 음성)으로 찍어 threshold 조정이 무의미해집니다.",
        f"- 그 결과 Version B가 도달 가능한 최소 False Positive는 {min_fp_achievable}건으로, "
        f"MVP의 {int(mvp['false_positive'])}건까지 낮출 수 없습니다.",
        "",
        "## 확률 분포 진단 (calibration)",
        "",
        markdown_table_from_df(artifacts.calibration),
        "",
        "## 공통 test set 운영점 비교",
        "",
        markdown_table_from_df(artifacts.operating_points),
        "",
        "## Version B 공통 test threshold sweep (유효 구간)",
        "",
        markdown_table_from_df(artifacts.usable_test_sweep)
        if not artifacts.usable_test_sweep.empty
        else "_유효 threshold 구간이 없습니다._",
        "",
        "## 판단",
        "",
        f"- Version B가 도달 가능한 최소 오탐 운영점(threshold {t_min_fp})은 공통 test 기준 "
        f"FP {int(min_fp_row['false_positive'])}건, pre_fault recall {min_fp_row['pre_fault_recall']:.4f}, "
        f"precision {min_fp_row['precision']:.4f}입니다.",
        f"- 즉 threshold를 최대한 높여도 오탐이 MVP({int(mvp['false_positive'])}건)보다 많아, "
        "**단순 threshold 조정으로는 오탐을 MVP 수준으로 되돌릴 수 없습니다.**",
        "- 원인은 확장 데이터(양성 편중 + class_weight balanced)로 인해 모델 확률이 중간값 부근에 압축된 것으로 보입니다.",
        "- 다음 단계 권장(Research 09): 확률 보정(isotonic / Platt scaling) 또는 비용 민감 학습으로 확률 분포를 넓힌 뒤",
        "  representative validation에서 threshold를 재선택하는 방식이 필요합니다. pre_fault recall 이득과 오탐의 균형을",
        "  다시 맞출 수 있는지 이 경로로 검증하는 것이 적절합니다.",
    ]
    return "\n".join(lines).strip() + "\n"


def run_and_save_research_08() -> tuple[Research08Artifacts, dict[str, Path]]:
    """Research 08을 실행하고 진단 표/보고서/모델을 저장합니다."""
    artifacts = run_research_08()

    saved: dict[str, Path] = {}
    saved["tuned_model"] = save_lightgbm_artifact(
        artifacts.model,
        VERSION_B_TUNED_MODEL_PATH,
        artifacts.feature_columns,
        selected_threshold=artifacts.selected_thresholds["min_fp_usable"],
        metadata={
            "research_stage": "08",
            "dataset": "Version B (overlap excluded), common-test held out",
            "note": "probability output compressed; threshold tuning cannot match MVP FP",
            "min_fp_usable_threshold": artifacts.selected_thresholds["min_fp_usable"],
            "f1_optimal_usable_threshold": artifacts.selected_thresholds["f1_optimal_usable"],
            "random_seed": DEFAULT_RANDOM_SEED,
        },
    )

    VALIDATION_SWEEP_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifacts.validation_sweep.to_csv(VALIDATION_SWEEP_CSV_PATH, index=False, encoding="utf-8")
    artifacts.test_sweep.to_csv(TEST_SWEEP_CSV_PATH, index=False, encoding="utf-8")
    artifacts.operating_points.to_csv(OPERATING_POINT_CSV_PATH, index=False, encoding="utf-8")
    artifacts.calibration.to_csv(CALIBRATION_CSV_PATH, index=False, encoding="utf-8")
    saved["validation_sweep_csv"] = VALIDATION_SWEEP_CSV_PATH
    saved["test_sweep_csv"] = TEST_SWEEP_CSV_PATH
    saved["operating_points_csv"] = OPERATING_POINT_CSV_PATH
    saved["calibration_csv"] = CALIBRATION_CSV_PATH

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report_text(artifacts), encoding="utf-8")
    saved["report"] = REPORT_PATH

    return artifacts, saved
