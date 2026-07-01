"""윈도우 단위 feature 생성 유틸리티."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_ROOT


WINDOW_METADATA_COLUMNS = [
    "window_id",
    "manufacturer",
    "substation_id",
    "window_start",
    "window_end",
    "window_size_minutes",
    "stride_minutes",
    "row_count",
    "first_timestamp",
    "last_timestamp",
    "window_label",
    "matched_interval_type",
    "matched_event_id",
    "matched_fault_type",
    "overlap_count",
    "recommended_for_training",
    "exclude_reason",
]

OPERATIONAL_METADATA_COLUMNS = {
    "manufacturer",
    "substation_id",
    "source_file",
    "timestamp",
}


def load_window_dataset(file_path: Path) -> pd.DataFrame:
    """윈도우 데이터셋을 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["window_start", "window_end", "first_timestamp", "last_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def load_operational_data(file_path: Path) -> pd.DataFrame:
    """전처리 운영 데이터를 로딩하고 timestamp를 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def infer_numeric_sensor_columns(
    operational_df: pd.DataFrame,
    min_numeric_ratio: float = 0.8,
) -> list[str]:
    """수치형 feature 생성에 사용할 센서 컬럼을 추론합니다."""
    sensor_columns = [
        column for column in operational_df.columns if column not in OPERATIONAL_METADATA_COLUMNS
    ]
    numeric_columns = []

    for column in sensor_columns:
        converted = pd.to_numeric(operational_df[column], errors="coerce")
        non_missing_count = int(operational_df[column].notna().sum())
        numeric_count = int(converted.notna().sum())
        numeric_ratio = numeric_count / non_missing_count if non_missing_count else 0.0
        if numeric_ratio >= min_numeric_ratio:
            numeric_columns.append(column)

    return numeric_columns


def prepare_numeric_operational_data(
    operational_df: pd.DataFrame,
    numeric_sensor_columns: list[str],
) -> pd.DataFrame:
    """선택된 센서 컬럼을 numeric으로 변환한 운영 데이터를 반환합니다."""
    result = operational_df.copy()
    for column in numeric_sensor_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def calculate_slope(values: pd.Series) -> float:
    """윈도우 내부 값의 단순 선형 기울기를 계산합니다."""
    clean_values = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean_values) < 2:
        return np.nan
    x = np.arange(len(clean_values), dtype=float)
    y = clean_values.to_numpy(dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def select_window_rows(
    operational_df: pd.DataFrame,
    window_row: pd.Series,
) -> pd.DataFrame:
    """단일 윈도우 시간 범위에 해당하는 운영 데이터 행을 선택합니다."""
    mask = (
        (operational_df["manufacturer"] == window_row["manufacturer"])
        & (operational_df["substation_id"] == window_row["substation_id"])
        & (operational_df["timestamp"] >= window_row["window_start"])
        & (operational_df["timestamp"] < window_row["window_end"])
    )
    return operational_df.loc[mask].sort_values("timestamp")


def calculate_sensor_features(
    window_values: pd.DataFrame,
    numeric_sensor_columns: list[str],
) -> dict:
    """단일 윈도우의 센서별 통계 feature를 계산합니다."""
    features = {}
    row_count = len(window_values)

    for column in numeric_sensor_columns:
        values = pd.to_numeric(window_values[column], errors="coerce")
        non_missing_values = values.dropna()
        prefix = f"{column}__"

        features[f"{prefix}mean"] = float(non_missing_values.mean()) if not non_missing_values.empty else np.nan
        features[f"{prefix}std"] = float(non_missing_values.std()) if len(non_missing_values) > 1 else np.nan
        features[f"{prefix}min"] = float(non_missing_values.min()) if not non_missing_values.empty else np.nan
        features[f"{prefix}max"] = float(non_missing_values.max()) if not non_missing_values.empty else np.nan
        features[f"{prefix}first"] = float(non_missing_values.iloc[0]) if not non_missing_values.empty else np.nan
        features[f"{prefix}last"] = float(non_missing_values.iloc[-1]) if not non_missing_values.empty else np.nan
        features[f"{prefix}delta"] = (
            float(non_missing_values.iloc[-1] - non_missing_values.iloc[0])
            if len(non_missing_values) > 1
            else np.nan
        )
        features[f"{prefix}missing_rate"] = float(values.isna().sum() / row_count) if row_count else np.nan
        features[f"{prefix}slope"] = calculate_slope(values)

    return features


def create_features_for_window(
    window_row: pd.Series,
    operational_df: pd.DataFrame,
    numeric_sensor_columns: list[str],
) -> dict:
    """단일 윈도우에 대한 metadata와 센서 feature를 생성합니다."""
    window_values = select_window_rows(operational_df, window_row)
    metadata = {
        column: window_row.get(column, pd.NA)
        for column in WINDOW_METADATA_COLUMNS
        if column in window_row.index
    }
    metadata["feature_row_count"] = int(len(window_values))
    metadata["feature_sensor_count"] = int(len(numeric_sensor_columns))
    return {
        **metadata,
        **calculate_sensor_features(window_values, numeric_sensor_columns),
    }


def create_feature_dataset(
    window_df: pd.DataFrame,
    operational_df: pd.DataFrame,
    min_numeric_ratio: float = 0.8,
) -> tuple[pd.DataFrame, list[str]]:
    """윈도우 데이터셋과 운영 데이터를 이용해 feature dataset을 생성합니다."""
    numeric_sensor_columns = infer_numeric_sensor_columns(
        operational_df,
        min_numeric_ratio=min_numeric_ratio,
    )
    numeric_operational_df = prepare_numeric_operational_data(
        operational_df,
        numeric_sensor_columns,
    )

    rows = []
    operational_groups = {
        key: group.sort_values("timestamp")
        for key, group in numeric_operational_df.groupby(["manufacturer", "substation_id"], dropna=False)
    }

    for _, window_row in window_df.iterrows():
        key = (window_row["manufacturer"], window_row["substation_id"])
        group = operational_groups.get(key, numeric_operational_df.iloc[0:0])
        rows.append(create_features_for_window(window_row, group, numeric_sensor_columns))

    return pd.DataFrame(rows), numeric_sensor_columns


def summarize_feature_dataset(
    feature_df: pd.DataFrame,
    numeric_sensor_columns: list[str],
) -> dict:
    """feature dataset의 핵심 요약 정보를 반환합니다."""
    feature_columns = [
        column for column in feature_df.columns if "__" in column
    ]
    missing_rates = (
        feature_df[feature_columns].isna().mean().sort_values(ascending=False)
        if feature_columns
        else pd.Series(dtype=float)
    )

    return {
        "window_count": int(len(feature_df)),
        "sensor_column_count": int(len(numeric_sensor_columns)),
        "feature_column_count": int(len(feature_columns)),
        "label_counts": feature_df.groupby("window_label").size().reset_index(name="count"),
        "manufacturer_counts": feature_df.groupby(["manufacturer", "window_label"]).size().reset_index(name="count"),
        "top_missing_features": missing_rates.head(20).reset_index().rename(columns={"index": "feature", 0: "missing_rate"}),
        "overall_feature_missing_rate": float(feature_df[feature_columns].isna().mean().mean()) if feature_columns else 0.0,
    }


def save_feature_dataset(
    feature_df: pd.DataFrame,
    file_name: str = "feature_dataset_sample.csv",
    output_root: Path = PROCESSED_ROOT,
) -> Path:
    """feature dataset을 data/processed에 CSV로 저장합니다."""
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / file_name
    feature_df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
