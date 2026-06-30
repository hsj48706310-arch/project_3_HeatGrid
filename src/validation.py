"""시계열 전처리에서 재사용할 validation helper."""

from __future__ import annotations

import pandas as pd


def check_duplicate_rows(df: pd.DataFrame) -> dict:
    """DataFrame의 중복 행 수와 비율을 반환합니다."""
    duplicate_count = int(df.duplicated().sum())
    return {
        "duplicate_rows": duplicate_count,
        "duplicate_row_ratio": duplicate_count / len(df) if len(df) else 0.0,
    }


def check_missing_rate(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼별 결측치 수와 결측률을 반환합니다."""
    missing_count = df.isna().sum()
    return (
        pd.DataFrame(
            {
                "column": missing_count.index,
                "missing_count": missing_count.values,
                "missing_rate": missing_count.values / len(df) if len(df) else 0.0,
            }
        )
        .sort_values("missing_rate", ascending=False)
        .reset_index(drop=True)
    )


def check_constant_columns(df: pd.DataFrame) -> list[str]:
    """non-null 고유값이 0개 또는 1개인 상수 컬럼을 반환합니다."""
    return [column for column in df.columns if df[column].nunique(dropna=True) <= 1]


def check_timestamp_order(df: pd.DataFrame, time_col: str) -> dict:
    """datetime 파싱 후 timestamp가 단조 증가하는지 확인합니다."""
    timestamps = pd.to_datetime(df[time_col], errors="coerce")
    return {
        "time_col": time_col,
        "invalid_timestamp_count": int(timestamps.isna().sum()),
        "is_monotonic_increasing": bool(timestamps.is_monotonic_increasing),
    }


def check_duplicate_timestamps(
    df: pd.DataFrame,
    time_col: str,
    id_col: str | None = None,
) -> dict:
    """전체 또는 설비 ID별 중복 timestamp 수를 계산합니다."""
    subset = [time_col] if id_col is None else [id_col, time_col]
    duplicate_count = int(df.duplicated(subset=subset).sum())
    return {
        "subset": subset,
        "duplicate_timestamp_count": duplicate_count,
        "duplicate_timestamp_ratio": duplicate_count / len(df) if len(df) else 0.0,
    }


def check_numeric_ranges(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """수치형 후보 컬럼의 최소값, 중앙값, 최대값을 요약합니다."""
    columns = numeric_cols or df.select_dtypes(include="number").columns.tolist()
    rows = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        rows.append(
            {
                "column": column,
                "valid_numeric_count": int(values.notna().sum()),
                "min": values.min(),
                "median": values.median(),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)
