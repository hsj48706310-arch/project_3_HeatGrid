"""운영 데이터 전처리 유틸리티."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from src.config import INTERIM_ROOT, PREDIST_RAW_ROOT


TIME_COLUMN_KEYWORDS = ("timestamp", "time", "date", "datetime")
METADATA_COLUMNS = ("manufacturer", "substation_id", "source_file")


@dataclass(frozen=True)
class OperationalFileInfo:
    """운영 데이터 파일에서 추출한 metadata."""

    path: Path
    manufacturer: str
    substation_id: int


def list_operational_files(raw_root: Path = PREDIST_RAW_ROOT) -> list[Path]:
    """PreDist 원본 디렉터리에서 운영 데이터 CSV 파일 목록을 반환합니다."""
    return sorted(raw_root.rglob("operational_data/*.csv"))


def extract_manufacturer(file_path: Path) -> str:
    """파일 경로에서 제조사 이름을 추출합니다."""
    for part in file_path.parts:
        if part.lower().startswith("manufacturer"):
            return part
    raise ValueError(f"제조사 정보를 파일 경로에서 찾을 수 없습니다: {file_path}")


def extract_substation_id(file_path: Path) -> int:
    """`substation_XX.csv` 파일명에서 설비 ID를 추출합니다."""
    match = re.search(r"substation_(\d+)\.csv$", file_path.name, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"설비 ID를 파일명에서 추출할 수 없습니다: {file_path.name}")
    return int(match.group(1))


def get_operational_file_info(file_path: Path) -> OperationalFileInfo:
    """운영 데이터 파일 경로에서 제조사와 설비 ID metadata를 추출합니다."""
    return OperationalFileInfo(
        path=file_path,
        manufacturer=extract_manufacturer(file_path),
        substation_id=extract_substation_id(file_path),
    )


def read_operational_sample(
    file_path: Path,
    nrows: int | None = 10_000,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """운영 데이터 CSV를 메모리 안전 기본값으로 읽습니다."""
    return pd.read_csv(
        file_path,
        sep=";",
        nrows=nrows,
        usecols=usecols,
        dtype="string",
        low_memory=False,
        encoding="utf-8",
    )


def detect_datetime_columns(columns: list[str]) -> list[str]:
    """컬럼명 기준으로 datetime 후보 컬럼을 탐지합니다."""
    candidates = []
    for column in columns:
        normalized = column.strip().lower()
        if any(keyword in normalized for keyword in TIME_COLUMN_KEYWORDS):
            candidates.append(column)
    return candidates


def choose_timestamp_column(columns: list[str]) -> str:
    """운영 데이터의 대표 timestamp 컬럼을 선택합니다."""
    if "timestamp" in columns:
        return "timestamp"
    candidates = detect_datetime_columns(columns)
    if not candidates:
        raise ValueError("timestamp 또는 datetime 후보 컬럼을 찾을 수 없습니다.")
    return candidates[0]


def add_operational_metadata(
    df: pd.DataFrame,
    file_info: OperationalFileInfo,
) -> pd.DataFrame:
    """운영 데이터에 제조사, 설비 ID, 원천 파일 metadata를 추가합니다."""
    result = df.copy()
    result.insert(0, "source_file", file_info.path.name)
    result.insert(0, "substation_id", file_info.substation_id)
    result.insert(0, "manufacturer", file_info.manufacturer)
    return result


def standardize_timestamp(
    df: pd.DataFrame,
    timestamp_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """timestamp 컬럼을 datetime으로 변환하고 표준 컬럼명을 유지합니다."""
    result = df.copy()
    selected_col = timestamp_col or choose_timestamp_column(list(result.columns))
    parsed = pd.to_datetime(result[selected_col], errors="coerce")
    result[selected_col] = parsed

    summary = {
        "timestamp_column": selected_col,
        "invalid_timestamp_count": int(parsed.isna().sum()),
        "valid_timestamp_count": int(parsed.notna().sum()),
        "min_timestamp": parsed.min(),
        "max_timestamp": parsed.max(),
    }
    return result, summary


def infer_sensor_columns(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
) -> list[str]:
    """metadata와 timestamp를 제외한 센서 후보 컬럼을 반환합니다."""
    excluded = set(METADATA_COLUMNS) | {timestamp_col}
    return [column for column in df.columns if column not in excluded]


def convert_numeric_sensor_columns(
    df: pd.DataFrame,
    sensor_columns: list[str],
    min_numeric_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """수치형으로 볼 수 있는 센서 컬럼을 numeric dtype으로 변환합니다."""
    result = df.copy()
    rows = []

    for column in sensor_columns:
        converted = pd.to_numeric(result[column], errors="coerce")
        non_missing_before = int(result[column].notna().sum())
        numeric_count = int(converted.notna().sum())
        numeric_ratio = numeric_count / non_missing_before if non_missing_before else 0.0
        converted_to_numeric = numeric_ratio >= min_numeric_ratio

        if converted_to_numeric:
            result[column] = converted

        rows.append(
            {
                "column": column,
                "non_missing_before": non_missing_before,
                "numeric_count": numeric_count,
                "numeric_ratio": numeric_ratio,
                "converted_to_numeric": converted_to_numeric,
            }
        )

    return result, pd.DataFrame(rows)


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼별 결측치 수와 결측률을 요약합니다."""
    missing_count = df.isna().sum()
    return (
        pd.DataFrame(
            {
                "column": missing_count.index,
                "missing_count": missing_count.values,
                "missing_rate": missing_count.values / len(df) if len(df) else 0.0,
            }
        )
        .sort_values(["missing_rate", "missing_count"], ascending=[False, False])
        .reset_index(drop=True)
    )


def validate_timestamp_quality(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    id_col: str = "substation_id",
) -> dict:
    """timestamp 정렬, 중복, 결측 상태를 확인합니다."""
    timestamps = pd.to_datetime(df[timestamp_col], errors="coerce")
    duplicate_subset = [id_col, timestamp_col] if id_col in df.columns else [timestamp_col]
    duplicate_count = int(df.duplicated(subset=duplicate_subset).sum())

    return {
        "timestamp_column": timestamp_col,
        "row_count": int(len(df)),
        "invalid_timestamp_count": int(timestamps.isna().sum()),
        "is_monotonic_increasing": bool(timestamps.is_monotonic_increasing),
        "duplicate_timestamp_count": duplicate_count,
        "duplicate_timestamp_ratio": duplicate_count / len(df) if len(df) else 0.0,
    }


def sort_by_timestamp(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """timestamp 기준으로 데이터를 정렬합니다."""
    sort_columns = ["manufacturer", "substation_id", timestamp_col]
    existing_sort_columns = [column for column in sort_columns if column in df.columns]
    return df.sort_values(existing_sort_columns).reset_index(drop=True)


def preprocess_operational_file(
    file_path: Path,
    nrows: int | None = 10_000,
    min_numeric_ratio: float = 0.8,
) -> tuple[pd.DataFrame, dict]:
    """운영 데이터 파일 하나를 샘플 또는 전체 기준으로 전처리합니다."""
    file_info = get_operational_file_info(file_path)
    raw_df = read_operational_sample(file_path, nrows=nrows)
    with_metadata = add_operational_metadata(raw_df, file_info)
    timestamp_col = choose_timestamp_column(list(with_metadata.columns))
    with_timestamp, timestamp_summary = standardize_timestamp(with_metadata, timestamp_col)
    sensor_columns = infer_sensor_columns(with_timestamp, timestamp_col=timestamp_col)
    converted_df, conversion_summary = convert_numeric_sensor_columns(
        with_timestamp,
        sensor_columns,
        min_numeric_ratio=min_numeric_ratio,
    )
    sorted_df = sort_by_timestamp(converted_df, timestamp_col=timestamp_col)
    missing_summary = summarize_missing_values(sorted_df)
    timestamp_quality = validate_timestamp_quality(sorted_df, timestamp_col=timestamp_col)

    summary = {
        "file_path": str(file_path),
        "manufacturer": file_info.manufacturer,
        "substation_id": file_info.substation_id,
        "source_rows": int(len(raw_df)),
        "output_rows": int(len(sorted_df)),
        "column_count": int(len(sorted_df.columns)),
        "timestamp_summary": timestamp_summary,
        "timestamp_quality": timestamp_quality,
        "conversion_summary": conversion_summary,
        "missing_summary": missing_summary,
    }
    return sorted_df, summary


def preprocess_operational_samples(
    file_paths: list[Path],
    nrows_per_file: int = 5_000,
    min_numeric_ratio: float = 0.8,
) -> tuple[pd.DataFrame, list[dict]]:
    """여러 운영 데이터 파일을 sample 기준으로 전처리하고 결합합니다."""
    frames = []
    summaries = []

    for file_path in file_paths:
        frame, summary = preprocess_operational_file(
            file_path,
            nrows=nrows_per_file,
            min_numeric_ratio=min_numeric_ratio,
        )
        frames.append(frame)
        summaries.append(summary)

    combined = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if not combined.empty and "timestamp" in combined.columns:
        combined = sort_by_timestamp(combined, timestamp_col="timestamp")
    return combined, summaries


def save_interim_csv(
    df: pd.DataFrame,
    file_name: str,
    interim_root: Path = INTERIM_ROOT,
) -> Path:
    """전처리 결과를 data/interim에 CSV로 저장합니다."""
    interim_root.mkdir(parents=True, exist_ok=True)
    output_path = interim_root / file_name
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
