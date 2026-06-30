"""PreDist 데이터 구조 탐색 유틸리티."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Iterable

import pandas as pd

from src.config import PROFILE_CHUNKSIZE, PROFILE_SAMPLE_ROWS

TIME_KEYWORDS = ("timestamp", "time", "date", "datetime")
ID_KEYWORDS = (
    "substation id",
    "substation_id",
    "station_id",
    "asset_id",
    "equipment_id",
    "id",
)
LABEL_METADATA_COLUMNS = {
    "event id",
    "substation id",
    "report date",
    "problem en",
    "event description en",
    "possible anomaly start",
    "possible anomaly end",
    "training start",
    "training end",
    "efd_possible",
    "fault label",
    "monitoring potential",
    "event start",
    "event end",
    "type",
}


def normalize_name(name: str) -> str:
    """규칙 기반 컬럼 탐색을 위해 컬럼명을 정규화합니다."""
    return re.sub(r"\s+", " ", str(name).strip().lower())


def looks_like_time_column(column_name: str) -> bool:
    """컬럼명이 datetime 또는 date 컬럼처럼 보이면 True를 반환합니다."""
    normalized = normalize_name(column_name)
    return any(keyword in normalized for keyword in TIME_KEYWORDS)


def looks_like_id_column(column_name: str) -> bool:
    """컬럼명이 설비 또는 substation ID처럼 보이면 True를 반환합니다."""
    normalized = normalize_name(column_name)
    if normalized == "id":
        return True
    return any(keyword in normalized for keyword in ID_KEYWORDS)


def detect_manufacturer(file_path: Path) -> str:
    """PreDist 파일 경로에서 제조사 디렉터리명을 추론합니다."""
    for part in file_path.parts:
        if part.lower().startswith("manufacturer"):
            return part
    return "unknown"


def detect_file_group(file_path: Path) -> str:
    """파일을 운영 데이터 또는 metadata/label CSV 그룹으로 분류합니다."""
    if "operational_data" in file_path.parts:
        return "operational_data"
    return file_path.name


def read_sample_csv(
    file_path: Path,
    nrows: int = PROFILE_SAMPLE_ROWS,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """메모리 사용을 고려한 기본 설정으로 CSV sample을 읽습니다."""
    return pd.read_csv(
        file_path,
        sep=";",
        nrows=nrows,
        usecols=usecols,
        dtype="string",
        low_memory=False,
        encoding="utf-8",
    )


def count_data_rows(file_path: Path) -> int:
    """CSV 전체를 메모리에 올리지 않고 데이터 행 수를 계산합니다."""
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def sensor_columns_from(columns: Iterable[str]) -> list[str]:
    """시간, ID, label metadata를 제외한 센서 후보 컬럼을 반환합니다."""
    sensors = []
    for column in columns:
        normalized = normalize_name(column)
        if looks_like_time_column(column) or looks_like_id_column(column):
            continue
        if normalized in LABEL_METADATA_COLUMNS:
            continue
        sensors.append(column)
    return sensors


def profile_csv(
    file_path: Path,
    sample_rows: int = PROFILE_SAMPLE_ROWS,
    chunk_size: int = PROFILE_CHUNKSIZE,
) -> dict:
    """CSV의 행 수, 스키마, 주요 컬럼 후보, 결측률을 프로파일링합니다."""
    sample = read_sample_csv(file_path, nrows=sample_rows)
    columns = list(sample.columns)
    missing_counts = pd.Series(0, index=columns, dtype="int64")
    total_rows = 0

    for chunk in pd.read_csv(
        file_path,
        sep=";",
        dtype="string",
        chunksize=chunk_size,
        low_memory=False,
        encoding="utf-8",
    ):
        total_rows += len(chunk)
        missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0)

    missing_ratio = (
        (missing_counts / total_rows).sort_values(ascending=False)
        if total_rows
        else missing_counts
    )
    time_candidates = [column for column in columns if looks_like_time_column(column)]
    id_candidates = [column for column in columns if looks_like_id_column(column)]
    sensor_columns = sensor_columns_from(columns)

    return {
        "file_path": str(file_path),
        "manufacturer": detect_manufacturer(file_path),
        "group": detect_file_group(file_path),
        "rows": int(total_rows),
        "cols": int(len(columns)),
        "columns": columns,
        "time_candidates": time_candidates,
        "id_candidates": id_candidates,
        "sensor_columns": sensor_columns,
        "sample_dtypes": sample.dtypes.astype(str).to_dict(),
        "missing_ratio": missing_ratio.to_dict(),
        "top_missing_columns": missing_ratio.head(10).round(4).to_dict(),
    }


def summarize_column_sets(file_paths: list[Path]) -> dict:
    """파일 그룹의 공통 컬럼, 전체 컬럼, 파일별 컬럼 수 분포를 요약합니다."""
    column_sets = []
    for file_path in file_paths:
        columns = list(read_sample_csv(file_path, nrows=5).columns)
        column_sets.append(set(columns))

    if not column_sets:
        return {
            "common_columns": [],
            "union_columns": [],
            "column_count_distribution": {},
        }

    common_columns = sorted(set.intersection(*column_sets))
    union_columns = sorted(set.union(*column_sets))
    column_count_distribution = dict(sorted(Counter(len(cols) for cols in column_sets).items()))
    return {
        "common_columns": common_columns,
        "union_columns": union_columns,
        "column_count_distribution": column_count_distribution,
    }
