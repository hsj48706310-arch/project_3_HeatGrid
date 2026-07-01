"""학습 가능한 feature dataset 구축 유틸리티."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from src.config import (
    DEFAULT_CHUNKSIZE,
    DEFAULT_WINDOW_SIZE_MINUTES,
    DEFAULT_WINDOW_STRIDE_MINUTES,
    PREDIST_RAW_ROOT,
    PROCESSED_ROOT,
)
from src.features import create_feature_dataset
from src.preprocessing import (
    add_operational_metadata,
    convert_numeric_sensor_columns,
    get_operational_file_info,
    infer_sensor_columns,
    sort_by_timestamp,
    standardize_timestamp,
)
from src.windowing import create_window_dataset


TRAINING_INTERVAL_TYPES = [
    "fault",
    "pre_fault",
    "uncertain",
    "disturbance_marker",
    "normal_candidate",
]


@dataclass(frozen=True)
class OperationalRange:
    """운영 데이터 파일의 시간 범위 metadata."""

    manufacturer: str
    substation_id: int
    path: Path
    data_start: pd.Timestamp
    data_end: pd.Timestamp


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


def get_first_last_timestamp(file_path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    """정렬된 운영 CSV에서 첫 timestamp와 마지막 timestamp를 빠르게 읽습니다."""
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        handle.readline()
        first_line = handle.readline()
        last_line = first_line
        for line in handle:
            if line.strip():
                last_line = line

    first_timestamp = pd.to_datetime(first_line.split(";")[0], errors="coerce")
    last_timestamp = pd.to_datetime(last_line.split(";")[0], errors="coerce")
    return first_timestamp, last_timestamp


def build_operational_file_index(raw_root: Path = PREDIST_RAW_ROOT) -> pd.DataFrame:
    """운영 데이터 파일별 제조사, 설비 ID, 시간 범위 index를 생성합니다."""
    rows = []
    for file_path in sorted(raw_root.rglob("operational_data/*.csv")):
        data_start, data_end = get_first_last_timestamp(file_path)
        rows.append(
            {
                "manufacturer": extract_manufacturer(file_path),
                "substation_id": extract_substation_id(file_path),
                "path": file_path,
                "data_start": data_start,
                "data_end": data_end,
            }
        )
    return pd.DataFrame(rows)


def load_label_intervals(file_path: Path) -> pd.DataFrame:
    """label_intervals.csv를 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["interval_start", "interval_end", "report_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def find_overlapping_label_intervals(
    label_intervals: pd.DataFrame,
    operational_index: pd.DataFrame,
) -> pd.DataFrame:
    """label_interval과 실제 운영 데이터 시간 범위가 겹치는 구간을 찾습니다."""
    merged = label_intervals.merge(
        operational_index,
        on=["manufacturer", "substation_id"],
        how="inner",
    )
    overlap_mask = (
        (merged["interval_start"] <= merged["data_end"])
        & (merged["interval_end"] >= merged["data_start"])
    )
    return merged.loc[overlap_mask].reset_index(drop=True)


def select_training_intervals(
    overlapping_intervals: pd.DataFrame,
    max_intervals_per_type: int = 3,
    interval_types: list[str] | None = None,
) -> pd.DataFrame:
    """라벨 타입별로 학습 데이터 구축에 사용할 대표 구간을 선택합니다."""
    selected_types = interval_types or TRAINING_INTERVAL_TYPES
    frames = []
    fault_intervals = overlapping_intervals[
        overlapping_intervals["interval_type"] == "fault"
    ].copy()

    for interval_type in selected_types:
        candidates = overlapping_intervals[
            overlapping_intervals["interval_type"] == interval_type
        ].sort_values(["manufacturer", "substation_id", "interval_start"])

        if interval_type in {"pre_fault", "uncertain"} and not candidates.empty:
            non_overlapping_rows = []
            for _, row in candidates.iterrows():
                overlapping_faults = fault_intervals[
                    (fault_intervals["manufacturer"] == row["manufacturer"])
                    & (fault_intervals["substation_id"] == row["substation_id"])
                    & (fault_intervals["interval_start"] < row["interval_end"])
                    & (fault_intervals["interval_end"] > row["interval_start"])
                ]
                if overlapping_faults.empty:
                    non_overlapping_rows.append(row)

            if non_overlapping_rows:
                candidates = pd.DataFrame(non_overlapping_rows).sort_values(
                    ["manufacturer", "substation_id", "interval_start"]
                )

        frames.append(candidates.head(max_intervals_per_type))

    selected = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    return selected.sort_values(["manufacturer", "substation_id", "interval_start"]).reset_index(drop=True)


def select_all_overlapping_intervals(
    overlapping_intervals: pd.DataFrame,
    interval_types: list[str] | None = None,
) -> pd.DataFrame:
    """학습 데이터 구축에 사용할 전체 겹침 라벨 구간을 선택합니다."""
    selected_types = interval_types or TRAINING_INTERVAL_TYPES
    selected = overlapping_intervals[
        overlapping_intervals["interval_type"].isin(selected_types)
    ].copy()
    return selected.sort_values(
        ["manufacturer", "substation_id", "interval_start", "interval_type"]
    ).reset_index(drop=True)


def create_read_ranges(
    selected_intervals: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    max_interval_hours: int | None = 24,
) -> pd.DataFrame:
    """선택된 라벨 구간을 기준으로 raw 운영 데이터를 읽을 시간 범위를 생성합니다."""
    rows = []
    window_delta = pd.Timedelta(minutes=window_size_minutes)
    max_interval_delta = (
        pd.Timedelta(hours=max_interval_hours)
        if max_interval_hours is not None
        else None
    )

    for _, row in selected_intervals.iterrows():
        interval_start = row["interval_start"]
        interval_end = row["interval_end"]
        if pd.isna(interval_start) or pd.isna(interval_end):
            continue

        if interval_end <= interval_start:
            read_start = interval_start - window_delta
            read_end = interval_start + window_delta
        else:
            capped_end = (
                min(interval_end, interval_start + max_interval_delta)
                if max_interval_delta is not None
                else interval_end
            )
            read_start = interval_start - window_delta
            read_end = capped_end + window_delta

        read_start = max(read_start, row["data_start"])
        read_end = min(read_end, row["data_end"])
        if read_end <= read_start:
            continue

        rows.append(
            {
                "manufacturer": row["manufacturer"],
                "substation_id": int(row["substation_id"]),
                "path": row["path"],
                "read_start": read_start,
                "read_end": read_end,
                "source_interval_type": row["interval_type"],
            }
        )

    return pd.DataFrame(rows)


def merge_read_ranges(read_ranges: pd.DataFrame) -> pd.DataFrame:
    """같은 파일의 겹치거나 인접한 읽기 범위를 병합합니다."""
    if read_ranges.empty:
        return read_ranges

    merged_rows = []
    sort_columns = ["manufacturer", "substation_id", "path", "read_start", "read_end"]
    for key, group in read_ranges.sort_values(sort_columns).groupby(
        ["manufacturer", "substation_id", "path"],
        sort=False,
    ):
        current_start = None
        current_end = None
        source_types = set()

        for _, row in group.iterrows():
            if current_start is None:
                current_start = row["read_start"]
                current_end = row["read_end"]
                source_types = {row["source_interval_type"]}
                continue

            if row["read_start"] <= current_end:
                current_end = max(current_end, row["read_end"])
                source_types.add(row["source_interval_type"])
            else:
                merged_rows.append(
                    {
                        "manufacturer": key[0],
                        "substation_id": key[1],
                        "path": key[2],
                        "read_start": current_start,
                        "read_end": current_end,
                        "source_interval_types": ",".join(sorted(source_types)),
                    }
                )
                current_start = row["read_start"]
                current_end = row["read_end"]
                source_types = {row["source_interval_type"]}

        merged_rows.append(
            {
                "manufacturer": key[0],
                "substation_id": key[1],
                "path": key[2],
                "read_start": current_start,
                "read_end": current_end,
                "source_interval_types": ",".join(sorted(source_types)),
            }
        )

    return pd.DataFrame(merged_rows)


def read_operational_range(
    file_path: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> pd.DataFrame:
    """운영 CSV에서 지정 시간 범위에 해당하는 행만 chunk 단위로 읽습니다."""
    frames = []
    for chunk in pd.read_csv(
        file_path,
        sep=";",
        dtype="string",
        chunksize=chunksize,
        low_memory=False,
        encoding="utf-8",
    ):
        timestamps = pd.to_datetime(chunk["timestamp"], errors="coerce")
        mask = (timestamps >= start) & (timestamps <= end)
        if mask.any():
            filtered = chunk.loc[mask].copy()
            frames.append(filtered)

    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def preprocess_operational_ranges(read_ranges: pd.DataFrame) -> pd.DataFrame:
    """선택된 raw 시간 범위를 읽고 02번 전처리 규칙을 재사용해 정리합니다."""
    frames = []
    for _, range_row in read_ranges.iterrows():
        raw_df = read_operational_range(
            range_row["path"],
            range_row["read_start"],
            range_row["read_end"],
        )
        if raw_df.empty:
            continue

        file_info = get_operational_file_info(range_row["path"])
        with_metadata = add_operational_metadata(raw_df, file_info)
        with_timestamp, _ = standardize_timestamp(with_metadata, "timestamp")
        sensor_columns = infer_sensor_columns(with_timestamp, timestamp_col="timestamp")
        converted_df, _ = convert_numeric_sensor_columns(with_timestamp, sensor_columns)
        frames.append(converted_df)

    combined = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if combined.empty:
        return combined

    combined = combined.drop_duplicates(
        subset=["manufacturer", "substation_id", "timestamp"],
        keep="last",
    )
    return sort_by_timestamp(combined, timestamp_col="timestamp")


def build_training_feature_dataset(
    operational_df: pd.DataFrame,
    label_intervals: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    stride_minutes: int = DEFAULT_WINDOW_STRIDE_MINUTES,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """운영 데이터에서 윈도우를 만들고 feature dataset을 생성합니다."""
    window_dataset = create_window_dataset(
        operational_df,
        label_intervals,
        window_size_minutes=window_size_minutes,
        stride_minutes=stride_minutes,
    )
    feature_dataset, numeric_sensor_columns = create_feature_dataset(
        window_dataset,
        operational_df,
    )
    return feature_dataset, window_dataset, numeric_sensor_columns


def save_training_dataset(
    feature_dataset: pd.DataFrame,
    file_name: str = "training_dataset.csv",
    output_root: Path = PROCESSED_ROOT,
) -> Path:
    """학습 가능한 feature dataset을 data/processed에 저장합니다."""
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / file_name
    feature_dataset.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def summarize_training_dataset(feature_dataset: pd.DataFrame) -> dict[str, pd.DataFrame | int]:
    """Training Dataset의 label 분포와 핵심 건수를 요약합니다."""
    uncertain_count = int((feature_dataset["window_label"] == "uncertain").sum())
    unlabeled_count = int((feature_dataset["window_label"] == "unlabeled").sum())
    event_summary = (
        feature_dataset.assign(
            source_label_id=feature_dataset["matched_event_id"].fillna("no_event")
        )
        .groupby(["manufacturer", "substation_id", "window_label", "source_label_id"], dropna=False)
        .size()
        .reset_index(name="window_count")
        .sort_values("window_count", ascending=False)
    )
    return {
        "row_count": int(len(feature_dataset)),
        "label_counts": feature_dataset.groupby("window_label").size().reset_index(name="count"),
        "manufacturer_label_counts": feature_dataset.groupby(
            ["manufacturer", "window_label"]
        ).size().reset_index(name="count"),
        "substation_label_counts": feature_dataset.groupby(
            ["manufacturer", "substation_id", "window_label"]
        ).size().reset_index(name="count"),
        "event_window_counts": event_summary,
        "uncertain_count": uncertain_count,
        "unlabeled_count": unlabeled_count,
    }
