"""윈도우 데이터셋 생성 유틸리티."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    DEFAULT_WINDOW_SIZE_MINUTES,
    DEFAULT_WINDOW_STRIDE_MINUTES,
    INTERIM_ROOT,
)


LABEL_PRIORITY = {
    "fault": 1,
    "uncertain": 2,
    "pre_fault": 3,
    "disturbance_marker": 4,
    "normal_candidate": 5,
    "unlabeled": 6,
}


def load_preprocessed_operational_data(file_path: Path) -> pd.DataFrame:
    """전처리된 운영 데이터 샘플을 로딩하고 timestamp를 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def load_label_intervals(file_path: Path) -> pd.DataFrame:
    """label_interval 테이블을 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    df["interval_start"] = pd.to_datetime(df["interval_start"], errors="coerce")
    df["interval_end"] = pd.to_datetime(df["interval_end"], errors="coerce")
    if "report_timestamp" in df.columns:
        df["report_timestamp"] = pd.to_datetime(df["report_timestamp"], errors="coerce")
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def sort_operational_data(df: pd.DataFrame) -> pd.DataFrame:
    """제조사, 설비 ID, timestamp 기준으로 운영 데이터를 정렬합니다."""
    return df.sort_values(["manufacturer", "substation_id", "timestamp"]).reset_index(drop=True)


def create_windows_for_group(
    group: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    stride_minutes: int = DEFAULT_WINDOW_STRIDE_MINUTES,
) -> pd.DataFrame:
    """단일 제조사-설비 그룹에 대해 timestamp rolling window metadata를 생성합니다."""
    if group.empty:
        return pd.DataFrame()

    sorted_group = group.sort_values("timestamp").reset_index(drop=True)
    sorted_group = sorted_group.dropna(subset=["timestamp"]).reset_index(drop=True)
    if sorted_group.empty:
        return pd.DataFrame()

    gap_threshold = pd.Timedelta(minutes=max(stride_minutes * 2, window_size_minutes))
    segment_ids = sorted_group["timestamp"].diff().gt(gap_threshold).cumsum()
    frames = []

    for _, segment in sorted_group.groupby(segment_ids, sort=False):
        frame = create_windows_for_contiguous_segment(
            segment,
            window_size_minutes=window_size_minutes,
            stride_minutes=stride_minutes,
        )
        if not frame.empty:
            frames.append(frame)

    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def create_windows_for_contiguous_segment(
    segment: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    stride_minutes: int = DEFAULT_WINDOW_STRIDE_MINUTES,
) -> pd.DataFrame:
    """공백이 큰 구간을 제외한 연속 timestamp segment에서 윈도우를 생성합니다."""
    timestamps = segment["timestamp"].dropna()
    if timestamps.empty:
        return pd.DataFrame()

    window_delta = pd.Timedelta(minutes=window_size_minutes)
    stride_delta = pd.Timedelta(minutes=stride_minutes)
    first_timestamp = timestamps.min()
    last_timestamp = timestamps.max()
    last_window_start = last_timestamp - window_delta

    if last_window_start < first_timestamp:
        return pd.DataFrame()

    rows = []
    current_start = first_timestamp
    manufacturer = segment["manufacturer"].iloc[0]
    substation_id = segment["substation_id"].iloc[0]
    source_files = ",".join(sorted(segment["source_file"].dropna().astype(str).unique()))

    while current_start <= last_window_start:
        current_end = current_start + window_delta
        mask = (segment["timestamp"] >= current_start) & (segment["timestamp"] < current_end)
        window_rows = segment.loc[mask]

        rows.append(
            {
                "manufacturer": manufacturer,
                "substation_id": substation_id,
                "source_files": source_files,
                "window_start": current_start,
                "window_end": current_end,
                "window_size_minutes": window_size_minutes,
                "stride_minutes": stride_minutes,
                "row_count": int(len(window_rows)),
                "first_timestamp": window_rows["timestamp"].min() if not window_rows.empty else pd.NaT,
                "last_timestamp": window_rows["timestamp"].max() if not window_rows.empty else pd.NaT,
            }
        )
        current_start += stride_delta

    return pd.DataFrame(rows)


def create_window_metadata(
    operational_df: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    stride_minutes: int = DEFAULT_WINDOW_STRIDE_MINUTES,
) -> pd.DataFrame:
    """운영 데이터 전체에 대해 윈도우 metadata 테이블을 생성합니다."""
    sorted_df = sort_operational_data(operational_df.dropna(subset=["timestamp"]))
    frames = []

    for _, group in sorted_df.groupby(["manufacturer", "substation_id"], dropna=False):
        frames.append(
            create_windows_for_group(
                group,
                window_size_minutes=window_size_minutes,
                stride_minutes=stride_minutes,
            )
        )

    windows = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if windows.empty:
        return windows

    windows = windows.sort_values(["manufacturer", "substation_id", "window_start"]).reset_index(drop=True)
    windows.insert(0, "window_id", [f"window_{index:08d}" for index in range(len(windows))])
    return windows


def intervals_overlap(
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    interval_start: pd.Timestamp,
    interval_end: pd.Timestamp,
) -> bool:
    """윈도우와 라벨 구간이 겹치는지 확인합니다."""
    if pd.isna(interval_start) or pd.isna(interval_end):
        return False
    if interval_start == interval_end:
        return window_start <= interval_start < window_end
    return interval_start < window_end and interval_end > window_start


def find_overlapping_intervals(
    window_row: pd.Series,
    label_intervals: pd.DataFrame,
) -> pd.DataFrame:
    """단일 윈도우와 겹치는 라벨 구간을 반환합니다."""
    candidate_intervals = label_intervals[
        (label_intervals["manufacturer"] == window_row["manufacturer"])
        & (label_intervals["substation_id"] == window_row["substation_id"])
    ].copy()

    if candidate_intervals.empty:
        return candidate_intervals

    overlap_mask = candidate_intervals.apply(
        lambda row: intervals_overlap(
            window_row["window_start"],
            window_row["window_end"],
            row["interval_start"],
            row["interval_end"],
        ),
        axis=1,
    )
    return candidate_intervals.loc[overlap_mask].copy()


def choose_window_label(overlaps: pd.DataFrame) -> dict:
    """라벨 우선순위에 따라 윈도우 최종 라벨을 선택합니다."""
    if overlaps.empty:
        return {
            "window_label": "unlabeled",
            "matched_interval_type": "unlabeled",
            "matched_event_id": pd.NA,
            "matched_fault_type": "",
            "overlap_count": 0,
            "recommended_for_training": False,
            "exclude_reason": "라벨 구간과 겹치지 않는 구간입니다. 정상으로 단정하지 않습니다.",
        }

    ranked = overlaps.copy()
    ranked["label_priority"] = ranked["interval_type"].map(LABEL_PRIORITY).fillna(999)
    ranked = ranked.sort_values(["label_priority", "interval_start"]).reset_index(drop=True)
    selected = ranked.iloc[0]
    selected_type = selected["interval_type"]
    recommended = bool(selected.get("recommended_for_training", False))

    return {
        "window_label": selected_type,
        "matched_interval_type": selected_type,
        "matched_event_id": selected.get("event_id", pd.NA),
        "matched_fault_type": selected.get("fault_type", ""),
        "overlap_count": int(len(overlaps)),
        "recommended_for_training": recommended and selected_type not in {"uncertain", "fault", "disturbance_marker"},
        "exclude_reason": selected.get("exclude_reason", ""),
    }


def assign_window_labels(
    windows: pd.DataFrame,
    label_intervals: pd.DataFrame,
) -> pd.DataFrame:
    """윈도우별 라벨 구간 겹침을 계산하고 우선순위 라벨을 부여합니다."""
    if windows.empty:
        return windows.copy()

    rows = []
    for _, window_row in windows.iterrows():
        overlaps = find_overlapping_intervals(window_row, label_intervals)
        label_info = choose_window_label(overlaps)
        rows.append({**window_row.to_dict(), **label_info})

    return pd.DataFrame(rows)


def create_window_dataset(
    operational_df: pd.DataFrame,
    label_intervals: pd.DataFrame,
    window_size_minutes: int = DEFAULT_WINDOW_SIZE_MINUTES,
    stride_minutes: int = DEFAULT_WINDOW_STRIDE_MINUTES,
) -> pd.DataFrame:
    """운영 데이터와 label_interval 테이블을 이용해 윈도우 라벨 데이터셋을 생성합니다."""
    windows = create_window_metadata(
        operational_df,
        window_size_minutes=window_size_minutes,
        stride_minutes=stride_minutes,
    )
    return assign_window_labels(windows, label_intervals)


def summarize_window_dataset(windows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """윈도우 데이터셋의 핵심 건수 요약을 반환합니다."""
    return {
        "label_counts": windows.groupby("window_label").size().reset_index(name="count"),
        "manufacturer_counts": windows.groupby(["manufacturer", "window_label"]).size().reset_index(name="count"),
        "training_flag_counts": windows.groupby(["window_label", "recommended_for_training"]).size().reset_index(name="count"),
    }


def save_window_dataset(
    windows: pd.DataFrame,
    file_name: str = "window_dataset_sample.csv",
    output_root: Path = INTERIM_ROOT,
) -> Path:
    """윈도우 라벨 데이터셋을 CSV로 저장합니다."""
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / file_name
    windows.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
