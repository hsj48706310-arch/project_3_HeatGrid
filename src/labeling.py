"""PreDist 라벨 정렬 유틸리티."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

from src.config import INTERIM_ROOT, PREDIST_RAW_ROOT


LABEL_FILE_NAMES = ("faults.csv", "normal_events.csv", "disturbances.csv")


def extract_manufacturer(file_path: Path) -> str:
    """라벨 파일 경로에서 제조사 이름을 추출합니다."""
    for part in file_path.parts:
        if part.lower().startswith("manufacturer"):
            return part
    raise ValueError(f"제조사 정보를 파일 경로에서 찾을 수 없습니다: {file_path}")


def normalize_column_name(column: str) -> str:
    """컬럼명을 내부 처리용 snake_case로 변환합니다."""
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", column.strip().lower())
    return normalized.strip("_")


def list_label_files(raw_root: Path = PREDIST_RAW_ROOT) -> list[Path]:
    """PreDist 원본 디렉터리에서 라벨 CSV 파일 목록을 반환합니다."""
    files = []
    for file_name in LABEL_FILE_NAMES:
        files.extend(sorted(raw_root.rglob(file_name)))
    return sorted(files)


def read_label_csv(file_path: Path) -> pd.DataFrame:
    """라벨 CSV를 문자열 dtype으로 읽고 제조사/source metadata를 추가합니다."""
    df = pd.read_csv(
        file_path,
        sep=";",
        dtype="string",
        low_memory=False,
        encoding="utf-8",
    )
    df.columns = [normalize_column_name(column) for column in df.columns]
    df.insert(0, "source_file", file_path.name)
    df.insert(0, "manufacturer", extract_manufacturer(file_path))
    return df


def load_label_data(raw_root: Path = PREDIST_RAW_ROOT) -> dict[str, pd.DataFrame]:
    """faults, normal_events, disturbances 라벨 파일을 제조사 통합 형태로 로딩합니다."""
    result = {}
    for file_name in LABEL_FILE_NAMES:
        frames = [read_label_csv(path) for path in sorted(raw_root.rglob(file_name))]
        key = file_name.replace(".csv", "")
        result[key] = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    return result


def parse_datetime_column(df: pd.DataFrame, column: str) -> pd.Series:
    """라벨 datetime 컬럼을 오류 허용 방식으로 파싱합니다."""
    if column not in df.columns:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    return pd.to_datetime(df[column], errors="coerce")


def parse_bool_column(df: pd.DataFrame, column: str) -> pd.Series:
    """문자열 boolean 컬럼을 nullable boolean으로 변환합니다."""
    if column not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="boolean")
    normalized = df[column].astype("string").str.strip().str.lower()
    return normalized.map({"true": True, "false": False}).astype("boolean")


def clean_fault_type(value: object) -> str:
    """고장 유형 문자열을 비어 있지 않은 표준 문자열로 정리합니다."""
    if pd.isna(value):
        return "unknown_fault"
    cleaned = str(value).strip()
    return cleaned if cleaned else "unknown_fault"


def standardize_faults(faults: pd.DataFrame) -> pd.DataFrame:
    """faults.csv를 라벨 구간 생성에 필요한 표준 컬럼 형태로 정리합니다."""
    df = faults.copy()
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    df["event_id"] = pd.to_numeric(df.get("event_id"), errors="coerce").astype("Int64")
    df["report_timestamp"] = parse_datetime_column(df, "report_date")
    df["possible_anomaly_start_ts"] = parse_datetime_column(df, "possible_anomaly_start")
    df["possible_anomaly_end_ts"] = parse_datetime_column(df, "possible_anomaly_end")
    df["training_start_ts"] = parse_datetime_column(df, "training_start")
    df["training_end_ts"] = parse_datetime_column(df, "training_end")
    df["efd_possible_bool"] = parse_bool_column(df, "efd_possible")
    df["fault_type"] = df.get("fault_label", pd.Series(index=df.index, dtype="string")).map(clean_fault_type)
    df["problem_type"] = df.get("problem_en", pd.Series(index=df.index, dtype="string")).fillna("unknown_problem")
    return df


def standardize_normal_events(normal_events: pd.DataFrame) -> pd.DataFrame:
    """normal_events.csv를 라벨 구간 생성에 필요한 표준 컬럼 형태로 정리합니다."""
    df = normal_events.copy()
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    df["event_id"] = pd.to_numeric(df.get("event_id"), errors="coerce").astype("Int64")
    df["event_start_ts"] = parse_datetime_column(df, "event_start")
    df["event_end_ts"] = parse_datetime_column(df, "event_end")
    df["training_start_ts"] = parse_datetime_column(df, "training_start")
    df["training_end_ts"] = parse_datetime_column(df, "training_end")
    return df


def standardize_disturbances(disturbances: pd.DataFrame) -> pd.DataFrame:
    """disturbances.csv를 참고 이벤트 marker 생성에 필요한 표준 컬럼 형태로 정리합니다."""
    df = disturbances.copy()
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    df["event_start_ts"] = parse_datetime_column(df, "event_start")
    df["disturbance_type"] = df.get("type", pd.Series(index=df.index, dtype="string")).fillna("unknown")
    return df


def _base_interval_row(row: pd.Series) -> dict:
    """라벨 구간 행에 공통으로 들어가는 metadata를 생성합니다."""
    return {
        "manufacturer": row.get("manufacturer"),
        "substation_id": row.get("substation_id"),
        "event_id": row.get("event_id", pd.NA),
        "source_file": row.get("source_file"),
    }


def create_fault_intervals(
    faults: pd.DataFrame,
    pre_fault_hours: int = 24,
    uncertain_hours: int = 1,
) -> pd.DataFrame:
    """고장 신고 시점 기준 pre_fault, uncertain, fault 구간을 생성합니다."""
    standardized = standardize_faults(faults)
    rows = []
    pre_fault_delta = pd.Timedelta(hours=pre_fault_hours)
    uncertain_delta = pd.Timedelta(hours=uncertain_hours)

    for _, row in standardized.iterrows():
        report_ts = row["report_timestamp"]
        if pd.isna(report_ts) or pd.isna(row["substation_id"]):
            continue

        common = {
            **_base_interval_row(row),
            "report_timestamp": report_ts,
            "fault_type": row.get("fault_type", "unknown_fault"),
            "problem_type": row.get("problem_type", "unknown_problem"),
            "efd_possible": row.get("efd_possible_bool", pd.NA),
            "monitoring_potential": row.get("monitoring_potential", pd.NA),
        }

        rows.append(
            {
                **common,
                "interval_type": "pre_fault",
                "label": "pre_fault",
                "interval_start": report_ts - pre_fault_delta,
                "interval_end": report_ts - uncertain_delta,
                "recommended_for_training": True,
                "exclude_reason": "",
            }
        )
        rows.append(
            {
                **common,
                "interval_type": "uncertain",
                "label": "uncertain",
                "interval_start": report_ts - uncertain_delta,
                "interval_end": report_ts,
                "recommended_for_training": False,
                "exclude_reason": "고장 신고 직전 1시간은 라벨 불확실 구간입니다.",
            }
        )

        fault_start = row["possible_anomaly_start_ts"]
        fault_end = row["possible_anomaly_end_ts"]
        if pd.isna(fault_start):
            fault_start = report_ts
        if pd.isna(fault_end):
            fault_end = report_ts
        if fault_end < fault_start:
            fault_end = fault_start

        rows.append(
            {
                **common,
                "interval_type": "fault",
                "label": "fault",
                "interval_start": fault_start,
                "interval_end": fault_end,
                "recommended_for_training": False,
                "exclude_reason": "고장 발생 또는 신고 이후 구간입니다. pre-fault 학습에서는 별도 정책이 필요합니다.",
            }
        )

    return pd.DataFrame(rows)


def create_normal_candidate_intervals(normal_events: pd.DataFrame) -> pd.DataFrame:
    """normal_events.csv에서 normal_candidate 구간을 생성합니다."""
    standardized = standardize_normal_events(normal_events)
    rows = []

    for _, row in standardized.iterrows():
        start_ts = row["event_start_ts"]
        end_ts = row["event_end_ts"]
        if pd.isna(start_ts) or pd.isna(end_ts) or pd.isna(row["substation_id"]):
            continue
        if end_ts < start_ts:
            end_ts = start_ts

        rows.append(
            {
                **_base_interval_row(row),
                "report_timestamp": pd.NaT,
                "fault_type": "",
                "problem_type": "",
                "efd_possible": pd.NA,
                "monitoring_potential": pd.NA,
                "interval_type": "normal_candidate",
                "label": "normal_candidate",
                "interval_start": start_ts,
                "interval_end": end_ts,
                "recommended_for_training": True,
                "exclude_reason": "",
            }
        )

    return pd.DataFrame(rows)


def create_disturbance_marker_intervals(disturbances: pd.DataFrame) -> pd.DataFrame:
    """disturbances.csv에서 참고용 disturbance marker 구간을 생성합니다."""
    standardized = standardize_disturbances(disturbances)
    rows = []

    for _, row in standardized.iterrows():
        event_ts = row["event_start_ts"]
        if pd.isna(event_ts) or pd.isna(row["substation_id"]):
            continue

        rows.append(
            {
                **_base_interval_row(row),
                "report_timestamp": event_ts,
                "fault_type": "",
                "problem_type": row.get("disturbance_type", "unknown"),
                "efd_possible": pd.NA,
                "monitoring_potential": pd.NA,
                "interval_type": "disturbance_marker",
                "label": f"disturbance_{row.get('disturbance_type', 'unknown')}",
                "interval_start": event_ts,
                "interval_end": event_ts,
                "recommended_for_training": False,
                "exclude_reason": "disturbances.csv는 참고 이벤트로 사용하며 정상/고장 학습 라벨로 단정하지 않습니다.",
            }
        )

    return pd.DataFrame(rows)


def create_label_intervals(
    label_data: dict[str, pd.DataFrame],
    pre_fault_hours: int = 24,
    uncertain_hours: int = 1,
    include_disturbance_markers: bool = True,
) -> pd.DataFrame:
    """통합 라벨 데이터에서 label_interval 테이블을 생성합니다."""
    frames = [
        create_fault_intervals(
            label_data.get("faults", pd.DataFrame()),
            pre_fault_hours=pre_fault_hours,
            uncertain_hours=uncertain_hours,
        ),
        create_normal_candidate_intervals(label_data.get("normal_events", pd.DataFrame())),
    ]
    if include_disturbance_markers:
        frames.append(create_disturbance_marker_intervals(label_data.get("disturbances", pd.DataFrame())))

    intervals = pd.concat(frames, ignore_index=True, sort=False)
    if intervals.empty:
        return intervals

    intervals["substation_id"] = pd.to_numeric(intervals["substation_id"], errors="coerce").astype("Int64")
    intervals["event_id"] = pd.to_numeric(intervals["event_id"], errors="coerce").astype("Int64")
    intervals["interval_start"] = pd.to_datetime(intervals["interval_start"], errors="coerce")
    intervals["interval_end"] = pd.to_datetime(intervals["interval_end"], errors="coerce")
    intervals["report_timestamp"] = pd.to_datetime(intervals["report_timestamp"], errors="coerce")
    intervals = intervals.sort_values(
        ["manufacturer", "substation_id", "interval_start", "interval_type"],
        na_position="last",
    ).reset_index(drop=True)
    return intervals


def summarize_label_intervals(intervals: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """label_interval 테이블의 핵심 건수 요약을 반환합니다."""
    return {
        "label_counts": intervals.groupby("interval_type").size().reset_index(name="count"),
        "manufacturer_counts": intervals.groupby(["manufacturer", "interval_type"]).size().reset_index(name="count"),
        "fault_type_counts": (
            intervals[intervals["interval_type"].isin(["pre_fault", "uncertain", "fault"])]
            .groupby("fault_type")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        ),
    }


def save_label_intervals(
    intervals: pd.DataFrame,
    file_name: str = "label_intervals.csv",
    interim_root: Path = INTERIM_ROOT,
) -> Path:
    """label_interval 테이블을 data/interim에 저장합니다."""
    interim_root.mkdir(parents=True, exist_ok=True)
    output_path = interim_root / file_name
    intervals.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
