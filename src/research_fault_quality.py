"""Quality checks for additional fault events before label extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import PREDIST_RAW_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.research_events import markdown_table_from_df
from src.research_events import load_manufacturer_event_data
from src.training_dataset import read_operational_range


INPUT_CSV_PATH = PROCESSED_ROOT / "research_additional_fault_events.csv"
OUTPUT_CSV_PATH = PROCESSED_ROOT / "research_additional_fault_quality.csv"
OUTPUT_REPORT_PATH = REPORT_ROOT / "research_additional_fault_quality.md"
PRE_FAULT_HOURS = 24
POST_FAULT_HOURS = 1


@dataclass(frozen=True)
class FaultQualityArtifacts:
    """In-memory outputs for Research 03."""

    quality_df: pd.DataFrame
    manufacturer_grade_summary: pd.DataFrame
    substation_grade_summary: pd.DataFrame
    disconnected_events: pd.DataFrame


def load_additional_fault_events(file_path: Path = INPUT_CSV_PATH) -> pd.DataFrame:
    """Load Research 02 output and parse timestamps."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["event_ts", "data_start", "data_end"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def _expected_operational_path(manufacturer: str, substation_id: int | float | pd.NA) -> Path | None:
    if pd.isna(substation_id):
        return None
    return (
        PREDIST_RAW_ROOT
        / manufacturer
        / "operational_data"
        / f"substation_{int(substation_id)}.csv"
    )


def _load_local_operational_slice(file_path: Path, event_ts: pd.Timestamp) -> pd.DataFrame:
    raw_slice = read_operational_range(
        file_path=file_path,
        start=event_ts - pd.Timedelta(hours=PRE_FAULT_HOURS),
        end=event_ts + pd.Timedelta(hours=POST_FAULT_HOURS),
    )
    if raw_slice.empty:
        return raw_slice
    raw_slice["timestamp"] = pd.to_datetime(raw_slice["timestamp"], errors="coerce")
    return raw_slice.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def _evaluate_operational_slice(operational_slice: pd.DataFrame, event_ts: pd.Timestamp) -> dict[str, object]:
    if operational_slice.empty or "timestamp" not in operational_slice.columns:
        return {
            "pre_fault_row_count_local": 0,
            "post_fault_row_count_local": 0,
            "pre_fault_first_ts_local": pd.NaT,
            "pre_fault_last_ts_local": pd.NaT,
            "post_fault_first_ts_local": pd.NaT,
            "post_fault_last_ts_local": pd.NaT,
            "pre_fault_local_data_present": False,
            "post_fault_local_data_present": False,
        }

    pre_start = event_ts - pd.Timedelta(hours=PRE_FAULT_HOURS)
    post_end = event_ts + pd.Timedelta(hours=POST_FAULT_HOURS)

    pre_slice = operational_slice[
        (operational_slice["timestamp"] >= pre_start) & (operational_slice["timestamp"] < event_ts)
    ].copy()
    post_slice = operational_slice[
        (operational_slice["timestamp"] >= event_ts) & (operational_slice["timestamp"] <= post_end)
    ].copy()

    pre_first = pre_slice["timestamp"].min() if not pre_slice.empty else pd.NaT
    pre_last = pre_slice["timestamp"].max() if not pre_slice.empty else pd.NaT
    post_first = post_slice["timestamp"].min() if not post_slice.empty else pd.NaT
    post_last = post_slice["timestamp"].max() if not post_slice.empty else pd.NaT

    return {
        "pre_fault_row_count_local": int(len(pre_slice)),
        "post_fault_row_count_local": int(len(post_slice)),
        "pre_fault_first_ts_local": pre_first,
        "pre_fault_last_ts_local": pre_last,
        "post_fault_first_ts_local": post_first,
        "post_fault_last_ts_local": post_last,
        "pre_fault_local_data_present": bool(len(pre_slice) > 0),
        "post_fault_local_data_present": bool(len(post_slice) > 0),
    }


def _assign_quality_grade(row: pd.Series) -> tuple[str, str, bool]:
    if bool(row.get("duplicate_in_faults_csv", False)):
        return "C", "faults.csv와 중복되어 추가 라벨 후보로 사용할 필요가 없습니다.", False

    if not bool(row.get("operational_data_exists", False)):
        return "C", "해당 substation의 운영 데이터 파일이 없어 라벨 검증이 불가능합니다.", False

    if not bool(row.get("event_in_operational_range", False)):
        return "C", "운영 데이터 파일은 있지만 이벤트 시각이 데이터 범위 밖입니다.", False

    if (
        bool(row.get("pre_fault_24h_range_available", False))
        and bool(row.get("post_fault_1h_range_available", False))
        and bool(row.get("pre_fault_local_data_present", False))
        and bool(row.get("post_fault_local_data_present", False))
    ):
        return "A", "이전 24시간과 이후 1시간 데이터가 모두 확인되어 확장 라벨 후보로 적합합니다.", True

    if bool(row.get("pre_fault_local_data_present", False)) or bool(row.get("post_fault_local_data_present", False)):
        return "B", "일부 구간 데이터는 있으나 기준 시간 범위를 모두 충족하지 않아 조건부 검토가 필요합니다.", False

    return "C", "이벤트 주변 운영 데이터가 부족하여 확장 라벨 후보에서 제외하는 편이 안전합니다.", False


def evaluate_additional_fault_quality(
    additional_fault_events: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate each additional fault event and assign a quality grade."""
    loaded = load_manufacturer_event_data(raw_root=PREDIST_RAW_ROOT)
    duplicate_keys: set[tuple[str, int, pd.Timestamp]] = set()
    for manufacturer, event_data in loaded.items():
        for _, fault_row in event_data.faults[["substation_id", "report_date_ts"]].dropna().iterrows():
            duplicate_keys.add((manufacturer, int(fault_row["substation_id"]), fault_row["report_date_ts"]))

    rows: list[dict[str, object]] = []

    for _, row in additional_fault_events.iterrows():
        event_ts = row["event_ts"]
        path_value = row.get("path")
        operational_path = Path(path_value) if isinstance(path_value, str) and path_value else None
        expected_path = _expected_operational_path(row["manufacturer"], row["substation_id"])

        record = row.to_dict()
        record["expected_operational_path"] = str(expected_path) if expected_path is not None else ""
        record["operational_file_present_on_disk"] = bool(
            expected_path is not None and expected_path.exists()
        )
        duplicate_key = None
        if pd.notna(row.get("substation_id")) and pd.notna(event_ts):
            duplicate_key = (row["manufacturer"], int(row["substation_id"]), event_ts)
        record["duplicate_in_faults_csv"] = bool(duplicate_key in duplicate_keys)
        record["pre_fault_24h_range_available"] = bool(
            row.get("operational_data_exists", False)
            and pd.notna(row.get("data_start"))
            and pd.notna(event_ts)
            and row["data_start"] <= event_ts - pd.Timedelta(hours=PRE_FAULT_HOURS)
        )
        record["post_fault_1h_range_available"] = bool(
            row.get("operational_data_exists", False)
            and pd.notna(row.get("data_end"))
            and pd.notna(event_ts)
            and row["data_end"] >= event_ts + pd.Timedelta(hours=POST_FAULT_HOURS)
        )

        if operational_path is not None and pd.notna(event_ts):
            operational_slice = _load_local_operational_slice(operational_path, event_ts)
            record.update(_evaluate_operational_slice(operational_slice, event_ts))
        else:
            record.update(
                {
                    "pre_fault_row_count_local": 0,
                    "post_fault_row_count_local": 0,
                    "pre_fault_first_ts_local": pd.NaT,
                    "pre_fault_last_ts_local": pd.NaT,
                    "post_fault_first_ts_local": pd.NaT,
                    "post_fault_last_ts_local": pd.NaT,
                    "pre_fault_local_data_present": False,
                    "post_fault_local_data_present": False,
                }
            )

        if not record["operational_data_exists"]:
            record["disconnection_reason"] = "운영 데이터 파일 미존재"
        elif not record["event_in_operational_range"]:
            record["disconnection_reason"] = "이벤트 시각이 운영 데이터 범위 밖"
        else:
            record["disconnection_reason"] = ""

        grade, note, recommended = _assign_quality_grade(pd.Series(record))
        record["quality_grade"] = grade
        record["quality_note"] = note
        record["recommended_for_extension"] = recommended
        rows.append(record)

    quality_df = pd.DataFrame(rows)
    for column in quality_df.columns:
        if quality_df[column].dtype == "datetime64[ns]":
            quality_df[column] = pd.to_datetime(quality_df[column], errors="coerce")
    return quality_df


def summarize_quality_results(quality_df: pd.DataFrame) -> FaultQualityArtifacts:
    """Build manufacturer/substation summaries and disconnected event table."""
    manufacturer_grade_summary = (
        quality_df.groupby(["manufacturer", "quality_grade"])
        .size()
        .reset_index(name="event_count")
        .sort_values(["manufacturer", "quality_grade"])
        .reset_index(drop=True)
    )

    substation_grade_summary = (
        quality_df.groupby(["manufacturer", "substation_id", "quality_grade"])
        .size()
        .reset_index(name="event_count")
        .sort_values(["manufacturer", "substation_id", "quality_grade"])
        .reset_index(drop=True)
    )

    disconnected_events = quality_df[~quality_df["operational_data_exists"]].copy()
    disconnected_events = disconnected_events[
        [
            "manufacturer",
            "substation_id",
            "event_ts",
            "expected_operational_path",
            "disconnection_reason",
        ]
    ].sort_values(["manufacturer", "substation_id", "event_ts"])

    return FaultQualityArtifacts(
        quality_df=quality_df,
        manufacturer_grade_summary=manufacturer_grade_summary,
        substation_grade_summary=substation_grade_summary,
        disconnected_events=disconnected_events,
    )


def build_quality_report(artifacts: FaultQualityArtifacts) -> str:
    """Create the Korean markdown report for Research 03."""
    quality_df = artifacts.quality_df
    grade_counts = quality_df["quality_grade"].value_counts().reindex(["A", "B", "C"], fill_value=0)
    recommended_count = int(quality_df["recommended_for_extension"].sum())
    excluded_count = int((quality_df["quality_grade"] == "C").sum())
    disconnected_substations_m2 = (
        artifacts.disconnected_events[artifacts.disconnected_events["manufacturer"].eq("manufacturer 2")]["substation_id"]
        .dropna()
        .astype(int)
        .drop_duplicates()
        .tolist()
    )

    manufacturer_summary = (
        quality_df.groupby("manufacturer")
        .agg(
            total_additional_faults=("additional_fault_event_id", "count"),
            recommended_count=("recommended_for_extension", "sum"),
            excluded_count=("quality_grade", lambda s: int((s == "C").sum())),
        )
        .reset_index()
    )

    policy_lines = [
        "1. `faults.csv`와 exact timestamp 기준으로 중복되지 않는 이벤트만 확장 후보로 사용합니다.",
        "2. 운영 데이터 파일이 실제로 존재하고, 이벤트 시각이 운영 범위 안에 있어야 합니다.",
        "3. 이벤트 이전 24시간과 이후 1시간 범위가 모두 확보되는 Grade A 이벤트만 Research 04 기본 포함 대상으로 권장합니다.",
        "4. Grade B 이벤트는 도메인 검토 후 별도 실험군으로만 다루고 기본 확장 라벨셋에서는 제외하는 편이 안전합니다.",
        "5. Grade C 이벤트는 운영 데이터 부재 또는 범위 부족으로 확장 라벨셋에서 제외합니다.",
    ]

    policy_text = "\n".join(f"- {line}" for line in policy_lines)

    report_lines = [
        "# Research 03: Additional Fault Quality Check",
        "",
        "## 1. 전체 추가 fault 이벤트 수",
        "",
        f"- 전체 additional fault 수: **{len(quality_df)}**",
        f"- Grade A: **{int(grade_counts['A'])}**",
        f"- Grade B: **{int(grade_counts['B'])}**",
        f"- Grade C: **{int(grade_counts['C'])}**",
        "",
        "## 2. manufacturer별 품질 등급 분포",
        "",
        markdown_table_from_df(artifacts.manufacturer_grade_summary),
        "",
        "## 3. substation별 품질 등급 분포",
        "",
        markdown_table_from_df(artifacts.substation_grade_summary.head(40)),
        "",
        "## 4. 미연결 이벤트 목록 요약",
        "",
        markdown_table_from_df(artifacts.disconnected_events),
        "",
        (
            f"- manufacturer 2 미연결 11건은 모두 운영 파일이 없는 substation "
            f"`{', '.join(map(str, disconnected_substations_m2))}`에서 발생했습니다."
            if disconnected_substations_m2
            else "- manufacturer 2 미연결 원인은 보고서 생성 시점에 별도 확인되지 않았습니다."
        ),
        "",
        "## 5. 사용 권장 / 제외 후보",
        "",
        markdown_table_from_df(manufacturer_summary),
        "",
        f"- 최종 사용 권장 additional fault 수: **{recommended_count}**",
        f"- 제외 후보 이벤트 수: **{excluded_count}**",
        "",
        "## 6. 확장 라벨셋 포함 기준 제안",
        "",
        policy_text,
        "",
        "## 7. Research 04 정책",
        "",
        "Research 04에서 실제 확장 `label_interval`을 만들 때는 **Grade A만 기본 포함**하고, "
        "Grade B는 별도 검토 목록으로 분리하는 정책을 권장합니다. "
        "특히 manufacturer 2의 substation 22와 30은 운영 파일 자체가 없으므로 기본 정책에서 제외해야 합니다.",
        "",
    ]
    return "\n".join(report_lines)


def save_quality_outputs(
    artifacts: FaultQualityArtifacts,
    csv_output_path: Path = OUTPUT_CSV_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[Path, Path]:
    """Save the quality CSV and markdown report."""
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_df = artifacts.quality_df.copy()
    for column in serializable_df.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable_df[column]):
            serializable_df[column] = serializable_df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    serializable_df.to_csv(csv_output_path, index=False, encoding="utf-8")

    report_text = build_quality_report(artifacts)
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(report_text, encoding="utf-8")
    return csv_output_path, report_output_path


def run_quality_check(
    input_csv_path: Path = INPUT_CSV_PATH,
) -> FaultQualityArtifacts:
    """Run the full Research 03 quality workflow."""
    additional_fault_events = load_additional_fault_events(file_path=input_csv_path)
    quality_df = evaluate_additional_fault_quality(additional_fault_events)
    return summarize_quality_results(quality_df)


def run_and_save_quality_check(
    input_csv_path: Path = INPUT_CSV_PATH,
    csv_output_path: Path = OUTPUT_CSV_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[FaultQualityArtifacts, Path, Path]:
    """Run Research 03 and persist outputs."""
    artifacts = run_quality_check(input_csv_path=input_csv_path)
    csv_path, report_path = save_quality_outputs(
        artifacts,
        csv_output_path=csv_output_path,
        report_output_path=report_output_path,
    )
    return artifacts, csv_path, report_path
