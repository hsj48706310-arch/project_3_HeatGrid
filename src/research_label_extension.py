"""Create candidate extended label intervals from Grade A additional faults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import INTERIM_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.research_events import markdown_table_from_df


INPUT_QUALITY_PATH = PROCESSED_ROOT / "research_additional_fault_quality.csv"
BASELINE_INTERVAL_PATH = INTERIM_ROOT / "label_intervals.csv"
OUTPUT_INTERVAL_PATH = INTERIM_ROOT / "research_extended_label_intervals.csv"
OUTPUT_REPORT_PATH = REPORT_ROOT / "research_extended_label_intervals.md"
PRE_FAULT_HOURS = 24
UNCERTAIN_HOURS = 1
OVERLAP_HOURS = 24
SOURCE_POLICY = "Research 04 Grade A additional fault extension policy"
SOURCE_EVENT_TYPE = "additional_fault_grade_a"
LABEL_PRIORITY_TEXT = "fault > uncertain > pre_fault > disturbance_marker > normal_candidate"


@dataclass(frozen=True)
class LabelExtensionArtifacts:
    """In-memory artifacts for Research 04."""

    grade_a_events: pd.DataFrame
    extended_intervals: pd.DataFrame
    manufacturer_interval_summary: pd.DataFrame
    substation_interval_summary: pd.DataFrame
    label_summary: pd.DataFrame
    overlap_event_summary: pd.DataFrame
    interval_gap_summary: pd.DataFrame
    baseline_intervals: pd.DataFrame


def load_grade_a_additional_faults(file_path: Path = INPUT_QUALITY_PATH) -> pd.DataFrame:
    """Load Research 03 results and keep only Grade A events."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["event_ts", "data_start", "data_end"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    grade_a = df[df["quality_grade"].eq("A")].copy()
    grade_a = grade_a.sort_values(["manufacturer", "substation_id", "event_ts"]).reset_index(drop=True)
    return grade_a


def load_baseline_intervals(file_path: Path = BASELINE_INTERVAL_PATH) -> pd.DataFrame:
    """Load current MVP label intervals for comparison."""
    baseline = pd.read_csv(file_path, low_memory=False)
    for column in ["interval_start", "interval_end", "report_timestamp"]:
        if column in baseline.columns:
            baseline[column] = pd.to_datetime(baseline[column], errors="coerce")
    return baseline


def attach_overlap_metadata(grade_a_events: pd.DataFrame) -> pd.DataFrame:
    """Mark events that have neighboring events within 24 hours."""
    result = grade_a_events.copy()
    result["previous_event_ts"] = pd.NaT
    result["next_event_ts"] = pd.NaT
    result["previous_gap_hours"] = pd.NA
    result["next_gap_hours"] = pd.NA
    result["nearby_event_count"] = 0
    result["overlap_flag"] = False

    for (manufacturer, substation_id), group in result.groupby(["manufacturer", "substation_id"], sort=False):
        group = group.sort_values("event_ts").reset_index()
        event_times = group["event_ts"]

        previous_ts = event_times.shift(1)
        next_ts = event_times.shift(-1)
        previous_gap = (event_times - previous_ts).dt.total_seconds() / 3600.0
        next_gap = (next_ts - event_times).dt.total_seconds() / 3600.0

        overlap_flags = []
        nearby_counts = []
        for idx, event_ts in enumerate(event_times):
            nearby_mask = (event_times - event_ts).abs().dt.total_seconds() / 3600.0 < OVERLAP_HOURS
            nearby_count = int(nearby_mask.sum() - 1)
            nearby_counts.append(nearby_count)
            overlap_flags.append(nearby_count > 0)

        result.loc[group["index"], "previous_event_ts"] = previous_ts.to_numpy()
        result.loc[group["index"], "next_event_ts"] = next_ts.to_numpy()
        result.loc[group["index"], "previous_gap_hours"] = previous_gap.to_numpy()
        result.loc[group["index"], "next_gap_hours"] = next_gap.to_numpy()
        result.loc[group["index"], "nearby_event_count"] = nearby_counts
        result.loc[group["index"], "overlap_flag"] = overlap_flags

    return result


def create_extended_label_intervals(grade_a_events: pd.DataFrame) -> pd.DataFrame:
    """Create pre_fault, uncertain, and fault intervals using MVP timing policy."""
    rows: list[dict[str, object]] = []

    for _, row in grade_a_events.iterrows():
        event_ts = row["event_ts"]
        extended_event_id = row["extended_event_id"]
        base = {
            "manufacturer": row["manufacturer"],
            "substation_id": row["substation_id"],
            "event_id": pd.NA,
            "source_file": row.get("source_file", "disturbances.csv"),
            "report_timestamp": event_ts,
            "fault_type": "additional_disturbance_fault",
            "problem_type": "disturbance_fault_only",
            "efd_possible": pd.NA,
            "monitoring_potential": pd.NA,
            "extended_event_id": extended_event_id,
            "source_event_type": SOURCE_EVENT_TYPE,
            "quality_grade": row["quality_grade"],
            "overlap_flag": bool(row["overlap_flag"]),
            "nearby_event_count": int(row["nearby_event_count"]),
            "source_policy": SOURCE_POLICY,
            "label_priority_policy": LABEL_PRIORITY_TEXT,
            "previous_event_ts": row.get("previous_event_ts"),
            "next_event_ts": row.get("next_event_ts"),
            "previous_gap_hours": row.get("previous_gap_hours"),
            "next_gap_hours": row.get("next_gap_hours"),
        }

        rows.append(
            {
                **base,
                "interval_type": "pre_fault",
                "label": "pre_fault",
                "interval_start": event_ts - pd.Timedelta(hours=PRE_FAULT_HOURS),
                "interval_end": event_ts - pd.Timedelta(hours=UNCERTAIN_HOURS),
                "recommended_for_training": True,
                "exclude_reason": "",
            }
        )
        rows.append(
            {
                **base,
                "interval_type": "uncertain",
                "label": "uncertain",
                "interval_start": event_ts - pd.Timedelta(hours=UNCERTAIN_HOURS),
                "interval_end": event_ts,
                "recommended_for_training": False,
                "exclude_reason": "Research 04 additional fault uncertainty interval.",
            }
        )
        rows.append(
            {
                **base,
                "interval_type": "fault",
                "label": "fault",
                "interval_start": event_ts,
                "interval_end": event_ts,
                "recommended_for_training": False,
                "exclude_reason": "Research 04 additional fault point interval.",
            }
        )

    interval_df = pd.DataFrame(rows)
    if interval_df.empty:
        return interval_df

    interval_df = interval_df.sort_values(
        ["manufacturer", "substation_id", "report_timestamp", "interval_type"]
    ).reset_index(drop=True)
    return interval_df


def summarize_extended_intervals(
    grade_a_events: pd.DataFrame,
    extended_intervals: pd.DataFrame,
    baseline_intervals: pd.DataFrame,
) -> LabelExtensionArtifacts:
    """Build summary tables used by notebook and report."""
    manufacturer_interval_summary = (
        extended_intervals.groupby(["manufacturer", "interval_type"])
        .size()
        .reset_index(name="interval_count")
        .sort_values(["manufacturer", "interval_type"])
        .reset_index(drop=True)
    )
    substation_interval_summary = (
        extended_intervals.groupby(["manufacturer", "substation_id", "interval_type"])
        .size()
        .reset_index(name="interval_count")
        .sort_values(["manufacturer", "substation_id", "interval_type"])
        .reset_index(drop=True)
    )
    label_summary = (
        extended_intervals.groupby("interval_type")
        .size()
        .reset_index(name="interval_count")
        .sort_values("interval_type")
        .reset_index(drop=True)
    )
    overlap_event_summary = (
        grade_a_events.groupby(["manufacturer", "overlap_flag"])
        .size()
        .reset_index(name="event_count")
        .sort_values(["manufacturer", "overlap_flag"])
        .reset_index(drop=True)
    )
    interval_gap_summary = grade_a_events[
        [
            "manufacturer",
            "substation_id",
            "extended_event_id",
            "previous_gap_hours",
            "next_gap_hours",
            "nearby_event_count",
            "overlap_flag",
        ]
    ].rename(columns={"additional_fault_event_id": "extended_event_id"})

    return LabelExtensionArtifacts(
        grade_a_events=grade_a_events,
        extended_intervals=extended_intervals,
        manufacturer_interval_summary=manufacturer_interval_summary,
        substation_interval_summary=substation_interval_summary,
        label_summary=label_summary,
        overlap_event_summary=overlap_event_summary,
        interval_gap_summary=interval_gap_summary,
        baseline_intervals=baseline_intervals,
    )


def build_report_text(artifacts: LabelExtensionArtifacts) -> str:
    """Create Korean markdown report for Research 04."""
    grade_a_count = len(artifacts.grade_a_events)
    overlap_count = int(artifacts.grade_a_events["overlap_flag"].sum())

    baseline_label_counts = (
        artifacts.baseline_intervals.groupby("interval_type")
        .size()
        .reset_index(name="baseline_interval_count")
        .sort_values("interval_type")
        .reset_index(drop=True)
    )
    compare_df = artifacts.label_summary.merge(
        baseline_label_counts,
        on="interval_type",
        how="left",
    )
    compare_df["increase_ratio_vs_baseline_same_label"] = (
        compare_df["interval_count"] / compare_df["baseline_interval_count"]
    ).map(lambda x: f"{x * 100:.1f}%" if pd.notna(x) else "")

    gap_stats = []
    for manufacturer, group in artifacts.grade_a_events.groupby("manufacturer", sort=True):
        previous = group["previous_gap_hours"].dropna()
        next_values = group["next_gap_hours"].dropna()
        all_gaps = pd.concat([previous, next_values], ignore_index=True)
        gap_stats.append(
            {
                "manufacturer": manufacturer,
                "gap_count": int(len(all_gaps)),
                "median_gap_hours": round(float(all_gaps.median()), 2) if not all_gaps.empty else "",
                "min_gap_hours": round(float(all_gaps.min()), 2) if not all_gaps.empty else "",
                "max_gap_hours": round(float(all_gaps.max()), 2) if not all_gaps.empty else "",
            }
        )
    gap_stats_df = pd.DataFrame(gap_stats)

    recommendation = (
        "Grade A 이벤트만 사용했고 interval 생성 정책도 기존 MVP와 동일하게 맞췄으므로, "
        "Research 05에서 training dataset 확장 실험으로 넘어가도 됩니다. "
        "다만 overlap_flag=True 이벤트는 같은 substation의 인접 고장과 구간이 겹칠 수 있으므로, "
        "학습 데이터 생성 단계에서 이벤트 중첩 처리 규칙을 명시적으로 적용하는 것이 좋습니다."
    )

    lines = [
        "# Research 04: Extended Label Interval Candidates",
        "",
        "## 1. 입력 정책",
        "",
        f"- 사용한 Grade A additional fault 수: **{grade_a_count}**",
        "- Grade B는 보류하고, Grade C는 제외했습니다.",
        "- 기존 `label_intervals.csv`는 수정하지 않았습니다.",
        "- 시간 규칙은 `src/labeling.py`의 기본 정책과 동일하게 적용했습니다.",
        "",
        "## 2. 생성된 interval 수",
        "",
        markdown_table_from_df(artifacts.label_summary),
        "",
        "## 3. manufacturer별 생성 interval 수",
        "",
        markdown_table_from_df(artifacts.manufacturer_interval_summary),
        "",
        "## 4. substation별 생성 interval 수",
        "",
        markdown_table_from_df(artifacts.substation_interval_summary.head(40)),
        "",
        "## 5. overlap 후보",
        "",
        markdown_table_from_df(artifacts.overlap_event_summary),
        "",
        f"- overlap_flag=True 이벤트 수: **{overlap_count}**",
        "",
        "## 6. 이벤트 간격 분포",
        "",
        markdown_table_from_df(gap_stats_df),
        "",
        "## 7. 기존 MVP label_intervals와 비교",
        "",
        markdown_table_from_df(compare_df),
        "",
        "## 8. 라벨 우선순위 정책 문서화",
        "",
        f"- 우선순위: **{LABEL_PRIORITY_TEXT}**",
        "- 이번 단계에서는 interval을 삭제하지 않고 overlap 후보만 표시했습니다.",
        "- `nearby_event_count`는 같은 manufacturer + substation_id에서 24시간 미만 거리의 다른 Grade A 이벤트 수입니다.",
        "",
        "## 9. Research 05 판단",
        "",
        recommendation,
        "",
    ]
    return "\n".join(lines)


def save_extended_intervals(
    artifacts: LabelExtensionArtifacts,
    csv_output_path: Path = OUTPUT_INTERVAL_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[Path, Path]:
    """Save Research 04 CSV and report."""
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_df = artifacts.extended_intervals.copy()
    for column in serializable_df.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable_df[column]):
            serializable_df[column] = serializable_df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    serializable_df.to_csv(csv_output_path, index=False, encoding="utf-8")

    report_text = build_report_text(artifacts)
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(report_text, encoding="utf-8")
    return csv_output_path, report_output_path


def run_label_extension(
    quality_path: Path = INPUT_QUALITY_PATH,
    baseline_interval_path: Path = BASELINE_INTERVAL_PATH,
) -> LabelExtensionArtifacts:
    """Run the full Research 04 workflow in memory."""
    grade_a_events = load_grade_a_additional_faults(file_path=quality_path)
    grade_a_events = grade_a_events.rename(columns={"additional_fault_event_id": "extended_event_id"})
    grade_a_events = attach_overlap_metadata(grade_a_events)
    baseline_intervals = load_baseline_intervals(file_path=baseline_interval_path)
    extended_intervals = create_extended_label_intervals(grade_a_events)
    return summarize_extended_intervals(
        grade_a_events=grade_a_events,
        extended_intervals=extended_intervals,
        baseline_intervals=baseline_intervals,
    )


def run_and_save_label_extension(
    quality_path: Path = INPUT_QUALITY_PATH,
    baseline_interval_path: Path = BASELINE_INTERVAL_PATH,
    csv_output_path: Path = OUTPUT_INTERVAL_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[LabelExtensionArtifacts, Path, Path]:
    """Run Research 04 and save outputs."""
    artifacts = run_label_extension(
        quality_path=quality_path,
        baseline_interval_path=baseline_interval_path,
    )
    csv_path, report_path = save_extended_intervals(
        artifacts,
        csv_output_path=csv_output_path,
        report_output_path=report_output_path,
    )
    return artifacts, csv_path, report_path
