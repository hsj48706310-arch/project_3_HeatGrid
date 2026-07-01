"""Feasibility analysis for extending the fault training dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import PREDIST_RAW_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.research_events import load_manufacturer_event_data, markdown_table_from_df
from src.training_dataset import (
    build_operational_file_index,
    build_training_feature_dataset,
    create_read_ranges,
    merge_read_ranges,
    preprocess_operational_ranges,
)


PRE_FAULT_HOURS = 24
UNCERTAIN_HOURS = 1
OUTPUT_CSV_PATH = PROCESSED_ROOT / "research_additional_fault_events.csv"
OUTPUT_REPORT_PATH = REPORT_ROOT / "research_extended_fault_dataset.md"
BASELINE_DATASET_PATH = PROCESSED_ROOT / "training_dataset_expanded.csv"


@dataclass(frozen=True)
class ExtensionArtifacts:
    """Bundle of research outputs kept in memory during execution."""

    additional_events: pd.DataFrame
    interval_df: pd.DataFrame
    window_df: pd.DataFrame
    feature_df: pd.DataFrame
    summary_df: pd.DataFrame
    baseline_stats: dict[str, int]


def _create_event_key(manufacturer: str, substation_id: int | pd.NA, event_ts: pd.Timestamp, index: int) -> str:
    substation_part = "na" if pd.isna(substation_id) else str(int(substation_id))
    event_part = event_ts.strftime("%Y%m%d_%H%M%S") if pd.notna(event_ts) else "nat"
    manufacturer_part = manufacturer.lower().replace(" ", "_")
    return f"{manufacturer_part}_additional_fault_{substation_part}_{event_part}_{index:04d}"


def load_additional_fault_events(raw_root: Path = PREDIST_RAW_ROOT) -> pd.DataFrame:
    """Extract disturbance fault events not already present in faults.csv."""
    loaded = load_manufacturer_event_data(raw_root=raw_root)
    rows: list[pd.DataFrame] = []

    for manufacturer in sorted(loaded):
        event_data = loaded[manufacturer]
        fault_keys = (
            event_data.faults[["substation_id", "report_date_ts"]]
            .dropna()
            .drop_duplicates()
            .rename(columns={"report_date_ts": "event_ts"})
        )
        disturbance_faults = event_data.disturbance_faults.copy()
        disturbance_faults = disturbance_faults.rename(columns={"event_start_ts": "event_ts"})

        additional = disturbance_faults.merge(
            fault_keys.assign(in_faults_csv=True),
            on=["substation_id", "event_ts"],
            how="left",
        )
        additional = additional[additional["in_faults_csv"].ne(True)].copy()
        additional = additional.sort_values(["substation_id", "event_ts"]).reset_index(drop=True)
        additional["additional_fault_index"] = range(1, len(additional) + 1)
        additional["additional_fault_event_id"] = [
            _create_event_key(manufacturer, row["substation_id"], row["event_ts"], int(row["additional_fault_index"]))
            for _, row in additional.iterrows()
        ]
        rows.append(additional)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def assess_operational_feasibility(
    additional_events: pd.DataFrame,
    raw_root: Path = PREDIST_RAW_ROOT,
) -> pd.DataFrame:
    """Attach operational data coverage needed for strict Research 02 feasibility."""
    operational_index = build_operational_file_index(raw_root=raw_root)
    merged = additional_events.merge(
        operational_index,
        on=["manufacturer", "substation_id"],
        how="left",
    )

    merged["operational_data_exists"] = merged["path"].notna()
    merged["event_in_operational_range"] = merged["operational_data_exists"] & merged["event_ts"].between(
        merged["data_start"], merged["data_end"]
    )
    merged["pre_fault_24h_history_available"] = merged["operational_data_exists"] & (
        (merged["event_ts"] - pd.Timedelta(hours=PRE_FAULT_HOURS)) >= merged["data_start"]
    )
    merged["uncertain_1h_history_available"] = merged["operational_data_exists"] & (
        (merged["event_ts"] - pd.Timedelta(hours=UNCERTAIN_HOURS)) >= merged["data_start"]
    )
    merged["strict_label_alignment_feasible"] = (
        merged["event_in_operational_range"]
        & merged["pre_fault_24h_history_available"]
        & merged["uncertain_1h_history_available"]
    )
    return merged


def build_additional_fault_intervals(additional_events: pd.DataFrame) -> pd.DataFrame:
    """Create research-only label intervals for strict-feasible additional fault events."""
    rows: list[dict] = []

    for _, row in additional_events[additional_events["strict_label_alignment_feasible"]].iterrows():
        event_ts = row["event_ts"]
        event_id = row["additional_fault_event_id"]
        common = {
            "manufacturer": row["manufacturer"],
            "substation_id": row["substation_id"],
            "event_id": event_id,
            "source_file": row.get("source_file", "disturbances.csv"),
            "report_timestamp": event_ts,
            "fault_type": "additional_disturbance_fault",
            "problem_type": "disturbance_fault_only",
            "efd_possible": pd.NA,
            "monitoring_potential": pd.NA,
        }

        rows.append(
            {
                **common,
                "interval_type": "pre_fault",
                "label": "pre_fault",
                "interval_start": event_ts - pd.Timedelta(hours=PRE_FAULT_HOURS),
                "interval_end": event_ts - pd.Timedelta(hours=UNCERTAIN_HOURS),
                "recommended_for_training": True,
                "exclude_reason": "",
                "path": row["path"],
                "data_start": row["data_start"],
                "data_end": row["data_end"],
            }
        )
        rows.append(
            {
                **common,
                "interval_type": "uncertain",
                "label": "uncertain",
                "interval_start": event_ts - pd.Timedelta(hours=UNCERTAIN_HOURS),
                "interval_end": event_ts,
                "recommended_for_training": False,
                "exclude_reason": "Research 02 additional fault event uncertainty window.",
                "path": row["path"],
                "data_start": row["data_start"],
                "data_end": row["data_end"],
            }
        )
        rows.append(
            {
                **common,
                "interval_type": "fault",
                "label": "fault",
                "interval_start": event_ts,
                "interval_end": event_ts,
                "recommended_for_training": False,
                "exclude_reason": "Research 02 additional fault point event.",
                "path": row["path"],
                "data_start": row["data_start"],
                "data_end": row["data_end"],
            }
        )

    return pd.DataFrame(rows)


def estimate_dataset_expansion(
    additional_events: pd.DataFrame,
    interval_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create windows and features for strict-feasible additional fault events."""
    if interval_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    read_ranges = create_read_ranges(interval_df)
    merged_ranges = merge_read_ranges(read_ranges)
    operational_df = preprocess_operational_ranges(merged_ranges)
    if operational_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    feature_df, window_df, _ = build_training_feature_dataset(
        operational_df=operational_df,
        label_intervals=interval_df,
    )
    return operational_df, window_df, feature_df


def summarize_baseline_dataset(file_path: Path = BASELINE_DATASET_PATH) -> dict[str, int]:
    """Read the current MVP training dataset for comparison."""
    baseline_df = pd.read_csv(file_path, low_memory=False)
    label_counts = baseline_df["window_label"].value_counts()
    return {
        "baseline_total_rows": int(len(baseline_df)),
        "baseline_fault_rows": int(label_counts.get("fault", 0)),
        "baseline_pre_fault_rows": int(label_counts.get("pre_fault", 0)),
        "baseline_uncertain_rows": int(label_counts.get("uncertain", 0)),
    }


def attach_window_feature_metrics(
    additional_events: pd.DataFrame,
    window_df: pd.DataFrame,
    feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate generated windows/features back to each additional fault event."""
    result = additional_events.copy()

    if window_df.empty or feature_df.empty:
        for column in [
            "generated_total_windows",
            "generated_fault_windows",
            "generated_pre_fault_windows",
            "generated_uncertain_windows",
            "generated_feature_rows",
        ]:
            result[column] = 0
        result["window_generation_feasible"] = False
        result["feature_generation_feasible"] = False
        return result

    window_counts = (
        window_df.groupby(["matched_event_id", "window_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"matched_event_id": "additional_fault_event_id"})
    )
    for label in ["fault", "pre_fault", "uncertain"]:
        if label not in window_counts.columns:
            window_counts[label] = 0
    window_counts["generated_total_windows"] = window_counts[["fault", "pre_fault", "uncertain"]].sum(axis=1)
    window_counts = window_counts.rename(
        columns={
            "fault": "generated_fault_windows",
            "pre_fault": "generated_pre_fault_windows",
            "uncertain": "generated_uncertain_windows",
        }
    )

    feature_counts = (
        feature_df.groupby("matched_event_id")
        .size()
        .reset_index(name="generated_feature_rows")
        .rename(columns={"matched_event_id": "additional_fault_event_id"})
    )

    result = result.merge(window_counts, on="additional_fault_event_id", how="left")
    result = result.merge(feature_counts, on="additional_fault_event_id", how="left")

    count_columns = [
        "generated_total_windows",
        "generated_fault_windows",
        "generated_pre_fault_windows",
        "generated_uncertain_windows",
        "generated_feature_rows",
    ]
    for column in count_columns:
        result[column] = result[column].fillna(0).astype(int)

    result["window_generation_feasible"] = result["generated_total_windows"] > 0
    result["feature_generation_feasible"] = result["generated_feature_rows"] > 0
    return result


def build_summary_table(
    additional_events: pd.DataFrame,
    baseline_stats: dict[str, int],
) -> pd.DataFrame:
    """Summarize Research 02 metrics by manufacturer."""
    rows: list[dict] = []

    for manufacturer, group in additional_events.groupby("manufacturer", sort=True):
        strict_group = group[group["strict_label_alignment_feasible"]]
        row = {
            "manufacturer": manufacturer,
            "existing_fault_count": int(group["existing_fault_count"].iloc[0]),
            "additional_fault_count": int(len(group)),
            "operational_data_exists_rate": float(group["operational_data_exists"].mean()) if len(group) else 0.0,
            "strict_label_alignment_rate": float(group["strict_label_alignment_feasible"].mean()) if len(group) else 0.0,
            "window_generation_rate": float(group["window_generation_feasible"].mean()) if len(group) else 0.0,
            "feature_generation_rate": float(group["feature_generation_feasible"].mean()) if len(group) else 0.0,
            "generated_fault_windows": int(group["generated_fault_windows"].sum()),
            "generated_pre_fault_windows": int(group["generated_pre_fault_windows"].sum()),
            "generated_uncertain_windows": int(group["generated_uncertain_windows"].sum()),
            "generated_total_windows": int(group["generated_total_windows"].sum()),
            "generated_feature_rows": int(group["generated_feature_rows"].sum()),
            "strict_feasible_event_count": int(len(strict_group)),
        }
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df["dataset_increase_vs_mvp"] = (
        summary_df["generated_total_windows"] / baseline_stats["baseline_total_rows"]
        if baseline_stats["baseline_total_rows"]
        else 0.0
    )
    summary_df["fault_window_increase_vs_mvp"] = (
        summary_df["generated_fault_windows"] / baseline_stats["baseline_fault_rows"]
        if baseline_stats["baseline_fault_rows"]
        else 0.0
    )
    summary_df["pre_fault_window_increase_vs_mvp"] = (
        summary_df["generated_pre_fault_windows"] / baseline_stats["baseline_pre_fault_rows"]
        if baseline_stats["baseline_pre_fault_rows"]
        else 0.0
    )
    return summary_df


def _format_ratio(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_report_text(
    additional_events: pd.DataFrame,
    summary_df: pd.DataFrame,
    baseline_stats: dict[str, int],
) -> str:
    """Create the Korean markdown report for Research 02."""
    display_summary = summary_df.copy()
    for column in [
        "operational_data_exists_rate",
        "strict_label_alignment_rate",
        "window_generation_rate",
        "feature_generation_rate",
        "dataset_increase_vs_mvp",
        "fault_window_increase_vs_mvp",
        "pre_fault_window_increase_vs_mvp",
    ]:
        display_summary[column] = display_summary[column].map(_format_ratio)

    substation_distribution = (
        additional_events.groupby(["manufacturer", "substation_id"])
        .size()
        .reset_index(name="additional_fault_count")
        .sort_values(["manufacturer", "additional_fault_count", "substation_id"], ascending=[True, False, True])
    )
    time_distribution = (
        additional_events.assign(event_month=additional_events["event_ts"].dt.to_period("M").astype("string"))
        .groupby(["manufacturer", "event_month"])
        .size()
        .reset_index(name="additional_fault_count")
        .sort_values(["manufacturer", "event_month"])
    )

    total_generated_windows = int(summary_df["generated_total_windows"].sum()) if not summary_df.empty else 0
    total_dataset_increase_ratio = (
        total_generated_windows / baseline_stats["baseline_total_rows"]
        if baseline_stats["baseline_total_rows"]
        else 0.0
    )

    if additional_events["feature_generation_feasible"].mean() >= 0.8:
        judgement = (
            "추가 fault 이벤트는 상당수가 운영 데이터와 연결되고, 실제 윈도우/feature 생성까지 가능하므로 "
            "학습 데이터 확장 후보로 검토할 가치가 높습니다. 다만 `faults.csv`에 없는 이유가 라벨 품질 차이인지, "
            "운영상 경미한 이슈인지 추가 검증이 필요합니다."
        )
    else:
        judgement = (
            "추가 fault 이벤트 중 일부는 운영 데이터 연결이나 feature 생성 단계에서 탈락하므로, "
            "즉시 학습 데이터에 모두 포함하기보다는 품질 필터를 먼저 설계하는 편이 안전합니다."
        )

    next_checks = (
        "Research 03 이전에는 `faults.csv`에 없는 추가 fault가 실제 고장인지, 경미한 disturbance인지, "
        "또는 중복 기록인지 도메인 검토가 필요합니다. 또한 manufacturer 2에서 운영 데이터가 없는 추가 이벤트의 원인도 확인해야 합니다."
    )

    lines = [
        "# Research 02: Extended Fault Dataset Feasibility",
        "",
        "## 1. 분석 목적",
        "",
        "- `disturbances(type=fault)`에만 존재하는 추가 fault 이벤트를 추출합니다.",
        "- 운영 데이터 존재 여부와 기존 03 방식 수준의 interval/window/feature 생성 가능성을 검토합니다.",
        "- 모델 재학습 없이 학습 데이터 확장 가능성만 평가합니다.",
        "",
        "## 2. MVP 기준선",
        "",
        f"- 기존 MVP 학습 데이터(`training_dataset_expanded.csv`) 전체 행 수: **{baseline_stats['baseline_total_rows']}**",
        f"- 기존 fault window 수: **{baseline_stats['baseline_fault_rows']}**",
        f"- 기존 pre_fault window 수: **{baseline_stats['baseline_pre_fault_rows']}**",
        "",
        "## 3. 제조사별 확장 가능성 요약",
        "",
        markdown_table_from_df(display_summary),
        "",
        "## 4. 추가 fault 이벤트의 substation 분포",
        "",
        markdown_table_from_df(substation_distribution.head(40)),
        "",
        "## 5. 추가 fault 이벤트의 시간 분포",
        "",
        markdown_table_from_df(time_distribution),
        "",
        "## 6. 해석",
        "",
        judgement,
        "",
        f"- 전체 예상 Dataset 증가량: **{total_generated_windows} rows**",
        f"- MVP 대비 전체 Dataset 증가율: **{_format_ratio(total_dataset_increase_ratio)}**",
        "",
        "## 7. 판단",
        "",
        "- 엄격 기준은 `event 시점 존재 + 24시간 pre_fault 이력 + 1시간 uncertain 이력`을 모두 만족하는 경우로 정의했습니다.",
        "- 이 기준을 통과한 이벤트에 대해서만 Research 02 확장 후보로 간주했습니다.",
        "- 실제 학습 반영 전에는 추가 fault 라벨의 품질과 운영상 의미를 별도로 검토해야 합니다.",
        "",
        "## 8. Research 03 이전 추가 확인 사항",
        "",
        next_checks,
        "",
    ]
    return "\n".join(lines)


def run_extended_fault_dataset_feasibility(
    raw_root: Path = PREDIST_RAW_ROOT,
) -> ExtensionArtifacts:
    """Run the full Research 02 feasibility workflow."""
    additional_events = load_additional_fault_events(raw_root=raw_root)

    existing_fault_counts = (
        load_manufacturer_event_data(raw_root=raw_root)
        .keys()
    )
    assessed = assess_operational_feasibility(additional_events, raw_root=raw_root)
    fault_count_map = {
        manufacturer: int(len(load_manufacturer_event_data(raw_root=raw_root)[manufacturer].faults))
        for manufacturer in existing_fault_counts
    }
    assessed["existing_fault_count"] = assessed["manufacturer"].map(fault_count_map).astype(int)

    interval_df = build_additional_fault_intervals(assessed)
    _, window_df, feature_df = estimate_dataset_expansion(assessed, interval_df)
    assessed = attach_window_feature_metrics(assessed, window_df, feature_df)
    baseline_stats = summarize_baseline_dataset()
    summary_df = build_summary_table(assessed, baseline_stats)

    return ExtensionArtifacts(
        additional_events=assessed,
        interval_df=interval_df,
        window_df=window_df,
        feature_df=feature_df,
        summary_df=summary_df,
        baseline_stats=baseline_stats,
    )


def save_research_outputs(
    artifacts: ExtensionArtifacts,
    csv_output_path: Path = OUTPUT_CSV_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[Path, Path]:
    """Persist Research 02 outputs."""
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_events = artifacts.additional_events.copy()
    for column in serializable_events.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable_events[column]):
            serializable_events[column] = serializable_events[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    serializable_events.to_csv(csv_output_path, index=False, encoding="utf-8")

    report_text = build_report_text(
        additional_events=artifacts.additional_events,
        summary_df=artifacts.summary_df,
        baseline_stats=artifacts.baseline_stats,
    )
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(report_text, encoding="utf-8")
    return csv_output_path, report_output_path


def run_and_save_extended_fault_dataset_feasibility(
    raw_root: Path = PREDIST_RAW_ROOT,
    csv_output_path: Path = OUTPUT_CSV_PATH,
    report_output_path: Path = OUTPUT_REPORT_PATH,
) -> tuple[ExtensionArtifacts, Path, Path]:
    """Run Research 02 and save the CSV/report outputs."""
    artifacts = run_extended_fault_dataset_feasibility(raw_root=raw_root)
    csv_path, report_path = save_research_outputs(
        artifacts,
        csv_output_path=csv_output_path,
        report_output_path=report_output_path,
    )
    return artifacts, csv_path, report_path
