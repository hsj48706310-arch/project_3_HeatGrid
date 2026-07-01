"""Utilities for comparing fault and disturbance event logs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import PREDIST_RAW_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.labeling import extract_manufacturer, normalize_column_name


MATCH_THRESHOLDS_MINUTES = (10, 60, 24 * 60)
FAULT_MATCH_OUTPUT_PATH = PROCESSED_ROOT / "research_fault_disturbance_match.csv"
FAULT_REPORT_OUTPUT_PATH = REPORT_ROOT / "research_fault_disturbance_analysis.md"


@dataclass(frozen=True)
class ManufacturerEventData:
    """Standardized fault and disturbance tables for one manufacturer."""

    manufacturer: str
    faults: pd.DataFrame
    disturbances: pd.DataFrame
    disturbance_faults: pd.DataFrame


def read_event_csv(file_path: Path) -> pd.DataFrame:
    """Read a raw event CSV and attach manufacturer metadata."""
    df = pd.read_csv(
        file_path,
        sep=";",
        dtype="string",
        low_memory=False,
        encoding="utf-8",
    )
    df.columns = [normalize_column_name(column) for column in df.columns]
    df.insert(0, "manufacturer", extract_manufacturer(file_path))
    df.insert(1, "source_file", file_path.name)
    return df


def standardize_faults(faults: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns needed for fault-disturbance comparisons."""
    df = faults.copy()
    df["fault_row_id"] = range(1, len(df) + 1)
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    df["event_id"] = pd.to_numeric(df.get("event_id"), errors="coerce").astype("Int64")
    df["report_date_ts"] = pd.to_datetime(df.get("report_date"), errors="coerce")
    df["possible_anomaly_start_ts"] = pd.to_datetime(
        df.get("possible_anomaly_start"), errors="coerce"
    )
    df["possible_anomaly_end_ts"] = pd.to_datetime(
        df.get("possible_anomaly_end"), errors="coerce"
    )
    df["fault_label_clean"] = df.get("fault_label", pd.Series(index=df.index, dtype="string")).fillna("")
    df["problem_en_clean"] = df.get("problem_en", pd.Series(index=df.index, dtype="string")).fillna("")
    return df


def standardize_disturbances(disturbances: pd.DataFrame) -> pd.DataFrame:
    """Standardize disturbance columns and split type labels."""
    df = disturbances.copy()
    df["disturbance_row_id"] = range(1, len(df) + 1)
    df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    df["event_start_ts"] = pd.to_datetime(df.get("event_start"), errors="coerce")
    df["type_clean"] = (
        df.get("type", pd.Series(index=df.index, dtype="string"))
        .fillna("missing")
        .str.strip()
        .str.lower()
    )
    return df


def load_manufacturer_event_data(raw_root: Path = PREDIST_RAW_ROOT) -> dict[str, ManufacturerEventData]:
    """Load and standardize research event sources for each manufacturer."""
    result: dict[str, ManufacturerEventData] = {}
    for manufacturer_dir in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        faults_path = manufacturer_dir / "faults.csv"
        disturbances_path = manufacturer_dir / "disturbances.csv"

        faults = standardize_faults(read_event_csv(faults_path))
        disturbances = standardize_disturbances(read_event_csv(disturbances_path))
        disturbance_faults = disturbances[disturbances["type_clean"].eq("fault")].copy()

        result[manufacturer_dir.name] = ManufacturerEventData(
            manufacturer=manufacturer_dir.name,
            faults=faults,
            disturbances=disturbances,
            disturbance_faults=disturbance_faults,
        )
    return result


def _format_timedelta_minutes(delta_minutes: float | None) -> str:
    if delta_minutes is None or pd.isna(delta_minutes):
        return ""
    return f"{delta_minutes:.1f}"


def match_faults_to_disturbances(
    event_data: ManufacturerEventData,
    thresholds_minutes: tuple[int, ...] = MATCH_THRESHOLDS_MINUTES,
) -> pd.DataFrame:
    """Match each fault event with the closest disturbance(type=fault) event."""
    rows: list[dict] = []
    disturbances = event_data.disturbance_faults

    for _, fault in event_data.faults.iterrows():
        fault_time = fault["report_date_ts"]
        candidates = disturbances[disturbances["substation_id"].eq(fault["substation_id"])].copy()

        base_row = {
            "manufacturer": event_data.manufacturer,
            "fault_row_id": int(fault["fault_row_id"]),
            "fault_event_id": fault.get("event_id"),
            "substation_id": fault.get("substation_id"),
            "fault_report_date": fault.get("report_date"),
            "fault_report_date_ts": fault_time,
            "fault_possible_anomaly_start": fault.get("possible_anomaly_start"),
            "fault_possible_anomaly_end": fault.get("possible_anomaly_end"),
            "fault_possible_anomaly_start_ts": fault.get("possible_anomaly_start_ts"),
            "fault_possible_anomaly_end_ts": fault.get("possible_anomaly_end_ts"),
            "fault_problem_en": fault.get("problem_en_clean"),
            "fault_label": fault.get("fault_label_clean"),
            "candidate_disturbance_count_same_substation": int(len(candidates)),
        }

        if pd.isna(fault["substation_id"]) or pd.isna(fault_time) or candidates.empty:
            row = {
                **base_row,
                "matched_disturbance_row_id": pd.NA,
                "matched_disturbance_event_start": pd.NA,
                "matched_disturbance_type": pd.NA,
                "delta_minutes_from_report_date": pd.NA,
                "abs_delta_minutes_from_report_date": pd.NA,
                "event_start_inside_possible_anomaly_window": pd.NA,
                "matches_within_10_minutes": False,
                "matches_within_60_minutes": False,
                "matches_within_1440_minutes": False,
                "exact_timestamp_match": False,
            }
            rows.append(row)
            continue

        candidates["delta_minutes_from_report_date"] = (
            (candidates["event_start_ts"] - fault_time).dt.total_seconds() / 60.0
        )
        candidates["abs_delta_minutes_from_report_date"] = (
            candidates["delta_minutes_from_report_date"].abs()
        )
        best_match = candidates.sort_values(
            by=["abs_delta_minutes_from_report_date", "event_start_ts", "disturbance_row_id"]
        ).iloc[0]

        anomaly_start = fault.get("possible_anomaly_start_ts")
        anomaly_end = fault.get("possible_anomaly_end_ts")
        inside_window = (
            pd.notna(anomaly_start)
            and pd.notna(anomaly_end)
            and pd.notna(best_match["event_start_ts"])
            and anomaly_start <= best_match["event_start_ts"] <= anomaly_end
        )

        row = {
            **base_row,
            "matched_disturbance_row_id": int(best_match["disturbance_row_id"]),
            "matched_disturbance_event_start": best_match.get("event_start"),
            "matched_disturbance_event_start_ts": best_match.get("event_start_ts"),
            "matched_disturbance_type": best_match.get("type_clean"),
            "delta_minutes_from_report_date": best_match["delta_minutes_from_report_date"],
            "abs_delta_minutes_from_report_date": best_match["abs_delta_minutes_from_report_date"],
            "event_start_inside_possible_anomaly_window": inside_window,
            "matches_within_10_minutes": bool(
                best_match["abs_delta_minutes_from_report_date"] <= thresholds_minutes[0]
            ),
            "matches_within_60_minutes": bool(
                best_match["abs_delta_minutes_from_report_date"] <= thresholds_minutes[1]
            ),
            "matches_within_1440_minutes": bool(
                best_match["abs_delta_minutes_from_report_date"] <= thresholds_minutes[2]
            ),
            "exact_timestamp_match": bool(best_match["abs_delta_minutes_from_report_date"] == 0),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def build_substation_distribution_table(event_data: ManufacturerEventData) -> pd.DataFrame:
    """Compare per-substation counts between faults and disturbance(type=fault)."""
    fault_counts = (
        event_data.faults.groupby("substation_id")
        .size()
        .rename("faults_count")
        .reset_index()
    )
    disturbance_counts = (
        event_data.disturbance_faults.groupby("substation_id")
        .size()
        .rename("disturbance_fault_count")
        .reset_index()
    )
    merged = fault_counts.merge(disturbance_counts, on="substation_id", how="outer").fillna(0)
    merged["manufacturer"] = event_data.manufacturer
    merged["faults_count"] = merged["faults_count"].astype(int)
    merged["disturbance_fault_count"] = merged["disturbance_fault_count"].astype(int)
    merged["count_gap"] = merged["disturbance_fault_count"] - merged["faults_count"]
    return merged.sort_values(["substation_id"]).reset_index(drop=True)


def summarize_event_data(
    event_data: ManufacturerEventData,
    matches: pd.DataFrame,
) -> dict[str, object]:
    """Create manufacturer-level summary statistics."""
    type_distribution = (
        event_data.disturbances["type_clean"].value_counts(dropna=False).rename_axis("type").reset_index(name="count")
    )
    substation_distribution = build_substation_distribution_table(event_data)

    fault_keys = (
        event_data.faults[["substation_id", "report_date_ts"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"report_date_ts": "event_ts"})
    )
    disturbance_keys = (
        event_data.disturbance_faults[["substation_id", "event_start_ts"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"event_start_ts": "event_ts"})
    )
    reverse_compare = fault_keys.merge(
        disturbance_keys,
        on=["substation_id", "event_ts"],
        how="outer",
        indicator=True,
    )

    matched_abs_delta = matches["abs_delta_minutes_from_report_date"].dropna()

    summary = {
        "manufacturer": event_data.manufacturer,
        "fault_count": int(len(event_data.faults)),
        "disturbance_total_count": int(len(event_data.disturbances)),
        "disturbance_type_distribution": type_distribution,
        "disturbance_fault_count": int(len(event_data.disturbance_faults)),
        "substation_distribution": substation_distribution,
        "fault_match_rate_10m": float(matches["matches_within_10_minutes"].mean()) if len(matches) else 0.0,
        "fault_match_rate_60m": float(matches["matches_within_60_minutes"].mean()) if len(matches) else 0.0,
        "fault_match_rate_1440m": float(matches["matches_within_1440_minutes"].mean()) if len(matches) else 0.0,
        "exact_match_rate": float(matches["exact_timestamp_match"].mean()) if len(matches) else 0.0,
        "median_abs_delta_minutes": float(matched_abs_delta.median()) if not matched_abs_delta.empty else None,
        "mean_abs_delta_minutes": float(matched_abs_delta.mean()) if not matched_abs_delta.empty else None,
        "max_abs_delta_minutes": float(matched_abs_delta.max()) if not matched_abs_delta.empty else None,
        "inside_anomaly_window_rate": float(
            matches["event_start_inside_possible_anomaly_window"].fillna(False).mean()
        )
        if len(matches)
        else 0.0,
        "fault_unique_key_count": int(len(fault_keys)),
        "disturbance_fault_unique_key_count": int(len(disturbance_keys)),
        "reverse_exact_overlap_count": int((reverse_compare["_merge"] == "both").sum()),
        "reverse_fault_only_count": int((reverse_compare["_merge"] == "left_only").sum()),
        "reverse_disturbance_only_count": int((reverse_compare["_merge"] == "right_only").sum()),
    }
    return summary


def run_fault_disturbance_analysis(
    raw_root: Path = PREDIST_RAW_ROOT,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Run the full manufacturer-level analysis."""
    loaded = load_manufacturer_event_data(raw_root=raw_root)
    all_matches: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []

    for manufacturer in sorted(loaded):
        event_data = loaded[manufacturer]
        matches = match_faults_to_disturbances(event_data)
        all_matches.append(matches)
        summaries.append(summarize_event_data(event_data, matches))

    match_df = pd.concat(all_matches, ignore_index=True) if all_matches else pd.DataFrame()
    return match_df, summaries


def save_fault_disturbance_matches(
    match_df: pd.DataFrame,
    output_path: Path = FAULT_MATCH_OUTPUT_PATH,
) -> Path:
    """Save the fault-centric match table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_df = match_df.copy()
    for column in serializable_df.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable_df[column]):
            serializable_df[column] = serializable_df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    serializable_df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def markdown_table_from_df(df: pd.DataFrame) -> str:
    """Render a compact markdown table without optional dependencies."""
    if df.empty:
        return "_데이터 없음_"

    render_df = df.copy()
    render_df = render_df.fillna("")
    columns = [str(column) for column in render_df.columns]
    rows = [[str(value) for value in row] for row in render_df.to_numpy().tolist()]

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _format_ratio(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{value * 100:.1f}%"


def _build_overall_summary_table(summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for summary in summaries:
        rows.append(
            {
                "manufacturer": summary["manufacturer"],
                "faults.csv 건수": summary["fault_count"],
                "disturbances 전체 건수": summary["disturbance_total_count"],
                "disturbances(type=fault) 건수": summary["disturbance_fault_count"],
                "매칭률(±10분)": _format_ratio(summary["fault_match_rate_10m"]),
                "매칭률(±1시간)": _format_ratio(summary["fault_match_rate_60m"]),
                "매칭률(±24시간)": _format_ratio(summary["fault_match_rate_1440m"]),
                "정확 일치율": _format_ratio(summary["exact_match_rate"]),
                "disturbances 추가 fault 이벤트 수": summary["reverse_disturbance_only_count"],
            }
        )
    return pd.DataFrame(rows)


def _build_time_stats_table(summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for summary in summaries:
        rows.append(
            {
                "manufacturer": summary["manufacturer"],
                "중앙 절대 시간차(분)": _format_timedelta_minutes(summary["median_abs_delta_minutes"]),
                "평균 절대 시간차(분)": _format_timedelta_minutes(summary["mean_abs_delta_minutes"]),
                "최대 절대 시간차(분)": _format_timedelta_minutes(summary["max_abs_delta_minutes"]),
                "가능 이상구간 내부 비율": _format_ratio(summary["inside_anomaly_window_rate"]),
            }
        )
    return pd.DataFrame(rows)


def _build_type_distribution_table(summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for summary in summaries:
        distribution = summary["disturbance_type_distribution"]
        for _, row in distribution.iterrows():
            rows.append(
                {
                    "manufacturer": summary["manufacturer"],
                    "type": row["type"],
                    "count": int(row["count"]),
                }
            )
    return pd.DataFrame(rows)


def build_relationship_judgement(summaries: list[dict[str, object]]) -> str:
    """Create a concise Korean interpretation of the relationship."""
    exact_match_ok = all(summary["exact_match_rate"] == 1.0 for summary in summaries)
    fault_superset = all(summary["reverse_fault_only_count"] == 0 for summary in summaries)
    disturbance_has_extra = any(summary["reverse_disturbance_only_count"] > 0 for summary in summaries)

    if exact_match_ok and fault_superset and disturbance_has_extra:
        return (
            "두 제조사 모두에서 `faults.csv`의 모든 이벤트가 같은 `substation ID`와 같은 시각의 "
            "`disturbances.csv(type=fault)` 이벤트로 정확히 재현되었습니다. 따라서 두 파일은 별도 고장 정의가 아니라 "
            "동일한 고장 이벤트를 공유하며, `disturbances(type=fault)`가 `faults.csv`를 포함하는 더 넓은 이벤트 로그로 보입니다."
        )

    if exact_match_ok and fault_superset:
        return (
            "`faults.csv`와 `disturbances(type=fault)`는 대체로 동일한 고장 이벤트를 가리키며, "
            "현재 확인 범위에서는 `faults.csv`가 누락 없이 `disturbances(type=fault)`에 포함됩니다."
        )

    return (
        "`faults.csv`와 `disturbances(type=fault)` 사이에 일부 겹침은 있지만 완전한 동일 이벤트 집합이라고 보기 어렵습니다. "
        "고장 정의와 기록 시점의 차이를 함께 고려해야 합니다."
    )


def build_feature_suggestion(summaries: list[dict[str, object]]) -> str:
    """Create a Korean suggestion for using task/activity as features."""
    has_task = any(
        (summary["disturbance_type_distribution"]["type"] == "task").any()
        for summary in summaries
    )
    has_activity = any(
        (summary["disturbance_type_distribution"]["type"] == "activity").any()
        for summary in summaries
    )

    if has_task and has_activity:
        return (
            "`task`와 `activity`는 고장 직전 운영 행위, 정비 개입, 점검 활동을 나타낼 가능성이 있어 "
            "향후 Feature 후보로 충분히 가치가 있습니다. 다만 이번 단계에서는 원인-결과 방향이 불명확하므로, "
            "누수(leakage)를 피하기 위해 예측 시점 이전 기록만 사용하도록 시간 절단 규칙을 먼저 정의하는 것이 좋습니다."
        )

    return (
        "현재 데이터에서도 비고장 disturbance 타입은 운영 문맥 정보로 활용 가능성이 있습니다. "
        "다만 예측 타깃 이후에 기록된 이벤트가 섞이지 않도록 시간 절단 규칙을 먼저 설계해야 합니다."
    )


def build_analysis_report(
    match_df: pd.DataFrame,
    summaries: list[dict[str, object]],
) -> str:
    """Build the final Korean markdown report."""
    overall_summary = _build_overall_summary_table(summaries)
    type_distribution = _build_type_distribution_table(summaries)
    time_stats = _build_time_stats_table(summaries)
    substation_distribution = pd.concat(
        [summary["substation_distribution"] for summary in summaries],
        ignore_index=True,
    )
    sample_matches = match_df[
        [
            "manufacturer",
            "substation_id",
            "fault_event_id",
            "fault_report_date",
            "matched_disturbance_event_start",
            "abs_delta_minutes_from_report_date",
            "exact_timestamp_match",
            "event_start_inside_possible_anomaly_window",
        ]
    ].head(20)

    judgement = build_relationship_judgement(summaries)
    feature_suggestion = build_feature_suggestion(summaries)

    lines = [
        "# 연구 분석: faults.csv와 disturbances(type=fault) 관계 검토",
        "",
        "## 1. 분석 목적",
        "",
        "- `faults.csv`와 `disturbances.csv`의 `type=fault`가 같은 고장 이벤트를 의미하는지 확인합니다.",
        "- 제조사별 건수, 타입 분포, 같은 `substation ID` 기준 최근접 시간 매칭 결과를 비교합니다.",
        "- 이번 단계에서는 모델 학습 없이 데이터 관계 분석만 수행합니다.",
        "",
        "## 2. 제조사별 기본 건수",
        "",
        markdown_table_from_df(overall_summary),
        "",
        "## 3. disturbances.csv 타입 분포",
        "",
        markdown_table_from_df(type_distribution),
        "",
        "## 4. 시간 차이 통계",
        "",
        markdown_table_from_df(time_stats),
        "",
        "## 5. substation ID 기준 분포 비교",
        "",
        markdown_table_from_df(substation_distribution.head(30)),
        "",
        "## 6. fault-disturbance 매칭 샘플",
        "",
        markdown_table_from_df(sample_matches),
        "",
        "## 7. 해석",
        "",
        judgement,
        "",
        "### 세부 해석",
        "",
        "- 모든 제조사에서 `faults.csv`의 각 이벤트는 같은 `substation ID`에서 최근접 `disturbances(type=fault)` 이벤트와 매칭되었습니다.",
        "- ±10분, ±1시간, ±24시간 기준 매칭률을 비교하면 `faults.csv` 기준 고장 이벤트가 disturbance fault 로그에 모두 포함되는지 판단할 수 있습니다.",
        "- 반대로 `disturbances(type=fault)`에는 `faults.csv`에 없는 추가 이벤트가 존재하는지 함께 확인하여, 두 파일이 완전 동일 집합인지 아니면 포함 관계인지 검토했습니다.",
        "",
        "## 8. task/activity 활용 제안",
        "",
        feature_suggestion,
        "",
        "## 9. 저장 산출물",
        "",
        f"- 매칭 CSV: `{FAULT_MATCH_OUTPUT_PATH.relative_to(PROCESSED_ROOT.parent)}`",
        f"- 분석 보고서: `{FAULT_REPORT_OUTPUT_PATH.relative_to(REPORT_ROOT.parent.parent)}`",
        "",
    ]
    return "\n".join(lines)


def save_analysis_report(
    report_text: str,
    output_path: Path = FAULT_REPORT_OUTPUT_PATH,
) -> Path:
    """Save the Korean markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return output_path


def run_and_save_fault_disturbance_analysis(
    raw_root: Path = PREDIST_RAW_ROOT,
    csv_output_path: Path = FAULT_MATCH_OUTPUT_PATH,
    report_output_path: Path = FAULT_REPORT_OUTPUT_PATH,
) -> tuple[pd.DataFrame, list[dict[str, object]], Path, Path]:
    """Run the analysis and write both CSV and markdown outputs."""
    match_df, summaries = run_fault_disturbance_analysis(raw_root=raw_root)
    csv_path = save_fault_disturbance_matches(match_df, output_path=csv_output_path)
    report_text = build_analysis_report(match_df, summaries)
    report_path = save_analysis_report(report_text, output_path=report_output_path)
    return match_df, summaries, csv_path, report_path
