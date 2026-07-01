"""Build expanded training datasets for Research 05."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import INTERIM_ROOT, PROCESSED_ROOT, REPORT_ROOT
from src.research_events import markdown_table_from_df
from src.training_dataset import (
    build_operational_file_index,
    build_training_feature_dataset,
    create_read_ranges,
    find_overlapping_label_intervals,
    merge_read_ranges,
    preprocess_operational_ranges,
    select_all_overlapping_intervals,
    summarize_training_dataset,
)


BASELINE_INTERVAL_PATH = INTERIM_ROOT / "label_intervals.csv"
EXTENDED_INTERVAL_PATH = INTERIM_ROOT / "research_extended_label_intervals.csv"
MVP_DATASET_PATH = PROCESSED_ROOT / "training_dataset_expanded.csv"
OUTPUT_OVERLAP_INCLUDED_PATH = PROCESSED_ROOT / "research_training_dataset_overlap_included.csv"
OUTPUT_OVERLAP_EXCLUDED_PATH = PROCESSED_ROOT / "research_training_dataset_overlap_excluded.csv"
OUTPUT_REPORT_PATH = REPORT_ROOT / "research_expanded_training_dataset.md"
SOURCE_POLICY = "Research 05 expanded training dataset policy"


@dataclass(frozen=True)
class DatasetBuildResult:
    """Expanded dataset build artifacts for one version."""

    version_name: str
    combined_label_intervals: pd.DataFrame
    extension_overlapping_intervals: pd.DataFrame
    extension_selected_intervals: pd.DataFrame
    read_ranges: pd.DataFrame
    merged_read_ranges: pd.DataFrame
    operational_df: pd.DataFrame
    window_df: pd.DataFrame
    extension_feature_df: pd.DataFrame
    feature_df: pd.DataFrame
    summary: dict[str, pd.DataFrame | int]


@dataclass(frozen=True)
class Research05Artifacts:
    """Combined Research 05 outputs."""

    baseline_intervals: pd.DataFrame
    extended_intervals_all: pd.DataFrame
    extended_intervals_non_overlap: pd.DataFrame
    mvp_dataset: pd.DataFrame
    version_a: DatasetBuildResult
    version_b: DatasetBuildResult
    comparison_summary: pd.DataFrame
    overlap_difference_summary: pd.DataFrame


def load_intervals(file_path: Path) -> pd.DataFrame:
    """Load interval CSV and normalize datetime columns."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in [
        "interval_start",
        "interval_end",
        "report_timestamp",
        "previous_event_ts",
        "next_event_ts",
    ]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    if "substation_id" in df.columns:
        df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def load_mvp_dataset(file_path: Path = MVP_DATASET_PATH) -> pd.DataFrame:
    """Load the MVP training dataset used for comparison."""
    return pd.read_csv(file_path, low_memory=False)


def prepare_baseline_intervals(file_path: Path = BASELINE_INTERVAL_PATH) -> pd.DataFrame:
    """Attach provenance metadata to baseline MVP intervals."""
    baseline = load_intervals(file_path).copy()
    baseline["source_label_origin"] = "mvp_label"
    baseline["source_event_type"] = baseline.get("source_file", pd.Series(index=baseline.index)).fillna(
        "mvp_label_interval"
    )
    baseline["quality_grade"] = baseline.get("quality_grade", pd.Series(index=baseline.index)).fillna("MVP")
    baseline["overlap_flag"] = False
    baseline["nearby_event_count"] = pd.NA
    baseline["extended_event_id"] = pd.NA
    baseline["source_policy"] = SOURCE_POLICY
    return baseline


def prepare_extended_intervals(
    file_path: Path = EXTENDED_INTERVAL_PATH,
    include_overlap: bool = True,
) -> pd.DataFrame:
    """Prepare Research 04 extended intervals for training dataset generation."""
    extended = load_intervals(file_path).copy()
    extended = extended[extended["quality_grade"].eq("A")].copy()
    if not include_overlap:
        extended = extended[~extended["overlap_flag"].fillna(False)].copy()

    extended["event_id"] = extended["extended_event_id"]
    extended["source_label_origin"] = "additional_fault"
    extended["source_policy"] = SOURCE_POLICY
    return extended.reset_index(drop=True)


def combine_intervals(baseline: pd.DataFrame, extended: pd.DataFrame) -> pd.DataFrame:
    """Combine baseline and extended intervals into one aligned schema."""
    all_columns = sorted(set(baseline.columns).union(extended.columns))
    combined = pd.concat(
        [baseline.reindex(columns=all_columns), extended.reindex(columns=all_columns)],
        ignore_index=True,
        sort=False,
    )
    return combined.sort_values(
        ["manufacturer", "substation_id", "interval_start", "interval_type"]
    ).reset_index(drop=True)


def create_interval_metadata_lookup(selected_intervals: pd.DataFrame) -> pd.DataFrame:
    """Build metadata lookup keyed by event_id for post-window annotation."""
    if selected_intervals.empty:
        return pd.DataFrame(
            columns=[
                "lookup_event_id",
                "source_label_origin",
                "source_event_type",
                "quality_grade",
                "overlap_flag",
                "nearby_event_count",
                "extended_event_id",
            ]
        )

    metadata = (
        selected_intervals[
            [
                "event_id",
                "source_label_origin",
                "source_event_type",
                "quality_grade",
                "overlap_flag",
                "nearby_event_count",
                "extended_event_id",
            ]
        ]
        .dropna(subset=["event_id"])
        .copy()
    )
    metadata["lookup_event_id"] = metadata["event_id"].astype(str)
    metadata = metadata.drop_duplicates(subset=["lookup_event_id"], keep="first")
    return metadata.drop(columns=["event_id"]).reset_index(drop=True)


def attach_dataset_metadata(
    feature_df: pd.DataFrame,
    interval_lookup: pd.DataFrame,
    default_source_origin: str = "mvp_label",
    default_source_event_type: str = "mvp_label_interval",
    default_quality_grade: str = "MVP",
) -> pd.DataFrame:
    """Attach source/origin metadata to training dataset rows."""
    if feature_df.empty:
        return feature_df.copy()

    result = feature_df.copy()
    result["matched_event_id_str"] = result["matched_event_id"].astype("string")

    if not interval_lookup.empty:
        result = result.merge(
            interval_lookup,
            left_on="matched_event_id_str",
            right_on="lookup_event_id",
            how="left",
        )
    else:
        result["source_label_origin"] = pd.NA
        result["source_event_type"] = pd.NA
        result["quality_grade"] = pd.NA
        result["overlap_flag"] = pd.NA
        result["nearby_event_count"] = pd.NA
        result["extended_event_id"] = pd.NA
        result["lookup_event_id"] = pd.NA

    result["source_label_origin"] = result["source_label_origin"].fillna(default_source_origin)
    result["source_event_type"] = result["source_event_type"].fillna(default_source_event_type)
    result["quality_grade"] = result["quality_grade"].fillna(default_quality_grade)
    result["overlap_flag"] = result["overlap_flag"].fillna(False)
    result["source_dataset_version"] = result["source_label_origin"].map(
        {
            "mvp_label": "mvp",
            "additional_fault": "research_extension",
        }
    ).fillna("mvp")
    return result.drop(columns=["lookup_event_id"], errors="ignore")


def create_window_key(df: pd.DataFrame) -> pd.Series:
    """Create a stable deduplication key for training windows."""
    return (
        df["manufacturer"].astype(str)
        + "|"
        + df["substation_id"].astype(str)
        + "|"
        + pd.to_datetime(df["window_start"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        + "|"
        + pd.to_datetime(df["window_end"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    )


def combine_with_mvp_dataset(
    mvp_dataset: pd.DataFrame,
    extension_feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """Replace overlapping MVP windows with extension-aware windows and append new windows."""
    base = mvp_dataset.copy()
    if extension_feature_df.empty:
        base["source_label_origin"] = "mvp_label"
        base["source_event_type"] = "mvp_label_interval"
        base["quality_grade"] = "MVP"
        base["overlap_flag"] = False
        base["nearby_event_count"] = pd.NA
        base["extended_event_id"] = pd.NA
        base["source_dataset_version"] = "mvp"
        return base

    extension = extension_feature_df.copy()

    base["source_label_origin"] = "mvp_label"
    base["source_event_type"] = "mvp_label_interval"
    base["quality_grade"] = "MVP"
    base["overlap_flag"] = False
    base["nearby_event_count"] = pd.NA
    base["extended_event_id"] = pd.NA
    base["source_dataset_version"] = "mvp"

    base["window_key"] = create_window_key(base)
    extension["window_key"] = create_window_key(extension)

    extension_keys = set(extension["window_key"])
    preserved_base = base[~base["window_key"].isin(extension_keys)].copy()
    combined = pd.concat([preserved_base, extension], ignore_index=True, sort=False)
    combined = combined.drop(columns=["window_key", "matched_event_id_str"], errors="ignore")
    combined = combined.sort_values(["manufacturer", "substation_id", "window_start"]).reset_index(drop=True)
    return combined


def build_single_dataset(
    version_name: str,
    mvp_dataset: pd.DataFrame,
    baseline_intervals: pd.DataFrame,
    extended_intervals: pd.DataFrame,
    operational_index: pd.DataFrame,
) -> DatasetBuildResult:
    """Build an expanded dataset by reprocessing only extension-centered ranges."""
    combined_label_intervals = combine_intervals(baseline_intervals, extended_intervals)
    extension_overlapping = find_overlapping_label_intervals(extended_intervals, operational_index)
    extension_selected = select_all_overlapping_intervals(extension_overlapping)
    read_ranges = create_read_ranges(extension_selected)
    merged_read_ranges = merge_read_ranges(read_ranges)
    operational_df = preprocess_operational_ranges(merged_read_ranges)
    extension_feature_df = pd.DataFrame()
    window_df = pd.DataFrame()
    if not operational_df.empty:
        extension_feature_df, window_df, _ = build_training_feature_dataset(
            operational_df,
            combined_label_intervals,
        )

    interval_lookup = create_interval_metadata_lookup(extension_selected)
    extension_feature_df = attach_dataset_metadata(
        extension_feature_df,
        interval_lookup,
        default_source_origin="additional_fault",
        default_source_event_type="additional_fault",
        default_quality_grade="A",
    )
    feature_df = combine_with_mvp_dataset(mvp_dataset, extension_feature_df)
    summary = summarize_training_dataset(feature_df)

    return DatasetBuildResult(
        version_name=version_name,
        combined_label_intervals=combined_label_intervals,
        extension_overlapping_intervals=extension_overlapping,
        extension_selected_intervals=extension_selected,
        read_ranges=read_ranges,
        merged_read_ranges=merged_read_ranges,
        operational_df=operational_df,
        window_df=window_df,
        extension_feature_df=extension_feature_df,
        feature_df=feature_df,
        summary=summary,
    )


def label_distribution(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Create stable label distribution table."""
    return (
        feature_df.groupby("window_label")
        .size()
        .reset_index(name="row_count")
        .sort_values(["row_count", "window_label"], ascending=[False, True])
        .reset_index(drop=True)
    )


def manufacturer_label_distribution(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Create manufacturer-level label distribution."""
    return (
        feature_df.groupby(["manufacturer", "window_label"])
        .size()
        .reset_index(name="row_count")
        .sort_values(["manufacturer", "row_count", "window_label"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def top_substations(feature_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Return top substations by row count."""
    return (
        feature_df.groupby(["manufacturer", "substation_id"])
        .size()
        .reset_index(name="row_count")
        .sort_values(["row_count", "manufacturer", "substation_id"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )


def source_distribution(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize row counts by source origin and label."""
    return (
        feature_df.groupby(["source_label_origin", "window_label"])
        .size()
        .reset_index(name="row_count")
        .sort_values(["source_label_origin", "row_count", "window_label"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def compare_with_mvp(
    mvp_dataset: pd.DataFrame,
    version_a: DatasetBuildResult,
    version_b: DatasetBuildResult,
) -> pd.DataFrame:
    """Build compact comparison table against MVP dataset."""
    mvp_rows = int(len(mvp_dataset))
    version_rows = {
        "MVP": mvp_rows,
        "Version A": int(len(version_a.feature_df)),
        "Version B": int(len(version_b.feature_df)),
    }

    rows = []
    for version_name, row_count in version_rows.items():
        increase = row_count - mvp_rows
        increase_ratio = (increase / mvp_rows * 100.0) if mvp_rows else 0.0
        rows.append(
            {
                "dataset_version": version_name,
                "row_count": row_count,
                "increase_vs_mvp": increase,
                "increase_ratio_vs_mvp_pct": round(increase_ratio, 2),
            }
        )
    return pd.DataFrame(rows)


def summarize_overlap_difference(
    version_a: DatasetBuildResult,
    version_b: DatasetBuildResult,
) -> pd.DataFrame:
    """Summarize the effect of removing overlap-flagged extension intervals."""
    labels = sorted(set(version_a.feature_df["window_label"]).union(version_b.feature_df["window_label"]))
    rows = []
    for label in labels:
        count_a = int((version_a.feature_df["window_label"] == label).sum())
        count_b = int((version_b.feature_df["window_label"] == label).sum())
        rows.append(
            {
                "window_label": label,
                "version_a_count": count_a,
                "version_b_count": count_b,
                "difference_a_minus_b": count_a - count_b,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["difference_a_minus_b", "window_label"],
        ascending=[False, True],
    ).reset_index(drop=True)


def save_dataset(feature_df: pd.DataFrame, output_path: Path) -> Path:
    """Save generated training dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def build_report_text(artifacts: Research05Artifacts) -> str:
    """Create Korean markdown report."""
    comparison = artifacts.comparison_summary.set_index("dataset_version")
    version_a_rows = int(comparison.loc["Version A", "row_count"])
    version_b_rows = int(comparison.loc["Version B", "row_count"])
    version_a_growth = float(comparison.loc["Version A", "increase_ratio_vs_mvp_pct"])
    version_b_growth = float(comparison.loc["Version B", "increase_ratio_vs_mvp_pct"])

    version_a_uncertain = int((artifacts.version_a.feature_df["window_label"] == "uncertain").sum())
    version_a_unlabeled = int((artifacts.version_a.feature_df["window_label"] == "unlabeled").sum())
    version_b_uncertain = int((artifacts.version_b.feature_df["window_label"] == "uncertain").sum())
    version_b_unlabeled = int((artifacts.version_b.feature_df["window_label"] == "unlabeled").sum())

    overlap_event_count = int(
        artifacts.extended_intervals_all[["extended_event_id", "overlap_flag"]]
        .drop_duplicates()["overlap_flag"]
        .fillna(False)
        .sum()
    )
    non_overlap_event_count = int(
        artifacts.extended_intervals_non_overlap["extended_event_id"].nunique()
    )

    lines = [
        "# Research 05 Expanded Training Dataset",
        "",
        "## 개요",
        "",
        "Research 04에서 생성한 Grade A additional fault 기반 확장 interval을 기존 MVP label interval과 결합해,",
        "학습 가능한 확장 training dataset 두 가지 버전을 생성했습니다.",
        "",
        f"- Version A: overlap 포함, 총 {version_a_rows:,} rows",
        f"- Version B: overlap 제외, 총 {version_b_rows:,} rows",
        f"- MVP 대비 증가율: Version A {version_a_growth:.2f}%, Version B {version_b_growth:.2f}%",
        "",
        "## Dataset 규모 비교",
        "",
        markdown_table_from_df(artifacts.comparison_summary),
        "",
        "## Version A label 분포",
        "",
        markdown_table_from_df(label_distribution(artifacts.version_a.feature_df)),
        "",
        "## Version B label 분포",
        "",
        markdown_table_from_df(label_distribution(artifacts.version_b.feature_df)),
        "",
        "## Version A manufacturer별 label 분포",
        "",
        markdown_table_from_df(manufacturer_label_distribution(artifacts.version_a.feature_df)),
        "",
        "## Version B manufacturer별 label 분포",
        "",
        markdown_table_from_df(manufacturer_label_distribution(artifacts.version_b.feature_df)),
        "",
        "## Source 구분",
        "",
        "Version A",
        "",
        markdown_table_from_df(source_distribution(artifacts.version_a.feature_df)),
        "",
        "Version B",
        "",
        markdown_table_from_df(source_distribution(artifacts.version_b.feature_df)),
        "",
        "## Substation별 row 수 상위 20개",
        "",
        "Version A",
        "",
        markdown_table_from_df(top_substations(artifacts.version_a.feature_df)),
        "",
        "Version B",
        "",
        markdown_table_from_df(top_substations(artifacts.version_b.feature_df)),
        "",
        "## overlap 포함/제외 차이",
        "",
        f"- Research 04 Grade A 이벤트 중 overlap 후보는 {overlap_event_count}건이었고, overlap 제외 버전에는 {non_overlap_event_count}건만 반영했습니다.",
        f"- uncertain / unlabeled 수: Version A {version_a_uncertain:,} / {version_a_unlabeled:,}, Version B {version_b_uncertain:,} / {version_b_unlabeled:,}",
        "",
        markdown_table_from_df(artifacts.overlap_difference_summary),
        "",
        "## 판단",
        "",
        "Version A와 Version B 모두 기존 MVP와 동일한 window size, stride, feature engineering 정책을 유지한 상태로 생성되었습니다.",
        "따라서 Research 06에서 LightGBM 재학습 비교 실험으로 바로 연결할 수 있습니다.",
        "다만 overlap 후보 이벤트는 인접 fault 간 상호영향 가능성이 있으므로, 1차 재학습은 Version B를 기본 비교셋으로 두고,",
        "Version A는 민감도 비교용 보조 실험셋으로 병행하는 것이 더 안전합니다.",
    ]
    return "\n".join(lines).strip() + "\n"


def run_research_05() -> Research05Artifacts:
    """Build both Research 05 dataset versions."""
    baseline_intervals = prepare_baseline_intervals()
    extended_intervals_all = prepare_extended_intervals(include_overlap=True)
    extended_intervals_non_overlap = prepare_extended_intervals(include_overlap=False)
    mvp_dataset = load_mvp_dataset()

    operational_index = build_operational_file_index()
    version_a = build_single_dataset(
        version_name="Version A",
        mvp_dataset=mvp_dataset,
        baseline_intervals=baseline_intervals,
        extended_intervals=extended_intervals_all,
        operational_index=operational_index,
    )
    version_b = build_single_dataset(
        version_name="Version B",
        mvp_dataset=mvp_dataset,
        baseline_intervals=baseline_intervals,
        extended_intervals=extended_intervals_non_overlap,
        operational_index=operational_index,
    )

    comparison_summary = compare_with_mvp(mvp_dataset, version_a, version_b)
    overlap_difference_summary = summarize_overlap_difference(version_a, version_b)

    return Research05Artifacts(
        baseline_intervals=baseline_intervals,
        extended_intervals_all=extended_intervals_all,
        extended_intervals_non_overlap=extended_intervals_non_overlap,
        mvp_dataset=mvp_dataset,
        version_a=version_a,
        version_b=version_b,
        comparison_summary=comparison_summary,
        overlap_difference_summary=overlap_difference_summary,
    )


def run_and_save_research_05() -> tuple[Research05Artifacts, Path, Path, Path]:
    """Run Research 05 and save both datasets plus report."""
    artifacts = run_research_05()
    path_a = save_dataset(artifacts.version_a.feature_df, OUTPUT_OVERLAP_INCLUDED_PATH)
    path_b = save_dataset(artifacts.version_b.feature_df, OUTPUT_OVERLAP_EXCLUDED_PATH)

    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_PATH.write_text(build_report_text(artifacts), encoding="utf-8")
    return artifacts, path_a, path_b, OUTPUT_REPORT_PATH
