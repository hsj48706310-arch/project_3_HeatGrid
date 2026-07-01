"""시간 기준 및 event-aware Train/Validation/Test split 유틸리티."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_SPLIT_LABELS = [
    "fault",
    "pre_fault",
    "normal_candidate",
    "disturbance_marker",
]


def load_training_dataset(file_path: Path) -> pd.DataFrame:
    """Training Dataset을 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["window_start", "window_end", "first_timestamp", "last_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    if "substation_id" in df.columns:
        df["substation_id"] = pd.to_numeric(df["substation_id"], errors="coerce").astype("Int64")
    return df


def separate_split_candidates(
    df: pd.DataFrame,
    split_labels: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """학습 split 대상, uncertain, unlabeled 데이터를 분리합니다."""
    target_labels = split_labels or DEFAULT_SPLIT_LABELS
    uncertain_df = df[df["window_label"] == "uncertain"].copy()
    unlabeled_df = df[df["window_label"] == "unlabeled"].copy()
    split_df = df[df["window_label"].isin(target_labels)].copy()
    return split_df, uncertain_df, unlabeled_df


def time_ordered_split(
    df: pd.DataFrame,
    time_col: str = "window_start",
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
) -> dict[str, pd.DataFrame]:
    """window_start 기준 시간 순서 Train/Validation/Test split을 수행합니다."""
    sorted_df = df.sort_values(time_col).reset_index(drop=True)
    row_count = len(sorted_df)
    train_end = int(row_count * train_ratio)
    validation_end = int(row_count * (train_ratio + validation_ratio))

    splits = {
        "train": sorted_df.iloc[:train_end].copy(),
        "validation": sorted_df.iloc[train_end:validation_end].copy(),
        "test": sorted_df.iloc[validation_end:].copy(),
    }
    return _attach_split_names(splits)


def build_event_key(
    df: pd.DataFrame,
    event_col: str = "matched_event_id",
    source_event_col: str = "source_label_id",
) -> pd.Series:
    """이벤트 누수 방지를 위한 source_label_id를 생성합니다.

    source_label_id가 이미 있으면 우선 사용하고, 없으면 matched_event_id 자체를
    기준으로 묶습니다. 이벤트 ID가 없는 행은 window_id 기반 고유 키를 부여합니다.
    """
    if source_event_col in df.columns:
        existing_key = _clean_string_series(df[source_event_col])
    else:
        existing_key = pd.Series("", index=df.index, dtype="string")

    if event_col in df.columns:
        event_id = _clean_string_series(df[event_col])
    else:
        event_id = pd.Series("", index=df.index, dtype="string")

    window_id = _clean_string_series(df.get("window_id", pd.Series(df.index.astype(str), index=df.index)))

    generated_key = "event:" + event_id
    generated_key = generated_key.where(event_id.ne(""), "window:" + window_id)
    return existing_key.where(existing_key.ne(""), generated_key)


def add_source_label_id(
    df: pd.DataFrame,
    event_col: str = "matched_event_id",
    source_event_col: str = "source_label_id",
) -> pd.DataFrame:
    """source_label_id 컬럼을 추가하거나 비어 있는 값을 보완합니다."""
    result = df.copy()
    result[source_event_col] = build_event_key(result, event_col=event_col, source_event_col=source_event_col)
    return result


def event_aware_time_split(
    df: pd.DataFrame,
    time_col: str = "window_start",
    event_col: str = "source_label_id",
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
) -> dict[str, pd.DataFrame]:
    """동일 이벤트가 여러 split에 들어가지 않도록 시간 순서 기반 split을 수행합니다."""
    if df.empty:
        return _attach_split_names({"train": df.copy(), "validation": df.copy(), "test": df.copy()})
    if event_col not in df.columns:
        raise ValueError(f"event-aware split에는 `{event_col}` 컬럼이 필요합니다.")

    grouped = (
        df.groupby(event_col, dropna=False)
        .agg(
            event_start=(time_col, "min"),
            event_end=(time_col, "max"),
            row_count=(time_col, "size"),
        )
        .reset_index()
        .sort_values(["event_start", "event_end", event_col])
        .reset_index(drop=True)
    )

    total_rows = int(grouped["row_count"].sum())
    train_target = total_rows * train_ratio
    validation_target = total_rows * (train_ratio + validation_ratio)

    grouped["cumulative_rows"] = grouped["row_count"].cumsum()
    grouped["split"] = "test"
    grouped.loc[grouped["cumulative_rows"] <= train_target, "split"] = "train"
    grouped.loc[
        (grouped["cumulative_rows"] > train_target)
        & (grouped["cumulative_rows"] <= validation_target),
        "split",
    ] = "validation"

    # 경계 이벤트가 커서 한 split이 비는 상황을 줄이기 위한 최소 보정입니다.
    grouped = _ensure_non_empty_event_splits(grouped)

    split_lookup = grouped.set_index(event_col)["split"]
    split_df = df.copy()
    split_df["split"] = split_df[event_col].map(split_lookup)

    splits = {
        split_name: split_df[split_df["split"] == split_name].sort_values(time_col).reset_index(drop=True)
        for split_name in ["train", "validation", "test"]
    }
    return _attach_split_names(splits)


def summarize_split_counts(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """split별 행 수와 시간 범위를 요약합니다."""
    rows = []
    for split_name, split_df in splits.items():
        rows.append(
            {
                "split": split_name,
                "row_count": len(split_df),
                "start": split_df["window_start"].min() if "window_start" in split_df.columns else pd.NaT,
                "end": split_df["window_start"].max() if "window_start" in split_df.columns else pd.NaT,
            }
        )
    return pd.DataFrame(rows)


def summarize_label_distribution(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """split별 label 분포를 요약합니다."""
    frames = []
    for split_name, split_df in splits.items():
        frame = split_df.groupby("window_label").size().reset_index(name="count")
        frame.insert(0, "split", split_name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def summarize_manufacturer_distribution(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """split별 제조사 분포를 요약합니다."""
    frames = []
    for split_name, split_df in splits.items():
        frame = split_df.groupby("manufacturer").size().reset_index(name="count")
        frame.insert(0, "split", split_name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def summarize_substation_distribution(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """split별 제조사/설비 분포를 요약합니다."""
    frames = []
    for split_name, split_df in splits.items():
        frame = split_df.groupby(["manufacturer", "substation_id"]).size().reset_index(name="count")
        frame.insert(0, "split", split_name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def summarize_event_distribution(
    splits: dict[str, pd.DataFrame],
    event_col: str = "source_label_id",
) -> pd.DataFrame:
    """split별 이벤트 수와 이벤트당 윈도우 수 범위를 요약합니다."""
    rows = []
    for split_name, split_df in splits.items():
        if split_df.empty or event_col not in split_df.columns:
            rows.append(
                {
                    "split": split_name,
                    "event_count": 0,
                    "min_windows_per_event": 0,
                    "median_windows_per_event": 0,
                    "max_windows_per_event": 0,
                }
            )
            continue
        counts = split_df.groupby(event_col).size()
        rows.append(
            {
                "split": split_name,
                "event_count": int(counts.size),
                "min_windows_per_event": int(counts.min()),
                "median_windows_per_event": float(counts.median()),
                "max_windows_per_event": int(counts.max()),
            }
        )
    return pd.DataFrame(rows)


def event_ids_by_split(
    splits: dict[str, pd.DataFrame],
    event_col: str = "matched_event_id",
) -> dict[str, set[str]]:
    """split별 event_id 집합을 반환합니다."""
    result = {}
    for split_name, split_df in splits.items():
        if event_col not in split_df.columns:
            result[split_name] = set()
            continue
        event_ids = _clean_string_series(split_df[event_col]).loc[lambda series: series.ne("")]
        result[split_name] = set(event_ids)
    return result


def detect_event_leakage(
    splits: dict[str, pd.DataFrame],
    event_col: str = "matched_event_id",
) -> pd.DataFrame:
    """같은 event_id가 여러 split에 동시에 들어가는지 확인합니다."""
    event_sets = event_ids_by_split(splits, event_col=event_col)
    rows = []
    split_names = list(event_sets)

    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = sorted(event_sets[left] & event_sets[right])
            rows.append(
                {
                    "split_pair": f"{left}-{right}",
                    "leaked_event_count": len(overlap),
                    "leaked_event_ids": ", ".join(overlap[:30]),
                }
            )
    return pd.DataFrame(rows)


def save_splits(
    splits: dict[str, pd.DataFrame],
    output_root: Path,
    file_names: dict[str, str] | None = None,
) -> dict[str, Path]:
    """split 결과를 CSV로 저장합니다."""
    output_root.mkdir(parents=True, exist_ok=True)
    default_file_names = {
        "train": "train_dataset.csv",
        "validation": "validation_dataset.csv",
        "test": "test_dataset.csv",
    }
    target_file_names = file_names or default_file_names
    paths = {}
    for split_name, split_df in splits.items():
        output_path = output_root / target_file_names[split_name]
        split_df.to_csv(output_path, index=False, encoding="utf-8")
        paths[split_name] = output_path
    return paths


def _clean_string_series(series: pd.Series) -> pd.Series:
    """NaN, <NA>, 공백 문자열을 빈 문자열로 정규화합니다."""
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .replace({"<NA>": "", "nan": "", "NaN": "", "None": ""})
    )


def _attach_split_names(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """각 split DataFrame에 split 컬럼을 일관되게 부여합니다."""
    result = {}
    for split_name, split_df in splits.items():
        frame = split_df.copy()
        frame["split"] = split_name
        result[split_name] = frame
    return result


def _ensure_non_empty_event_splits(grouped: pd.DataFrame) -> pd.DataFrame:
    """이벤트 그룹 수가 충분할 때 비어 있는 split이 없도록 경계를 보정합니다."""
    if len(grouped) < 3:
        return grouped

    result = grouped.copy()
    for split_name in ["train", "validation", "test"]:
        if (result["split"] == split_name).any():
            continue
        if split_name == "train":
            result.loc[result.index[0], "split"] = "train"
        elif split_name == "validation":
            candidate_index = result.index[result["split"] == "test"]
            if len(candidate_index) > 1:
                result.loc[candidate_index[0], "split"] = "validation"
            else:
                train_index = result.index[result["split"] == "train"]
                if len(train_index) > 1:
                    result.loc[train_index[-1], "split"] = "validation"
        else:
            result.loc[result.index[-1], "split"] = "test"
    return result
