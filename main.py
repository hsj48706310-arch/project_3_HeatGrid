from __future__ import annotations

from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ZIP_PATH = DATA_DIR / "predist_dataset.zip"
EXTRACT_DIR = DATA_DIR / "predist_dataset"
OUTPUT_DIR = BASE_DIR / "outputs" / "predist"


FEATURE_KR_MAP = {
    "timestamp": "시각",
    "outdoor_temperature": "외기 온도",
    "p_dhw_control_valve_position": "1차측 급탕 제어밸브 개도율",
    "p_dhw_return_temperature": "1차측 급탕 환수 온도",
    "p_dhw_return_temperature_setpoint": "1차측 급탕 환수 온도 설정값",
    "p_hc1_control_valve_position_setpoint": "1차측 난방 제어밸브 개도 설정값",
    "p_hc1_return_temperature": "1차측 난방 환수 온도",
    "p_hc1_return_temperature_setpoint": "1차측 난방 환수 온도 설정값",
    "p_net_meter_energy": "열량계 누적 에너지",
    "p_net_meter_flow": "열량계 유량",
    "p_net_meter_heat_power": "열량계 열출력",
    "p_net_meter_volume": "열량계 누적 체적",
    "p_net_return_temperature": "1차측 네트워크 환수 온도",
    "p_net_supply_temperature": "1차측 네트워크 공급 온도",
    "s_dhw_3-way_valve_status": "급탕 3방 밸브 상태",
    "s_dhw_control_unit_mode": "급탕 제어기 모드",
    "s_dhw_lower_storage_temperature": "급탕 하부 저장조 온도",
    "s_dhw_supply_temperature": "급탕 공급 온도",
    "s_dhw_supply_temperature_setpoint": "급탕 공급 온도 설정값",
    "s_dhw_upper_storage_temperature": "급탕 상부 저장조 온도",
    "s_dhw_upper_storage_temperature_setpoint": "급탕 상부 저장조 온도 설정값",
    "s_hc1.1_control_unit_mode": "난방 하위회로 1.1 제어기 모드",
    "s_hc1.1_control_valve_position": "난방 하위회로 1.1 제어밸브 개도율",
    "s_hc1.1_heating_pump_status": "난방 하위회로 1.1 펌프 상태",
    "s_hc1.1_return_temperature": "난방 하위회로 1.1 환수 온도",
    "s_hc1.1_return_temperature_setpoint": "난방 하위회로 1.1 환수 온도 설정값",
    "s_hc1.1_room_temperature_setpoint": "난방 하위회로 1.1 실내 설정 온도",
    "s_hc1.1_supply_temperature": "난방 하위회로 1.1 공급 온도",
    "s_hc1.1_supply_temperature_setpoint": "난방 하위회로 1.1 공급 온도 설정값",
    "s_hc1.2_control_unit_mode": "난방 하위회로 1.2 제어기 모드",
    "s_hc1.2_control_valve_position": "난방 하위회로 1.2 제어밸브 개도율",
    "s_hc1.2_dhw_control unit_mode": "난방 하위회로 1.2 급탕 제어기 모드",
    "s_hc1.2_heating_pump_status": "난방 하위회로 1.2 펌프 상태",
    "s_hc1.2_return_temperature": "난방 하위회로 1.2 환수 온도",
    "s_hc1.2_return_temperature_setpoint": "난방 하위회로 1.2 환수 온도 설정값",
    "s_hc1.2_room_temperature_setpoint": "난방 하위회로 1.2 실내 설정 온도",
    "s_hc1.2_supply_temperature": "난방 하위회로 1.2 공급 온도",
    "s_hc1.2_supply_temperature_setpoint": "난방 하위회로 1.2 공급 온도 설정값",
    "s_hc1.3_control_unit_mode": "난방 하위회로 1.3 제어기 모드",
    "s_hc1.3_control_valve_position": "난방 하위회로 1.3 제어밸브 개도율",
    "s_hc1.3_heating_pump_status": "난방 하위회로 1.3 펌프 상태",
    "s_hc1.3_return_temperature": "난방 하위회로 1.3 환수 온도",
    "s_hc1.3_room_temperature_setpoint": "난방 하위회로 1.3 실내 설정 온도",
    "s_hc1.3_supply_temperature": "난방 하위회로 1.3 공급 온도",
    "s_hc1.3_supply_temperature_setpoint": "난방 하위회로 1.3 공급 온도 설정값",
    "s_hc1_control_unit_mode": "난방회로 1 제어기 모드",
    "s_hc1_heating_pump_status_setpoint": "난방회로 1 펌프 상태 설정값",
    "s_hc1_room_temperature_setpoint": "난방회로 1 실내 설정 온도",
    "s_hc1_supply_temperature": "난방회로 1 공급 온도",
    "s_hc1_supply_temperature_setpoint": "난방회로 1 공급 온도 설정값",
}


KEY_FEATURES = [
    "outdoor_temperature",
    "p_net_supply_temperature",
    "p_net_return_temperature",
    "p_net_meter_flow",
    "p_net_meter_heat_power",
    "p_hc1_return_temperature",
    "p_hc1_return_temperature_setpoint",
    "s_hc1_supply_temperature",
    "s_hc1_supply_temperature_setpoint",
    "s_dhw_supply_temperature",
    "s_dhw_supply_temperature_setpoint",
    "s_dhw_upper_storage_temperature",
    "s_dhw_lower_storage_temperature",
    "p_dhw_return_temperature",
    "p_dhw_control_valve_position",
]


def configure_korean_font() -> None:
    """플랫폼별 한글 폰트를 지정하고 마이너스 깨짐을 방지한다."""
    system = platform.system()
    if system == "Windows":
        plt.rcParams["font.family"] = "Malgun Gothic"
    elif system == "Darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    else:
        plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 140


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_feature_dictionary(manufacturer_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(manufacturer_dir / "feature_descriptions.csv", sep=";")
    if "description" not in df.columns:
        df["description"] = df["column"].map(FEATURE_KR_MAP)
    df["column_kr"] = df["column"].map(FEATURE_KR_MAP).fillna(df["description"].fillna(""))
    return df


def load_operational_sample(manufacturer_dir: Path, sample_rows_per_file: int = 2500) -> pd.DataFrame:
    sampled_frames: list[pd.DataFrame] = []
    for csv_path in sorted((manufacturer_dir / "operational_data").glob("substation_*.csv")):
        df = pd.read_csv(csv_path, sep=";", low_memory=False, parse_dates=["timestamp"])
        df["substation_id"] = int(csv_path.stem.split("_")[-1])
        if len(df) > sample_rows_per_file:
            step = max(len(df) // sample_rows_per_file, 1)
            df = df.iloc[::step].head(sample_rows_per_file)
        sampled_frames.append(df)
    return pd.concat(sampled_frames, ignore_index=True, sort=False)


def event_window_features(
    manufacturer_dir: Path,
    event_file: str,
    label_column: str,
    event_start_col: str,
    event_end_col: str,
    normal_label: str | None = None,
) -> pd.DataFrame:
    """이벤트 구간 평균과 직전 14일 기준 편차를 계산해 비교용 데이터셋을 만든다."""
    events = pd.read_csv(
        manufacturer_dir / event_file,
        sep=";",
        low_memory=False,
        parse_dates=[event_start_col, event_end_col],
    )
    rows: list[dict] = []
    for _, event in events.iterrows():
        substation_id = int(event["substation ID"])
        csv_path = manufacturer_dir / "operational_data" / f"substation_{substation_id}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, sep=";", low_memory=False, parse_dates=["timestamp"])
        available = [col for col in KEY_FEATURES if col in df.columns]
        if not available:
            continue
        start = event[event_start_col]
        end = event[event_end_col]
        if pd.isna(start) or pd.isna(end):
            continue
        event_window = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
        baseline = df[(df["timestamp"] >= start - pd.Timedelta(days=14)) & (df["timestamp"] < start)]
        if event_window.empty or baseline.empty:
            continue
        event_mean = event_window[available].apply(pd.to_numeric, errors="coerce").mean()
        baseline_mean = baseline[available].apply(pd.to_numeric, errors="coerce").mean()
        row = {
            "label": normal_label if normal_label is not None else event[label_column],
            "substation_id": substation_id,
            "window_start": start,
            "window_end": end,
        }
        for col in available:
            row[col] = event_mean[col]
            row[f"{col}_delta"] = event_mean[col] - baseline_mean[col]
        rows.append(row)
    return pd.DataFrame(rows)


def save_column_inventory() -> None:
    records: list[dict] = []
    for manufacturer_dir in sorted(EXTRACT_DIR.glob("manufacturer *")):
        feature_dict = load_feature_dictionary(manufacturer_dir).set_index("column")
        for csv_path in sorted((manufacturer_dir / "operational_data").glob("substation_*.csv")):
            header = pd.read_csv(csv_path, sep=";", nrows=0).columns.tolist()
            for order, column in enumerate(header, start=1):
                row = {
                    "manufacturer": manufacturer_dir.name,
                    "file_name": csv_path.name,
                    "column_order": order,
                    "column_en": column,
                    "column_kr": FEATURE_KR_MAP.get(column, feature_dict["column_kr"].get(column, "")),
                }
                records.append(row)
    pd.DataFrame(records).to_csv(OUTPUT_DIR / "operational_column_inventory.csv", index=False, encoding="utf-8-sig")


def save_fault_summary() -> None:
    summary_frames: list[pd.DataFrame] = []
    for manufacturer_dir in sorted(EXTRACT_DIR.glob("manufacturer *")):
        faults = pd.read_csv(manufacturer_dir / "faults.csv", sep=";", low_memory=False)
        grouped = (
            faults.groupby(["Fault label", "Problem EN"])
            .size()
            .reset_index(name="count")
            .sort_values(["count", "Fault label"], ascending=[False, True])
        )
        grouped.insert(0, "manufacturer", manufacturer_dir.name)
        summary_frames.append(grouped)
    pd.concat(summary_frames, ignore_index=True).to_csv(
        OUTPUT_DIR / "fault_label_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def save_heatmap(manufacturer_dir: Path) -> None:
    sample = load_operational_sample(manufacturer_dir)
    numeric = sample.select_dtypes(include=[np.number]).drop(columns=["substation_id"], errors="ignore")
    numeric = numeric.dropna(axis=1, thresh=max(int(len(numeric) * 0.3), 1))
    corr = numeric.corr(numeric_only=True)
    renamed = corr.rename(index=FEATURE_KR_MAP, columns=FEATURE_KR_MAP)

    plt.figure(figsize=(13, 11))
    sns.heatmap(renamed, cmap="coolwarm", center=0, linewidths=0.2, square=True)
    plt.title(f"{manufacturer_dir.name} 전체 수치형 컬럼 상관관계 히트맵")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{manufacturer_dir.name.replace(' ', '_')}_correlation_heatmap.png")
    plt.close()

    corr.reset_index().rename(columns={"index": "feature"}).to_csv(
        OUTPUT_DIR / f"{manufacturer_dir.name.replace(' ', '_')}_correlation_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )


def save_fault_boxplots(manufacturer_dir: Path) -> None:
    fault_df = event_window_features(
        manufacturer_dir=manufacturer_dir,
        event_file="faults.csv",
        label_column="Fault label",
        event_start_col="Possible anomaly start",
        event_end_col="Possible anomaly end",
    )
    normal_df = event_window_features(
        manufacturer_dir=manufacturer_dir,
        event_file="normal_events.csv",
        label_column="substation ID",
        event_start_col="Event start",
        event_end_col="Event end",
        normal_label="정상",
    )
    plot_df = pd.concat([normal_df, fault_df], ignore_index=True, sort=False)
    if plot_df.empty:
        return

    # 표본 수가 너무 적은 라벨은 시각적 혼잡을 줄이기 위해 제외한다.
    label_counts = plot_df["label"].value_counts()
    keep_labels = label_counts[label_counts >= 2].index.tolist()
    plot_df = plot_df[plot_df["label"].isin(keep_labels)].copy()
    if plot_df.empty:
        return

    features_to_plot = [
        "p_net_meter_flow_delta",
        "p_net_meter_heat_power_delta",
        "s_hc1_supply_temperature_delta",
        "p_hc1_return_temperature_delta",
        "s_dhw_supply_temperature_delta",
    ]
    features_to_plot = [col for col in features_to_plot if col in plot_df.columns]
    if not features_to_plot:
        return

    melted = plot_df.melt(
        id_vars=["label", "substation_id"],
        value_vars=features_to_plot,
        var_name="feature",
        value_name="value",
    )
    melted["feature_kr"] = melted["feature"].str.replace("_delta", "", regex=False).map(FEATURE_KR_MAP)

    plt.figure(figsize=(15, 7))
    sns.boxplot(data=melted, x="feature_kr", y="value", hue="label", showfliers=False)
    plt.title(f"{manufacturer_dir.name} 정상/고장 유형별 주요 변수 변화량 박스플롯")
    plt.xlabel("주요 변수")
    plt.ylabel("이벤트 구간 평균 - 직전 14일 평균")
    plt.xticks(rotation=15)
    plt.legend(title="상태/고장 라벨", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{manufacturer_dir.name.replace(' ', '_')}_fault_boxplot.png")
    plt.close()


def save_fault_scatter(manufacturer_dir: Path) -> None:
    fault_df = event_window_features(
        manufacturer_dir=manufacturer_dir,
        event_file="faults.csv",
        label_column="Fault label",
        event_start_col="Possible anomaly start",
        event_end_col="Possible anomaly end",
    )
    if fault_df.empty:
        return
    needed = {"p_net_meter_flow_delta", "p_hc1_return_temperature_delta", "label"}
    if not needed.issubset(fault_df.columns):
        return

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=fault_df,
        x="p_net_meter_flow_delta",
        y="p_hc1_return_temperature_delta",
        hue="label",
        s=80,
    )
    plt.title(f"{manufacturer_dir.name} 고장 유형별 유량/환수온도 변화 산점도")
    plt.xlabel("열량계 유량 변화량")
    plt.ylabel("난방 환수 온도 변화량")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{manufacturer_dir.name.replace(' ', '_')}_fault_scatter.png")
    plt.close()


def main() -> None:
    configure_korean_font()
    ensure_output_dir()
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"압축 파일을 찾을 수 없습니다: {ZIP_PATH}")
    if not EXTRACT_DIR.exists():
        raise FileNotFoundError("먼저 zip 파일을 해제해 주세요. 현재 스크립트는 해제된 폴더를 기준으로 동작합니다.")

    save_column_inventory()
    save_fault_summary()
    for manufacturer_dir in sorted(EXTRACT_DIR.glob("manufacturer *")):
        save_heatmap(manufacturer_dir)
        save_fault_boxplots(manufacturer_dir)
        save_fault_scatter(manufacturer_dir)

    print(f"분석 결과가 저장되었습니다: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
