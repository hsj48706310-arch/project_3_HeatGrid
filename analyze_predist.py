from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("data/predist_dataset")

KOREAN_MAP = {
    "outdoor_temperature": "외기 온도",
    "p_dhw_control_valve_position": "1차측 급탕 제어밸브 개도율",
    "p_dhw_return_temperature": "1차측 급탕 환수 온도",
    "p_dhw_return_temperature_setpoint": "1차측 급탕 환수 온도 설정값",
    "p_hc1_control_valve_position_setpoint": "1차측 난방회로1 제어밸브 개도 설정값",
    "p_hc1_return_temperature": "1차측 난방회로1 환수 온도",
    "p_hc1_return_temperature_setpoint": "1차측 난방회로1 환수 온도 설정값",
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
    "s_hc1.1_control_unit_mode": "난방 하위회로1.1 제어기 모드",
    "s_hc1.1_control_valve_position": "난방 하위회로1.1 제어밸브 개도율",
    "s_hc1.1_heating_pump_status": "난방 하위회로1.1 펌프 상태",
    "s_hc1.1_return_temperature": "난방 하위회로1.1 환수 온도",
    "s_hc1.1_return_temperature_setpoint": "난방 하위회로1.1 환수 온도 설정값",
    "s_hc1.1_room_temperature_setpoint": "난방 하위회로1.1 실내 온도 설정값",
    "s_hc1.1_supply_temperature": "난방 하위회로1.1 공급 온도",
    "s_hc1.1_supply_temperature_setpoint": "난방 하위회로1.1 공급 온도 설정값",
    "s_hc1.2_control_unit_mode": "난방 하위회로1.2 제어기 모드",
    "s_hc1.2_control_valve_position": "난방 하위회로1.2 제어밸브 개도율",
    "s_hc1.2_dhw_control unit_mode": "난방 하위회로1.2 급탕 제어기 모드",
    "s_hc1.2_heating_pump_status": "난방 하위회로1.2 펌프 상태",
    "s_hc1.2_return_temperature": "난방 하위회로1.2 환수 온도",
    "s_hc1.2_return_temperature_setpoint": "난방 하위회로1.2 환수 온도 설정값",
    "s_hc1.2_room_temperature_setpoint": "난방 하위회로1.2 실내 온도 설정값",
    "s_hc1.2_supply_temperature": "난방 하위회로1.2 공급 온도",
    "s_hc1.2_supply_temperature_setpoint": "난방 하위회로1.2 공급 온도 설정값",
    "s_hc1.3_control_unit_mode": "난방 하위회로1.3 제어기 모드",
    "s_hc1.3_control_valve_position": "난방 하위회로1.3 제어밸브 개도율",
    "s_hc1.3_heating_pump_status": "난방 하위회로1.3 펌프 상태",
    "s_hc1.3_return_temperature": "난방 하위회로1.3 환수 온도",
    "s_hc1.3_room_temperature_setpoint": "난방 하위회로1.3 실내 온도 설정값",
    "s_hc1.3_supply_temperature": "난방 하위회로1.3 공급 온도",
    "s_hc1.3_supply_temperature_setpoint": "난방 하위회로1.3 공급 온도 설정값",
    "s_hc1_control_unit_mode": "난방회로1 제어기 모드",
    "s_hc1_heating_pump_status_setpoint": "난방회로1 펌프 상태 설정값",
    "s_hc1_room_temperature_setpoint": "난방회로1 실내 온도 설정값",
    "s_hc1_supply_temperature": "난방회로1 공급 온도",
    "s_hc1_supply_temperature_setpoint": "난방회로1 공급 온도 설정값",
}


def load_feature_desc(manufacturer_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(manufacturer_dir / "feature_descriptions.csv", sep=";")
    if "description" not in df.columns:
        df["description"] = df["column"].map(KOREAN_MAP).fillna("")
    return df


def scan_operational_columns(op_dir: Path) -> dict[str, list[str]]:
    columns_by_file: dict[str, list[str]] = {}
    for csv_path in sorted(op_dir.glob("substation_*.csv")):
        header = pd.read_csv(csv_path, nrows=0, sep=";")
        columns_by_file[csv_path.stem] = header.columns.tolist()
    return columns_by_file


def summarize_faults(manufacturer_dir: Path) -> dict:
    faults = pd.read_csv(manufacturer_dir / "faults.csv", sep=";")
    disturbances = pd.read_csv(manufacturer_dir / "disturbances.csv", sep=";")
    normal_events = pd.read_csv(manufacturer_dir / "normal_events.csv", sep=";")
    cfg = pd.read_csv(manufacturer_dir / "configuration_types.csv", sep=";")

    return {
        "fault_columns": faults.columns.tolist(),
        "disturbance_columns": disturbances.columns.tolist(),
        "normal_event_columns": normal_events.columns.tolist(),
        "configuration_columns": cfg.columns.tolist(),
        "fault_labels": sorted(faults["Fault label"].dropna().astype(str).unique().tolist()),
        "problem_types": sorted(faults["Problem EN"].dropna().astype(str).unique().tolist()),
        "fault_counts": faults["Fault label"].fillna("missing").value_counts().to_dict(),
        "fault_by_substation": faults.groupby("substation ID").size().sort_values(ascending=False).head(10).to_dict(),
    }


def compute_fault_windows(manufacturer_dir: Path, max_events_per_label: int = 5) -> dict:
    faults = pd.read_csv(
        manufacturer_dir / "faults.csv",
        sep=";",
        parse_dates=["Report date", "Possible anomaly start", "Possible anomaly end"],
    )
    feature_desc = load_feature_desc(manufacturer_dir)
    available_numeric = {
        row["column"]
        for _, row in feature_desc.iterrows()
        if row["column"] not in {"s_dhw_3-way_valve_status", "s_dhw_control_unit_mode", "s_hc1_control_unit_mode",
                                 "s_hc1.1_control_unit_mode", "s_hc1.2_control_unit_mode",
                                 "s_hc1.2_dhw_control unit_mode", "s_hc1.3_control_unit_mode",
                                 "s_hc1.1_heating_pump_status", "s_hc1.2_heating_pump_status",
                                 "s_hc1.3_heating_pump_status", "s_hc1_heating_pump_status_setpoint"}
    }
    feature_candidates = [
        "outdoor_temperature",
        "p_net_supply_temperature",
        "p_net_return_temperature",
        "p_net_meter_flow",
        "p_net_meter_heat_power",
        "s_hc1_supply_temperature",
        "s_hc1_supply_temperature_setpoint",
        "p_hc1_return_temperature",
        "p_hc1_return_temperature_setpoint",
        "s_dhw_supply_temperature",
        "s_dhw_supply_temperature_setpoint",
        "s_dhw_upper_storage_temperature",
        "s_dhw_lower_storage_temperature",
        "p_dhw_return_temperature",
        "p_dhw_control_valve_position",
        "p_hc1_control_valve_position_setpoint",
    ]
    feature_candidates = [c for c in feature_candidates if c in available_numeric]

    label_summaries: dict[str, dict[str, float]] = {}

    for label, label_df in faults.groupby("Fault label"):
        picked = label_df.dropna(subset=["Possible anomaly start"]).head(max_events_per_label)
        records = []
        for _, event in picked.iterrows():
            substation_id = int(event["substation ID"])
            csv_path = manufacturer_dir / "operational_data" / f"substation_{substation_id}.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path, sep=";", parse_dates=["timestamp"])
            cols = [c for c in feature_candidates if c in df.columns]
            if not cols:
                continue
            start = event["Possible anomaly start"]
            end = event["Possible anomaly end"]
            report = event["Report date"]
            if pd.isna(start):
                start = report - pd.Timedelta(days=1)
            if pd.isna(end):
                end = report + pd.Timedelta(hours=4)
            fault_window = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)][cols]
            baseline = df[
                (df["timestamp"] >= start - pd.Timedelta(days=14)) & (df["timestamp"] < start)
            ][cols]
            if fault_window.empty or baseline.empty:
                continue
            fault_mean = fault_window.mean(numeric_only=True)
            baseline_mean = baseline.mean(numeric_only=True)
            delta = (fault_mean - baseline_mean).to_dict()
            records.append(delta)
        if records:
            label_summaries[str(label)] = pd.DataFrame(records).mean().dropna().to_dict()
    return label_summaries


def correlation_snapshot(manufacturer_dir: Path, sample_per_file: int = 3000) -> dict:
    samples = []
    for csv_path in sorted((manufacturer_dir / "operational_data").glob("substation_*.csv")):
        df = pd.read_csv(csv_path, sep=";")
        if len(df) > sample_per_file:
            step = max(len(df) // sample_per_file, 1)
            df = df.iloc[::step].head(sample_per_file)
        samples.append(df)
    full = pd.concat(samples, ignore_index=True, sort=False)

    numeric = full.select_dtypes(include=[np.number]).copy()
    numeric = numeric.dropna(axis=1, thresh=int(len(numeric) * 0.3))
    corr = numeric.corr(numeric_only=True)

    strongest = []
    cols = corr.columns.tolist()
    for i, left in enumerate(cols):
        for right in cols[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value):
                strongest.append((left, right, float(value)))
    strongest.sort(key=lambda x: abs(x[2]), reverse=True)
    return {
        "numeric_columns": numeric.columns.tolist(),
        "top_correlations": strongest[:25],
    }


def main() -> None:
    output = {}
    for manufacturer_dir in sorted(ROOT.glob("manufacturer *")):
        name = manufacturer_dir.name
        output[name] = {
            "feature_descriptions": load_feature_desc(manufacturer_dir).to_dict(orient="records"),
            "operational_columns": scan_operational_columns(manufacturer_dir / "operational_data"),
            "fault_summary": summarize_faults(manufacturer_dir),
            "fault_window_summary": compute_fault_windows(manufacturer_dir),
            "correlation_snapshot": correlation_snapshot(manufacturer_dir),
        }
    out_path = Path("predist_analysis_summary.json")
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(str(out_path.resolve()))


if __name__ == "__main__":
    main()
