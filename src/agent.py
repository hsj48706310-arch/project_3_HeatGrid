"""11 LLM Agent 입력/출력 구조 생성 유틸리티."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


HIGH_RISK_THRESHOLD = 0.8
MEDIUM_RISK_THRESHOLD = 0.5


def load_result_csv(file_path: Path) -> pd.DataFrame:
    """예측 결과 CSV를 로딩하고 시간 컬럼을 datetime으로 변환합니다."""
    df = pd.read_csv(file_path, low_memory=False)
    for column in ["window_start", "window_end", "first_timestamp", "last_timestamp"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def merge_model_results(
    lightgbm_df: pd.DataFrame,
    isolation_df: pd.DataFrame,
) -> pd.DataFrame:
    """LightGBM 결과와 Isolation Forest 결과를 window_id 기준으로 병합합니다."""
    isolation_columns = [
        "window_id",
        "anomaly_score",
        "is_anomaly",
    ]
    merged = lightgbm_df.merge(
        isolation_df[isolation_columns],
        on="window_id",
        how="left",
    )
    merged["is_anomaly"] = merged["is_anomaly"].fillna(0).astype(int)
    return merged


def assign_risk_level(row: pd.Series) -> str:
    """운영자용 HIGH/MEDIUM/LOW risk level을 부여합니다."""
    risk_probability = float(row.get("risk_probability", 0))
    pred_risk = int(row.get("pred_risk", 0))
    is_anomaly = int(row.get("is_anomaly", 0))

    if risk_probability >= HIGH_RISK_THRESHOLD or (pred_risk == 1 and is_anomaly == 1):
        return "HIGH"
    if risk_probability >= MEDIUM_RISK_THRESHOLD or pred_risk == 1:
        return "MEDIUM"
    return "LOW"


def add_risk_level(df: pd.DataFrame) -> pd.DataFrame:
    """risk_level 컬럼을 추가합니다."""
    result = df.copy()
    result["risk_level"] = result.apply(assign_risk_level, axis=1)
    return result


def load_lightgbm_feature_importance(
    model_path: Path,
    top_n: int = 20,
) -> pd.DataFrame:
    """LightGBM artifact에서 gain 기준 feature importance Top N을 추출합니다."""
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    importance = model.booster_.feature_importance(importance_type="gain")
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": importance,
        }
    )
    return importance_df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def extract_top_feature_context(
    row: pd.Series,
    top_feature_df: pd.DataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """윈도우별 주요 feature 후보와 해당 값을 구성합니다."""
    features = []
    for feature_row in top_feature_df.head(top_n).itertuples(index=False):
        feature_name = feature_row.feature
        value = row.get(feature_name)
        features.append(
            {
                "feature": feature_name,
                "value": None if pd.isna(value) else float(value),
                "importance": float(feature_row.importance),
            }
        )
    return features


def build_recommendation(row: pd.Series) -> str:
    """risk_level과 모델 신호에 따른 운영자 권장 조치를 생성합니다."""
    risk_level = row.get("risk_level", "LOW")
    is_anomaly = int(row.get("is_anomaly", 0))

    if risk_level == "HIGH":
        return "현장 점검, 센서 이상 여부 확인, 열교환/유량/온도 계통 상태 확인을 우선 권장합니다."
    if risk_level == "MEDIUM":
        if is_anomaly == 1:
            return "정상 패턴 이탈이 함께 감지되었으므로 관련 센서 추이를 확인하고 단기 모니터링을 강화합니다."
        return "위험 확률이 기준을 넘었으므로 동일 설비의 최근 온도/유량/열량 추이를 확인합니다."
    return "즉시 조치보다는 정기 모니터링을 유지하고, 동일 이벤트의 연속 위험 신호 발생 여부를 확인합니다."


def build_agent_message(row: pd.Series, top_features: list[dict[str, Any]]) -> str:
    """운영자에게 보여줄 한국어 agent message를 생성합니다."""
    feature_names = ", ".join(feature["feature"] for feature in top_features[:5])
    risk_probability = float(row.get("risk_probability", 0))
    is_anomaly = int(row.get("is_anomaly", 0))
    substation_id = row.get("substation_id", "unknown")
    risk_level = row.get("risk_level", "LOW")

    return (
        f"설비 {substation_id}에서 {risk_level} 수준의 고장 위험 신호가 감지되었습니다. "
        f"LightGBM 위험 확률은 {risk_probability:.3f}이며, "
        f"Isolation Forest 기준 정상 패턴 이탈 여부는 {is_anomaly}입니다. "
        f"주요 영향 변수 후보는 {feature_names}입니다. "
        f"{build_recommendation(row)}"
    )


def build_agent_record(
    row: pd.Series,
    top_feature_df: pd.DataFrame,
    model_name: str = "LightGBM",
    top_n: int = 5,
) -> dict[str, Any]:
    """LLM Agent에 전달할 단일 window record를 생성합니다."""
    top_features = extract_top_feature_context(row, top_feature_df, top_n=top_n)
    recommendation = build_recommendation(row)
    agent_message = build_agent_message(row, top_features)

    return {
        "agent_input": {
            "window_id": row.get("window_id"),
            "source_label_id": row.get("source_label_id"),
            "matched_event_id": row.get("matched_event_id"),
            "manufacturer": row.get("manufacturer"),
            "substation_id": _to_python_scalar(row.get("substation_id")),
            "window_start": _to_iso(row.get("window_start")),
            "window_end": _to_iso(row.get("window_end")),
            "model_name": model_name,
            "risk_probability": _to_float(row.get("risk_probability")),
            "selected_threshold": _to_float(row.get("selected_threshold")),
            "pred_risk": _to_int(row.get("pred_risk")),
            "anomaly_score": _to_float(row.get("anomaly_score")),
            "is_anomaly": _to_int(row.get("is_anomaly")),
            "risk_level": row.get("risk_level"),
            "top_features": top_features,
            "label_context": row.get("window_label"),
        },
        "agent_output": {
            "agent_message": agent_message,
            "recommendation": recommendation,
            "policy_note": "LLM Agent는 ML 모델 결과를 설명하고 요약할 뿐, 새로운 고장 예측을 생성하지 않습니다.",
        },
    }


def build_agent_outputs(
    merged_df: pd.DataFrame,
    top_feature_df: pd.DataFrame,
    sample_size: int = 30,
) -> list[dict[str, Any]]:
    """위험도가 높은 순서로 agent output sample을 생성합니다."""
    ordered_df = merged_df.sort_values(
        ["risk_level", "risk_probability", "is_anomaly"],
        ascending=[True, False, False],
    )
    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    ordered_df = ordered_df.assign(_risk_order=ordered_df["risk_level"].map(risk_order).fillna(3))
    ordered_df = ordered_df.sort_values(
        ["_risk_order", "risk_probability", "is_anomaly"],
        ascending=[True, False, False],
    )
    return [
        build_agent_record(row, top_feature_df)
        for _, row in ordered_df.head(sample_size).drop(columns=["_risk_order"]).iterrows()
    ]


def save_agent_outputs(agent_outputs: list[dict[str, Any]], output_path: Path) -> Path:
    """agent output sample을 JSON 파일로 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(agent_outputs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def summarize_risk_level(df: pd.DataFrame) -> pd.DataFrame:
    """risk_level 분포를 요약합니다."""
    return df.groupby("risk_level").size().reset_index(name="count").sort_values("risk_level")


def _to_iso(value: Any) -> str | None:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _to_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _to_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def _to_python_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value
