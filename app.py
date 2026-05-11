from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request
import pandas as pd

from aqi_research.features import build_temporal_features
from aqi_research.ingestion import load_local_hourly_aqi
from aqi_research.live_sources import fetch_live_pm25
from aqi_research.explainability import shap_local_explanation, local_explanation_proxy
from aqi_research.modeling import (
    ForecastResult,
    load_bundle,
    predict_with_interval,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = BASE_DIR / "artifacts" / "aqi_quantile_bundle.joblib"
DEFAULT_DATA_DIR = BASE_DIR / "Data" / "AQI"

app = Flask(__name__)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_history_frame():
    history = load_local_hourly_aqi(DEFAULT_DATA_DIR, city="Bangalore")
    return history.sort_values("timestamp").reset_index(drop=True)


def _build_prediction_frame(history_df, incoming: Dict[str, Any], feature_names):
    timestamp = incoming.get("timestamp")
    if timestamp:
        ts = datetime.fromisoformat(str(timestamp))
    else:
        ts = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    ts = pd.to_datetime(ts).tz_localize(None)
    pm25 = float(incoming.get("pm25"))
    aqi = float(incoming.get("aqi", pm25))
    new_row = {
        "timestamp": ts,
        "pm25": pm25,
        "aqi": aqi,
        "city": incoming.get("city", "Bangalore"),
    }
    stacked = history_df.copy()
    stacked.loc[len(stacked)] = new_row
    features = build_temporal_features(stacked)
    latest = features.iloc[[-1]].copy()
    for feature in feature_names:
        if feature not in latest.columns:
            latest[feature] = 0.0
    return latest[feature_names]


@app.get("/health")
def health():
    exists = DEFAULT_ARTIFACT.exists()
    return jsonify(
        {
            "status": "ok",
            "time_utc": _utcnow_iso(),
            "artifact_exists": exists,
            "artifact_path": str(DEFAULT_ARTIFACT),
        }
    )


@app.get("/")
def home():
    return jsonify(
        {
            "name": "Air Quality Research API",
            "version": "2.0",
            "time_utc": _utcnow_iso(),
            "endpoints": {
                "health": "GET /health",
                "predict": "POST /predict",
            },
            "predict_payload_example": {
                "timestamp": "2026-05-10T10:00:00+00:00",
                "pm25": 122.5,
                "aqi": 170.0,
                "city": "Bangalore",
            },
        }
    )


@app.post("/predict")
def predict():
    if not DEFAULT_ARTIFACT.exists():
        return (
            jsonify(
                {
                    "error": "Model artifact not found.",
                    "hint": "Run scripts/train_research_model.py first.",
                    "artifact_path": str(DEFAULT_ARTIFACT),
                }
            ),
            404,
        )
    payload = request.get_json(silent=True) or {}
    if "pm25" not in payload:
        pm25_live = fetch_live_pm25(
            city=payload.get("city", "Bengaluru"),
            country=payload.get("country", "IN"),
            cpcb_station_id=payload.get("cpcb_station_id"),
        )
        if pm25_live is None:
            return (
                jsonify(
                    {
                        "error": "Missing required key: pm25 and live fetch failed",
                        "payload_received": payload,
                    }
                ),
                400,
            )
        payload["pm25"] = float(pm25_live)
        payload["aqi"] = float(payload.get("aqi", pm25_live))
    bundle = load_bundle(DEFAULT_ARTIFACT)
    history = _load_history_frame()
    feature_row = _build_prediction_frame(history, payload, bundle.feature_names)
    forecast: ForecastResult = predict_with_interval(bundle, feature_row)
    shap_signals = []
    if bundle.background_samples is not None:
        try:
            shap_signals = shap_local_explanation(
                model=bundle.point_model,
                background_df=bundle.background_samples[bundle.feature_names],
                row=feature_row[bundle.feature_names],
                top_n=6,
            )
        except Exception:
            shap_signals = local_explanation_proxy(
                row=feature_row,
                feature_names=bundle.feature_names,
                importances=bundle.point_model.feature_importances_,
                top_n=6,
            )
    return jsonify(
        {
            "prediction": {
                "aqi": round(forecast.point, 2),
                "lower_95": round(forecast.lower, 2),
                "upper_95": round(forecast.upper, 2),
            },
            "model": {
                "name": bundle.model_name,
                "trained_at_utc": bundle.trained_at_utc,
                "feature_count": len(bundle.feature_names),
            },
            "explainability": {"top_signals": shap_signals},
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
