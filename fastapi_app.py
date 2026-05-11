from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from aqi_research.explainability import local_explanation_proxy, shap_local_explanation
from aqi_research.features import build_temporal_features
from aqi_research.ingestion import load_local_hourly_aqi
from aqi_research.live_sources import fetch_live_pm25
from aqi_research.modeling import ForecastResult, load_bundle, predict_with_interval

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = BASE_DIR / "artifacts" / "aqi_quantile_bundle.joblib"
DEFAULT_DATA_DIR = BASE_DIR / "Data" / "AQI"

app = FastAPI(title="Air Quality Research API", version="2.1")


class PredictRequest(BaseModel):
    pm25: Optional[float] = None
    aqi: Optional[float] = None
    timestamp: Optional[datetime] = None
    city: str = Field(default="Bengaluru")
    country: str = Field(default="IN")
    cpcb_station_id: Optional[str] = None


def _build_feature_row(history_df, payload: PredictRequest, feature_names):
    ts = payload.timestamp or datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    ts = pd.to_datetime(ts).tz_localize(None)
    new_row = {
        "timestamp": ts,
        "pm25": payload.pm25,
        "aqi": payload.aqi if payload.aqi is not None else payload.pm25,
        "city": payload.city,
    }
    stacked = history_df.copy()
    stacked.loc[len(stacked)] = new_row
    featured = build_temporal_features(stacked)
    latest = featured.iloc[[-1]].copy()
    for col in feature_names:
        if col not in latest.columns:
            latest[col] = 0.0
    return latest[feature_names]


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "artifact_exists": DEFAULT_ARTIFACT.exists(),
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict")
async def predict(req: PredictRequest):
    if not DEFAULT_ARTIFACT.exists():
        raise HTTPException(status_code=404, detail="Model artifact missing.")

    if req.pm25 is None:
        pm = await asyncio.to_thread(
            fetch_live_pm25,
            city=req.city,
            country=req.country,
            cpcb_station_id=req.cpcb_station_id,
        )
        if pm is None:
            raise HTTPException(status_code=400, detail="pm25 missing and live fetch failed")
        req.pm25 = float(pm)
    if req.aqi is None:
        req.aqi = req.pm25

    bundle = await asyncio.to_thread(load_bundle, DEFAULT_ARTIFACT)
    history = await asyncio.to_thread(load_local_hourly_aqi, DEFAULT_DATA_DIR, "Bangalore")
    row = _build_feature_row(history, req, bundle.feature_names)
    forecast: ForecastResult = await asyncio.to_thread(predict_with_interval, bundle, row)

    explain = []
    if bundle.background_samples is not None:
        try:
            explain = await asyncio.to_thread(
                shap_local_explanation,
                bundle.point_model,
                bundle.background_samples[bundle.feature_names],
                row[bundle.feature_names],
                6,
            )
        except Exception:
            explain = local_explanation_proxy(
                row=row,
                feature_names=bundle.feature_names,
                importances=bundle.point_model.feature_importances_,
                top_n=6,
            )

    return {
        "prediction": {
            "aqi": round(forecast.point, 2),
            "lower_95": round(forecast.lower, 2),
            "upper_95": round(forecast.upper, 2),
        },
        "features_used": len(bundle.feature_names),
        "explainability": {"top_signals": explain},
    }

