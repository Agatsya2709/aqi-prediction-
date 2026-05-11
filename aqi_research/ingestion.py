from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from .aqi_math import pm25_to_indian_aqi


def _read_aqi_file(csv_path: Path, city: str) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame["PM2.5"] = pd.to_numeric(frame["PM2.5"], errors="coerce")
    if "PM2.5 AQI" not in frame.columns:
        frame["PM2.5 AQI"] = frame["PM2.5"].apply(pm25_to_indian_aqi)
    else:
        frame["PM2.5 AQI"] = pd.to_numeric(frame["PM2.5 AQI"], errors="coerce")
    ts = pd.to_datetime(
        frame["Date"].astype(str) + " " + frame["Time"].astype(str), errors="coerce"
    )
    clean = pd.DataFrame(
        {
            "timestamp": ts.dt.tz_localize(None),
            "pm25": frame["PM2.5"],
            "aqi": frame["PM2.5 AQI"],
            "city": city,
        }
    )
    clean = clean.dropna(subset=["timestamp", "pm25", "aqi"]).reset_index(drop=True)
    return clean


def load_local_hourly_aqi(data_dir: Path, city: str = "Bangalore") -> pd.DataFrame:
    files = sorted(data_dir.glob("aqi*.csv"))
    if not files:
        raise FileNotFoundError(f"No AQI CSV files found in {data_dir}")
    frames = [_read_aqi_file(csv_path=f, city=city) for f in files]
    all_data = pd.concat(frames, ignore_index=True)
    all_data = all_data.sort_values("timestamp").drop_duplicates("timestamp")
    return all_data.reset_index(drop=True)


def fetch_open_meteo_hourly(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    hourly_fields: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Fetch hourly weather data from Open-Meteo.
    """
    fields = hourly_fields or (
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "precipitation",
    )
    params: Dict[str, str] = {
        "latitude": str(latitude),
        "longitude": str(longitude),
        "hourly": ",".join(fields),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(params)
    with urlopen(url, timeout=45) as response:
        payload = json.loads(response.read().decode("utf-8"))
    hourly = payload.get("hourly", {})
    if "time" not in hourly:
        return pd.DataFrame(columns=["timestamp"])
    result = pd.DataFrame(hourly)
    result["timestamp"] = pd.to_datetime(result["time"], errors="coerce")
    result = result.drop(columns=["time"], errors="ignore")
    return result


def add_weather_features(
    aqi_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    if weather_df.empty:
        return aqi_df
    merged = pd.merge(aqi_df, weather_df, on="timestamp", how="left")
    return merged.sort_values("timestamp").reset_index(drop=True)


def date_range_from_frame(df: pd.DataFrame) -> tuple[str, str]:
    min_ts: datetime = pd.to_datetime(df["timestamp"].min()).to_pydatetime()
    max_ts: datetime = pd.to_datetime(df["timestamp"].max()).to_pydatetime()
    return min_ts.strftime("%Y-%m-%d"), max_ts.strftime("%Y-%m-%d")
