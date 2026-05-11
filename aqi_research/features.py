from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd


DEFAULT_LAGS: Sequence[int] = (1, 3, 6, 12, 24, 48, 72)
DEFAULT_WINDOWS: Sequence[int] = (6, 24, 72, 168)


def build_temporal_features(
    df: pd.DataFrame,
    lag_hours: Iterable[int] = DEFAULT_LAGS,
    rolling_windows: Iterable[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    frame = df.copy().sort_values("timestamp").reset_index(drop=True)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["day_of_week"] = frame["timestamp"].dt.dayofweek
    frame["day_of_month"] = frame["timestamp"].dt.day
    frame["month"] = frame["timestamp"].dt.month
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)

    for lag in lag_hours:
        frame[f"pm25_lag_{lag}h"] = frame["pm25"].shift(lag)
        frame[f"aqi_lag_{lag}h"] = frame["aqi"].shift(lag)

    for win in rolling_windows:
        frame[f"pm25_roll_mean_{win}h"] = frame["pm25"].rolling(win).mean()
        frame[f"pm25_roll_std_{win}h"] = frame["pm25"].rolling(win).std()
        frame[f"aqi_roll_mean_{win}h"] = frame["aqi"].rolling(win).mean()

    weather_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "precipitation",
    ]
    for col in weather_cols:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame[col] = frame[col].interpolate(limit_direction="both")

    frame = frame.dropna().reset_index(drop=True)
    return frame

