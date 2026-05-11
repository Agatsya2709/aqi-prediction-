from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ForecastResult:
    point: float
    lower: float
    upper: float


@dataclass
class ModelBundle:
    model_name: str
    feature_names: List[str]
    point_model: GradientBoostingRegressor
    lower_model: GradientBoostingRegressor
    upper_model: GradientBoostingRegressor
    metrics: Dict[str, float]
    trained_at_utc: str
    background_samples: Optional[pd.DataFrame] = None


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.clip(np.abs(y_true), 1e-6, None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.clip(np.abs(y_true) + np.abs(y_pred), 1e-6, None)
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom) * 100)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": _mape(y_true, y_pred),
        "smape": _smape(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _select_feature_columns(df: pd.DataFrame) -> List[str]:
    excluded = {"timestamp", "city", "aqi"}
    return [col for col in df.columns if col not in excluded]


def _time_split(df: pd.DataFrame, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def train_quantile_bundle(
    df: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Tuple[ModelBundle, pd.DataFrame]:
    sorted_df = df.sort_values("timestamp").reset_index(drop=True)
    feature_names = feature_names or _select_feature_columns(sorted_df)
    train_df, test_df = _time_split(sorted_df, test_ratio=0.2)

    x_train = train_df[feature_names]
    y_train = train_df["aqi"].astype(float).to_numpy()
    x_test = test_df[feature_names]
    y_test = test_df["aqi"].astype(float).to_numpy()

    point_model = GradientBoostingRegressor(
        random_state=42,
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        loss="squared_error",
    )
    lower_model = GradientBoostingRegressor(
        random_state=42,
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        loss="quantile",
        alpha=0.05,
    )
    upper_model = GradientBoostingRegressor(
        random_state=42,
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        loss="quantile",
        alpha=0.95,
    )

    point_model.fit(x_train, y_train)
    lower_model.fit(x_train, y_train)
    upper_model.fit(x_train, y_train)

    pred_point = point_model.predict(x_test)
    pred_lower = lower_model.predict(x_test)
    pred_upper = upper_model.predict(x_test)

    baseline_col = "aqi_lag_1h" if "aqi_lag_1h" in x_test.columns else feature_names[0]
    pred_baseline = x_test[baseline_col].astype(float).to_numpy()
    model_metrics = _metrics(y_test, pred_point)
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, pred_baseline)))
    model_metrics["baseline_rmse"] = float(baseline_rmse)
    model_metrics["skill_score_vs_persistence"] = float(
        1.0 - (model_metrics["rmse"] / baseline_rmse if baseline_rmse else 0.0)
    )
    interval_coverage = np.mean((y_test >= pred_lower) & (y_test <= pred_upper))
    model_metrics["interval_95_coverage"] = float(interval_coverage)

    bundle = ModelBundle(
        model_name="GradientBoostingQuantile",
        feature_names=feature_names,
        point_model=point_model,
        lower_model=lower_model,
        upper_model=upper_model,
        metrics=model_metrics,
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        background_samples=x_train.head(256).copy(),
    )

    eval_df = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"].values,
            "y_true": y_test,
            "y_pred": pred_point,
            "y_pred_lower": pred_lower,
            "y_pred_upper": pred_upper,
        }
    )
    return bundle, eval_df


def save_bundle(bundle: ModelBundle, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)


def load_bundle(path: Path) -> ModelBundle:
    return joblib.load(path)


def predict_with_interval(bundle: ModelBundle, features: pd.DataFrame) -> ForecastResult:
    point = float(bundle.point_model.predict(features)[0])
    lower = float(bundle.lower_model.predict(features)[0])
    upper = float(bundle.upper_model.predict(features)[0])
    if lower > upper:
        lower, upper = upper, lower
    return ForecastResult(point=point, lower=lower, upper=upper)
