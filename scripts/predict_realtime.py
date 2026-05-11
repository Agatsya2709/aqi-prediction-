from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aqi_research.explainability import local_explanation_proxy, shap_local_explanation
from aqi_research.features import build_temporal_features
from aqi_research.ingestion import load_local_hourly_aqi
from aqi_research.live_sources import fetch_live_pm25
from aqi_research.modeling import load_bundle, predict_with_interval


def parse_args():
    parser = argparse.ArgumentParser(description="Run real-time style prediction.")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/aqi_quantile_bundle.joblib"))
    parser.add_argument("--data-dir", type=Path, default=Path("Data/AQI"))
    parser.add_argument("--pm25", type=float, default=None)
    parser.add_argument("--aqi", type=float, default=None)
    parser.add_argument("--city", type=str, default="Bengaluru")
    parser.add_argument("--country", type=str, default="IN")
    parser.add_argument("--cpcb-station-id", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    bundle = load_bundle(args.artifact)
    pm25_value = args.pm25
    if pm25_value is None:
        pm25_value = fetch_live_pm25(
            city=args.city,
            country=args.country,
            cpcb_station_id=args.cpcb_station_id,
        )
    if pm25_value is None:
        raise RuntimeError("No PM2.5 available from CLI input or live sources.")

    history = load_local_hourly_aqi(args.data_dir)
    last_ts = history["timestamp"].max()
    new_ts = last_ts + history["timestamp"].diff().median()
    history.loc[len(history)] = {
        "timestamp": new_ts,
        "pm25": pm25_value,
        "aqi": args.aqi if args.aqi is not None else pm25_value,
        "city": "Bangalore",
    }
    features = build_temporal_features(history)
    row = features.iloc[[-1]]
    x = row[bundle.feature_names]

    forecast = predict_with_interval(bundle, x)
    if bundle.background_samples is not None:
        explain = shap_local_explanation(
            model=bundle.point_model,
            background_df=bundle.background_samples[bundle.feature_names],
            row=x[bundle.feature_names],
            top_n=8,
        )
    else:
        explain = local_explanation_proxy(
            row=row,
            feature_names=bundle.feature_names,
            importances=bundle.point_model.feature_importances_,
            top_n=8,
        )

    output = {
        "prediction": {
            "aqi": forecast.point,
            "lower_95": forecast.lower,
            "upper_95": forecast.upper,
        },
        "top_feature_signals": explain,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
