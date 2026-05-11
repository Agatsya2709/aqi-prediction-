from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aqi_research.explainability import global_feature_importance
from aqi_research.features import build_temporal_features
from aqi_research.ingestion import (
    add_weather_features,
    date_range_from_frame,
    fetch_open_meteo_hourly,
    load_local_hourly_aqi,
)
from aqi_research.modeling import save_bundle, train_quantile_bundle


def parse_args():
    parser = argparse.ArgumentParser(description="Train the upgraded AQI model.")
    parser.add_argument("--data-dir", type=Path, default=Path("Data/AQI"))
    parser.add_argument("--city", type=str, default="Bangalore")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--with-weather", action="store_true")
    parser.add_argument("--lat", type=float, default=12.9716)
    parser.add_argument("--lon", type=float, default=77.5946)
    return parser.parse_args()


def main():
    args = parse_args()
    raw = load_local_hourly_aqi(args.data_dir, city=args.city)

    dataset = raw
    if args.with_weather:
        start_date, end_date = date_range_from_frame(raw)
        weather = fetch_open_meteo_hourly(
            latitude=args.lat,
            longitude=args.lon,
            start_date=start_date,
            end_date=end_date,
        )
        dataset = add_weather_features(raw, weather)

    featured = build_temporal_features(dataset)
    bundle, eval_df = train_quantile_bundle(featured)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = args.output_dir / "aqi_quantile_bundle.joblib"
    save_bundle(bundle, bundle_path)

    metrics_path = args.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(bundle.metrics, f, indent=2)

    point_importances = bundle.point_model.feature_importances_
    fi = global_feature_importance(bundle.feature_names, point_importances, top_n=30)
    fi.to_csv(args.output_dir / "feature_importance.csv", index=False)
    eval_df.to_csv(args.output_dir / "test_predictions.csv", index=False)

    print("Training complete")
    print(f"Bundle: {bundle_path}")
    print(f"Metrics: {metrics_path}")
    print(json.dumps(bundle.metrics, indent=2))


if __name__ == "__main__":
    main()
