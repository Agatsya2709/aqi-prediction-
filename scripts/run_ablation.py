from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aqi_research.features import build_temporal_features
from aqi_research.ingestion import load_local_hourly_aqi
from aqi_research.modeling import train_quantile_bundle


def feature_groups(columns):
    groups = {
        "calendar": [c for c in columns if c in {"hour", "day_of_week", "day_of_month", "month", "is_weekend"}],
        "current_pm25": [c for c in columns if c == "pm25"],
        "lags": [c for c in columns if "_lag_" in c],
        "rolling": [c for c in columns if "_roll_" in c],
        "weather": [
            c
            for c in columns
            if c
            in {
                "temperature_2m",
                "relative_humidity_2m",
                "surface_pressure",
                "wind_speed_10m",
                "wind_direction_10m",
                "precipitation",
            }
        ],
    }
    return groups


def main():
    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_local_hourly_aqi(ROOT / "Data" / "AQI", city="Bangalore")
    featured = build_temporal_features(raw)
    all_features = [c for c in featured.columns if c not in {"timestamp", "city", "aqi"}]

    runs = []
    full_bundle, _ = train_quantile_bundle(featured, feature_names=all_features)
    runs.append(
        {
            "scenario": "full",
            **full_bundle.metrics,
            "feature_count": len(all_features),
        }
    )

    groups = feature_groups(all_features)
    for group_name, group_cols in groups.items():
        if not group_cols:
            continue
        subset = [c for c in all_features if c not in set(group_cols)]
        if not subset:
            continue
        bundle, _ = train_quantile_bundle(featured, feature_names=subset)
        runs.append(
            {
                "scenario": f"without_{group_name}",
                **bundle.metrics,
                "feature_count": len(subset),
            }
        )

    df = pd.DataFrame(runs).sort_values("rmse")
    df.to_csv(out_dir / "ablation_results.csv", index=False)
    (out_dir / "ablation_results.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

