# Air Quality Prediction (Research Upgrade)

This repo is upgraded from a static AQI demo into a **research-grade baseline system** with:
- Temporal AQI forecasting (lag/rolling/hourly features)
- Quantile uncertainty (`lower_95`, `upper_95`)
- SHAP-based local explainability
- Drift hooks (PSI)
- Live sensor connectors (OpenAQ + CPCB hook)
- Flask API + FastAPI async API
- Ablation benchmarking script

## Run

```bash
pip install -r requirements.txt
python scripts/train_research_model.py
```

## APIs

### Flask

```bash
python app.py
```

- `GET /health`
- `POST /predict`

Example payload:

```json
{
  "pm25": 125.0,
  "aqi": 180.0,
  "city": "Bengaluru",
  "country": "IN"
}
```

If `pm25` is omitted, the API attempts live fetch via OpenAQ/CPCB connector.

### FastAPI (async)

```bash
python -m uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

- `GET /health`
- `POST /predict`
- Swagger: `http://127.0.0.1:8000/docs`

## Scripts

### 1) Train model

```bash
python scripts/train_research_model.py
```

Optional weather merge:

```bash
python scripts/train_research_model.py --with-weather --lat 12.9716 --lon 77.5946
```

### 2) Real-time prediction + SHAP explanation

```bash
python scripts/predict_realtime.py --pm25 135
```

Live PM2.5 mode:

```bash
python scripts/predict_realtime.py --city Bengaluru --country IN
```

### 3) Ablation benchmark

```bash
python scripts/run_ablation.py
```

Outputs:
- `artifacts/ablation_results.csv`
- `artifacts/ablation_results.json`

## Live Data Connectors

Implemented in `aqi_research/live_sources.py`:
- `fetch_openaq_latest_pm25(...)`
- `fetch_cpcb_latest_pm25(...)`
- `fetch_live_pm25(...)`

CPCB configuration via env vars:
- `CPCB_API_URL`
- `CPCB_API_KEY` (optional)

## Core Modules

- `aqi_research/ingestion.py`
- `aqi_research/features.py`
- `aqi_research/modeling.py`
- `aqi_research/explainability.py`
- `aqi_research/drift.py`
- `aqi_research/live_sources.py`

## Artifacts

Training produces:
- `artifacts/aqi_quantile_bundle.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.csv`
- `artifacts/test_predictions.csv`

## Research Roadmap Coverage

Implemented now:
- Temporal modeling
- Stronger baseline + intervals
- Explainability (SHAP)
- Drift hooks
- API modernization
- Ablation runner

Scaffolded but not yet full production:
- Full CPCB production integration (depends on deployed endpoint credentials)
- Satellite fusion and GNN/Transformer architectures
- Multi-city transfer experiments and orchestration infra (Airflow/Kubeflow/MLflow)

