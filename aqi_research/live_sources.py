from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests


DEFAULT_CACHE_DIR = Path(".cache")


def _safe_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _cached_get_json(
    url: str,
    params: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    cache_key: str = "default",
    ttl_seconds: int = 600,
    retries: int = 3,
    timeout: int = 20,
) -> Optional[Dict[str, Any]]:
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DEFAULT_CACHE_DIR / f"{cache_key}.json"
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) <= ttl_seconds:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    last_exc = None
    for _ in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.2)
    if last_exc:
        return None
    return None


def fetch_openaq_latest_pm25(city: str = "Bengaluru", country: str = "IN") -> Optional[float]:
    """
    Try OpenAQ v2 public endpoint first; if unavailable, return None.
    """
    payload = _cached_get_json(
        url="https://api.openaq.org/v2/latest",
        params={"city": city, "country": country, "parameter": "pm25", "limit": 100},
        cache_key=f"openaq_{city}_{country}".lower().replace(" ", "_"),
        ttl_seconds=300,
    )
    if not payload:
        return None
    results = payload.get("results", [])
    values = []
    for item in results:
        for m in item.get("measurements", []):
            if str(m.get("parameter", "")).lower() == "pm25":
                v = _safe_float(m.get("value"))
                if v is not None:
                    values.append(v)
    if not values:
        return None
    return float(sum(values) / len(values))


def fetch_city_coordinates(city: str, country: str = "IN") -> Optional[tuple[float, float]]:
    payload = _cached_get_json(
        url="https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        cache_key=f"geocode_{city}_{country}".lower().replace(" ", "_"),
        ttl_seconds=86400,
    )
    if not payload:
        return None
    results = payload.get("results", [])
    if not results:
        return None
    lat = _safe_float(results[0].get("latitude"))
    lon = _safe_float(results[0].get("longitude"))
    if lat is None or lon is None:
        return None
    return lat, lon


def fetch_open_meteo_live_pm25(latitude: float, longitude: float) -> Optional[float]:
    payload = _cached_get_json(
        url="https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "pm2_5",
            "timezone": "UTC",
            "forecast_days": 1,
        },
        cache_key=f"meteo_pm25_{latitude:.3f}_{longitude:.3f}",
        ttl_seconds=900,
    )
    if not payload:
        return None
    hourly = payload.get("hourly", {})
    pm_values = hourly.get("pm2_5", []) or []
    numeric = [v for v in (_safe_float(x) for x in pm_values) if v is not None]
    if not numeric:
        return None
    return float(numeric[-1])


def fetch_cpcb_latest_pm25(station_id: str) -> Optional[float]:
    """
    Generic CPCB connector hook.
    Set env vars:
    - CPCB_API_URL
    - CPCB_API_KEY (optional)
    """
    base_url = os.getenv("CPCB_API_URL", "").strip()
    if not base_url:
        return None
    headers = {}
    key = os.getenv("CPCB_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = _cached_get_json(
        url=base_url,
        params={"station_id": station_id},
        headers=headers,
        cache_key=f"cpcb_{station_id}".lower(),
        ttl_seconds=300,
    )
    if not payload:
        return None
    candidates = []
    for record in payload.get("results", []):
        pollutant = str(record.get("pollutant", "")).lower()
        if pollutant in {"pm25", "pm2.5"}:
            value = _safe_float(record.get("value"))
            if value is not None:
                candidates.append(value)
    if not candidates:
        return None
    return float(sum(candidates) / len(candidates))


def fetch_live_pm25(
    city: str = "Bengaluru",
    country: str = "IN",
    cpcb_station_id: Optional[str] = None,
) -> Optional[float]:
    cpcb_val = None
    if cpcb_station_id:
        cpcb_val = fetch_cpcb_latest_pm25(cpcb_station_id)
    openaq_val = fetch_openaq_latest_pm25(city=city, country=country)

    coords = fetch_city_coordinates(city=city, country=country)
    meteo_val = None
    if coords:
        meteo_val = fetch_open_meteo_live_pm25(latitude=coords[0], longitude=coords[1])

    votes = [v for v in [cpcb_val, openaq_val, meteo_val] if v is not None]
    if not votes:
        return None
    return float(sum(votes) / len(votes))
