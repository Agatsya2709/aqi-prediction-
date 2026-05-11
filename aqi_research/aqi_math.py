from __future__ import annotations

from typing import List, Tuple


PM25_BREAKPOINTS: List[Tuple[float, float, int, int]] = [
    (0.0, 30.0, 0, 50),
    (30.0, 60.0, 51, 100),
    (60.0, 90.0, 101, 200),
    (90.0, 120.0, 201, 300),
    (120.0, 250.0, 301, 400),
    (250.0, 500.0, 401, 500),
]


def pm25_to_indian_aqi(pm25: float) -> float:
    """Approximate Indian AQI sub-index for PM2.5 concentration."""
    value = max(0.0, float(pm25))
    if value > 500.0:
        return 500.0
    for c_low, c_high, i_low, i_high in PM25_BREAKPOINTS:
        if c_low <= value <= c_high:
            scaled = ((i_high - i_low) / (c_high - c_low)) * (value - c_low) + i_low
            return float(scaled)
    return 500.0

