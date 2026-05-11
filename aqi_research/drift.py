from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) < bins or len(cur) < bins:
        return 0.0
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_ratio = ref_counts / max(ref_counts.sum(), 1)
    cur_ratio = cur_counts / max(cur_counts.sum(), 1)
    ref_ratio = np.clip(ref_ratio, epsilon, None)
    cur_ratio = np.clip(cur_ratio, epsilon, None)
    psi = np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio))
    return float(psi)


def detect_numeric_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: Iterable[str],
    drift_threshold: float = 0.2,
) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    for col in columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        psi = population_stability_index(
            reference_df[col].astype(float).to_numpy(),
            current_df[col].astype(float).to_numpy(),
        )
        report[col] = {"psi": psi, "drift": float(psi >= drift_threshold)}
    return report

