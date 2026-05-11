from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import shap


def global_feature_importance(feature_names, importances, top_n: int = 20) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"feature": list(feature_names), "importance": list(importances)}
    ).sort_values("importance", ascending=False)
    return frame.head(top_n).reset_index(drop=True)


def local_explanation_proxy(
    row: pd.DataFrame,
    feature_names,
    importances,
    top_n: int = 5,
) -> List[Dict[str, float]]:
    values = row.iloc[0][feature_names].astype(float).to_numpy()
    scores = np.abs(values) * np.asarray(importances, dtype=float)
    ranking = np.argsort(scores)[::-1][:top_n]
    output = []
    for idx in ranking:
        output.append(
            {
                "feature": feature_names[idx],
                "value": float(values[idx]),
                "score_proxy": float(scores[idx]),
            }
        )
    return output


def shap_local_explanation(
    model,
    background_df: pd.DataFrame,
    row: pd.DataFrame,
    top_n: int = 8,
) -> List[Dict[str, float]]:
    explainer = shap.TreeExplainer(model, data=background_df, feature_perturbation="interventional")
    shap_values = explainer.shap_values(row)
    values = row.iloc[0].astype(float)
    scores = np.abs(np.asarray(shap_values)[0])
    ranking = np.argsort(scores)[::-1][:top_n]
    output = []
    for idx in ranking:
        feature = row.columns[idx]
        output.append(
            {
                "feature": str(feature),
                "value": float(values.iloc[idx]),
                "shap_value": float(np.asarray(shap_values)[0][idx]),
                "abs_shap": float(scores[idx]),
            }
        )
    return output
