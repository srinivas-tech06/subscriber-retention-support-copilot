"""Subsample coefficient stability experiment (Linear Regression vs. Ridge alpha=30)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analytics.spend_model import SPEND_FEATURES


STABILITY_RESULTS_PATH = Path("outputs/stability_results.json")
TARGET_FEATURE = "hours_watched_per_week"
SUBSAMPLE_SEEDS = [0, 1, 2, 3, 4]


def run_stability_experiment(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    output_path: Path = STABILITY_RESULTS_PATH,
    target_feature: str = TARGET_FEATURE,
) -> dict[str, Any]:
    """Compare population std (ddof=0) of hours_watched_per_week coef across 80% subsamples."""
    feat_idx = SPEND_FEATURES.index(target_feature)
    linear_coefs: list[float] = []
    ridge_coefs: list[float] = []

    for seed in SUBSAMPLE_SEEDS:
        x_sub = x_train.sample(frac=0.8, random_state=seed)
        y_sub = y_train.loc[x_sub.index]

        lin_pipe = Pipeline(steps=[("scaler", StandardScaler()), ("regressor", LinearRegression())])
        lin_pipe.fit(x_sub, y_sub)
        linear_coefs.append(float(lin_pipe.named_steps["regressor"].coef_[feat_idx]))

        ridge_pipe = Pipeline(steps=[("scaler", StandardScaler()), ("regressor", Ridge(alpha=30))])
        ridge_pipe.fit(x_sub, y_sub)
        ridge_coefs.append(float(ridge_pipe.named_steps["regressor"].coef_[feat_idx]))

    linear_std = float(np.std(linear_coefs, ddof=0))
    ridge_std = float(np.std(ridge_coefs, ddof=0))

    result = {
        "target_feature": target_feature,
        "subsample_fraction": 0.8,
        "seeds": list(SUBSAMPLE_SEEDS),
        "ddof": 0,
        "linear_regression": {
            "coefficients": [round(c, 4) for c in linear_coefs],
            "population_std": round(linear_std, 4),
        },
        "ridge_alpha_30": {
            "coefficients": [round(c, 4) for c in ridge_coefs],
            "population_std": round(ridge_std, 4),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
