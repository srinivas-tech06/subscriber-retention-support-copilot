"""Next-cycle spend regression models (Linear, Ridge, Lasso) on retained subscribers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analytics.segmentation import CLEAN_SUBSCRIBERS_PATH


SPEND_RESULTS_PATH = Path("outputs/spend_model_results.json")
RIDGE_MODEL_PATH = Path("outputs/ridge_spend_model.joblib")

SPEND_FEATURES: list[str] = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
SPEND_TARGET = "next_cycle_recharge_inr"
ALPHA_GRID: list[float] = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
RANDOM_STATE = 42


@dataclass
class SpendModelResult:
    """Container holding regression splits, fitted pipelines, and evaluation summary."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    linear_pipeline: Pipeline
    ridge_pipeline: Pipeline
    lasso_pipeline: Pipeline
    summary: dict[str, Any]


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, MAE, and RMSE on regression test predictions."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "test_r2": round(float(r2_score(y_true, y_pred)), 6),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(rmse, 4),
    }


def train_spend_models(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    results_path: Path = SPEND_RESULTS_PATH,
    ridge_model_path: Path = RIDGE_MODEL_PATH,
    random_state: int = RANDOM_STATE,
) -> SpendModelResult:
    """Train Linear, Ridge, and Lasso spend predictors on non-churned subscribers."""
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Clean subscribers dataset not found: {subscribers_path}")

    subs_df = pd.read_csv(subscribers_path)
    eligible_df = subs_df.loc[subs_df["churned"] == 0].copy()

    missing_summary = eligible_df[SPEND_FEATURES + [SPEND_TARGET]].isna().sum().to_dict()
    if any(v > 0 for v in missing_summary.values()):
        raise ValueError(f"Unexpected missing values in spend dataset: {missing_summary}")

    x = eligible_df[SPEND_FEATURES].copy()
    y = eligible_df[SPEND_TARGET].astype(float).copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
    )

    # Model A — Linear Regression
    linear_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    linear_pipe.fit(x_train, y_train)
    linear_metrics = _regression_metrics(y_test, linear_pipe.predict(x_test))

    # Model B — Ridge (GridSearchCV cv=5, scoring="r2")
    ridge_grid = GridSearchCV(
        estimator=Pipeline(steps=[("scaler", StandardScaler()), ("regressor", Ridge())]),
        param_grid={"regressor__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
        n_jobs=1,
    )
    ridge_grid.fit(x_train, y_train)
    ridge_pipe: Pipeline = ridge_grid.best_estimator_
    ridge_metrics = _regression_metrics(y_test, ridge_pipe.predict(x_test))

    # Model C — Lasso (GridSearchCV cv=5, scoring="r2")
    lasso_grid = GridSearchCV(
        estimator=Pipeline(steps=[("scaler", StandardScaler()), ("regressor", Lasso(max_iter=10000))]),
        param_grid={"regressor__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
        n_jobs=1,
    )
    lasso_grid.fit(x_train, y_train)
    lasso_pipe: Pipeline = lasso_grid.best_estimator_
    lasso_metrics = _regression_metrics(y_test, lasso_pipe.predict(x_test))

    # Extract all 7 Lasso coefficients
    lasso_coefs_raw = lasso_pipe.named_steps["regressor"].coef_
    lasso_coefficients = [
        {"feature": feat, "coefficient": round(float(coef), 6), "is_zero": bool(coef == 0.0)}
        for feat, coef in zip(SPEND_FEATURES, lasso_coefs_raw)
    ]
    lasso_zero_features = [item["feature"] for item in lasso_coefficients if item["is_zero"]]

    ridge_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ridge_pipe, ridge_model_path)

    summary = {
        "eligible_rows": int(len(eligible_df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "features": list(SPEND_FEATURES),
        "target": SPEND_TARGET,
        "missing_counts": {k: int(v) for k, v in missing_summary.items()},
        "alpha_grid": list(ALPHA_GRID),
        "models": {
            "linear_regression": {
                "best_alpha": None,
                "cv_r2": None,
                **linear_metrics,
            },
            "ridge": {
                "best_alpha": float(ridge_grid.best_params_["regressor__alpha"]),
                "cv_r2": round(float(ridge_grid.best_score_), 6),
                **ridge_metrics,
            },
            "lasso": {
                "best_alpha": float(lasso_grid.best_params_["regressor__alpha"]),
                "cv_r2": round(float(lasso_grid.best_score_), 6),
                **lasso_metrics,
            },
        },
        "lasso_coefficients": lasso_coefficients,
        "lasso_zero_features": lasso_zero_features,
        "ridge_model_path": str(ridge_model_path),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return SpendModelResult(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        linear_pipeline=linear_pipe,
        ridge_pipeline=ridge_pipe,
        lasso_pipeline=lasso_pipe,
        summary=summary,
    )
