"""Point-in-time feature engineering for Tata Play churn prediction (cutoff: 2026-03-31)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")
CLEAN_RECHARGES_PATH = Path("data/clean/recharges.csv")
CHURN_FEATURES_PATH = Path("data/clean/churn_features.csv")

OBSERVATION_CUTOFF = "2026-03-31"
WINDOW_START = "2025-10-01"

NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES: list[str] = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

PRODUCTION_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_COLUMNS: list[str] = ["closure_request_logged", "next_cycle_recharge_inr"]
TARGET_COLUMN = "churned"
ID_COLUMN = "subscriber_id"


def compute_churn_feature_frame(
    subs_df: pd.DataFrame,
    rech_df: pd.DataFrame,
    cutoff_date: str = OBSERVATION_CUTOFF,
    window_start: str = WINDOW_START,
    include_target: bool = True,
) -> pd.DataFrame:
    """Compute point-in-time churn features from subscriber and recharge DataFrames as of cutoff_date."""
    subs_work = subs_df.replace({None: np.nan}).copy()
    rech_work = rech_df.replace({None: np.nan}).copy()

    if len(rech_work) > 0:
        rech_work["recharge_date_dt"] = pd.to_datetime(
            rech_work["recharge_date"], format="%Y-%m-%d", errors="raise"
        )
    else:
        rech_work["recharge_date_dt"] = pd.Series(dtype="datetime64[ns]")

    cutoff_dt = pd.Timestamp(cutoff_date)
    start_dt = pd.Timestamp(window_start)

    # Filter strictly to observation cutoff to prevent future leakage
    obs_rech = rech_work.loc[rech_work["recharge_date_dt"] <= cutoff_dt].copy()
    win_rech = obs_rech.loc[obs_rech["recharge_date_dt"] >= start_dt].copy()

    success_6m = (
        win_rech.loc[win_rech["status"] == "success"]
        .groupby("subscriber_id")["recharge_id"]
        .count()
        .rename("n_success_6m")
    )
    failed_6m = (
        win_rech.loc[win_rech["status"] == "failed"]
        .groupby("subscriber_id")["recharge_id"]
        .count()
        .rename("n_failed_6m")
    )
    last_success = (
        obs_rech.loc[obs_rech["status"] == "success"]
        .groupby("subscriber_id")["recharge_date_dt"]
        .max()
        .rename("last_success_dt")
    )

    features_df = subs_work.drop(columns=[c for c in LEAKAGE_COLUMNS if c in subs_work.columns]).copy()
    features_df = features_df.merge(success_6m, on="subscriber_id", how="left")
    features_df = features_df.merge(failed_6m, on="subscriber_id", how="left")
    features_df = features_df.merge(last_success, on="subscriber_id", how="left")

    features_df["n_success_6m"] = features_df["n_success_6m"].fillna(0).astype("int64")
    features_df["n_failed_6m"] = features_df["n_failed_6m"].fillna(0).astype("int64")
    features_df["last_success_dt"] = pd.to_datetime(features_df["last_success_dt"], errors="coerce")
    features_df["recency_days"] = (cutoff_dt - features_df["last_success_dt"]).dt.days
    features_df = features_df.drop(columns=["last_success_dt"])

    # Enforce numeric dtypes for numeric features (handles None->NaN in single-row SQLite frames)
    for col in NUMERIC_FEATURES:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    ordered_cols = [ID_COLUMN] + PRODUCTION_FEATURES + ([TARGET_COLUMN] if include_target and TARGET_COLUMN in features_df.columns else [])
    return features_df[ordered_cols].copy()


def build_churn_features(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    recharges_path: Path = CLEAN_RECHARGES_PATH,
    output_path: Path = CHURN_FEATURES_PATH,
    cutoff_date: str = OBSERVATION_CUTOFF,
    window_start: str = WINDOW_START,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build leakage-safe subscriber-level modelling table up to cutoff_date (inclusive)."""
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Clean subscribers dataset not found: {subscribers_path}")
    if not recharges_path.exists():
        raise FileNotFoundError(f"Clean recharges dataset not found: {recharges_path}")

    subs_df = pd.read_csv(subscribers_path)
    rech_df = pd.read_csv(recharges_path)

    features_df = compute_churn_feature_frame(
        subs_df=subs_df,
        rech_df=rech_df,
        cutoff_date=cutoff_date,
        window_start=window_start,
        include_target=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)

    total = int(len(features_df))
    churners = int((features_df[TARGET_COLUMN] == 1).sum())
    non_churners = int((features_df[TARGET_COLUMN] == 0).sum())
    summary = {
        "total_rows": total,
        "churned_count": churners,
        "non_churned_count": non_churners,
        "churn_rate_pct": round((churners / total) * 100.0, 2) if total else 0.0,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "missing_recency_days": int(features_df["recency_days"].isna().sum()),
        "missing_age": int(features_df["age"].isna().sum()),
        "missing_payment_mode": int(features_df["payment_mode"].isna().sum()),
        "cutoff_date": cutoff_date,
        "window_start": window_start,
        "output_path": str(output_path),
    }
    return features_df, summary


if __name__ == "__main__":
    _, info = build_churn_features()
    print("Churn feature engineering summary:")
    for k, v in info.items():
        print(f"  {k}: {v}")
