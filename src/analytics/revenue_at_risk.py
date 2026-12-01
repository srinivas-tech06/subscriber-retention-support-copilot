"""Revenue-at-risk scoring connecting Part B churn probabilities and Part C Ridge spend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.analytics.segment_profiling import SEGMENTS_OUTPUT_PATH
from src.analytics.segmentation import CLEAN_SUBSCRIBERS_PATH
from src.analytics.spend_model import SPEND_FEATURES


TEST_SCORES_PATH = Path("outputs/test_scores.csv")
RETENTION_PRIORITY_PATH = Path("outputs/retention_priority.csv")
PRIORITY_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]


def compute_revenue_at_risk(
    ridge_pipeline: Pipeline,
    test_scores_path: Path = TEST_SCORES_PATH,
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    segments_path: Path = SEGMENTS_OUTPUT_PATH,
    output_path: Path = RETENTION_PRIORITY_PATH,
    top_n: int = 15,
) -> dict[str, Any]:
    """Predict next-cycle recharge for all 480 test subscribers and rank top-N revenue at risk."""
    for path in (test_scores_path, subscribers_path, segments_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    scores_df = pd.read_csv(test_scores_path)
    expected_score_cols = ["subscriber_id", "churn_probability", "churned"]
    if list(scores_df.columns) != expected_score_cols:
        raise ValueError(f"Expected {expected_score_cols} in {test_scores_path}, got {list(scores_df.columns)}")
    if scores_df["subscriber_id"].nunique() != len(scores_df):
        raise ValueError("Duplicate subscriber_id detected in test_scores.csv")

    subs_df = pd.read_csv(subscribers_path, usecols=["subscriber_id"] + SPEND_FEATURES)
    segs_df = pd.read_csv(segments_path, usecols=["subscriber_id", "segment_name"])

    merged = scores_df.merge(subs_df, on="subscriber_id", how="left").merge(segs_df, on="subscriber_id", how="left")
    if merged[SPEND_FEATURES + ["segment_name"]].isna().any().any():
        raise ValueError("Missing spend features or segment_name after joining test subscribers.")

    raw_predictions = ridge_pipeline.predict(merged[SPEND_FEATURES])
    negative_pred_count = int((raw_predictions < 0).sum())
    min_raw_pred = float(raw_predictions.min())

    merged["predicted_next_recharge_inr"] = raw_predictions.round(2)
    merged["revenue_at_risk_inr"] = (
        merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    ).round(2)

    ranked = merged.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
    top_df = ranked.head(top_n)[PRIORITY_COLUMNS].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    top_df.to_csv(output_path, index=False)

    top_churned_count = int((top_df["churned"] == 1).sum())
    return {
        "scored_test_subscribers": int(len(merged)),
        "raw_prediction_min_inr": round(min_raw_pred, 2),
        "raw_prediction_negative_count": negative_pred_count,
        "top_n": top_n,
        "top_15_revenue_at_risk_sum_inr": round(float(top_df["revenue_at_risk_inr"].sum()), 2),
        "top_15_actual_churners": top_churned_count,
        "top_15_actual_churn_rate_pct": round((top_churned_count / top_n) * 100.0, 2),
        "top_15_records": top_df.to_dict(orient="records"),
        "output_path": str(output_path),
    }
