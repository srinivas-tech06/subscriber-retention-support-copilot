"""Segment profiling, data-driven business naming, manual assignment check, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.segmentation import CLUSTER_FEATURES, SegmentationResult


SEGMENT_PROFILES_PATH = Path("outputs/segment_profiles.csv")
SEGMENTS_OUTPUT_PATH = Path("outputs/segments.csv")

NEW_SUBSCRIBER_SAMPLE = {
    "tenure_months": 4.0,
    "hours_watched_per_week": 15.0,
    "monthly_recharge_inr": 520.0,
}


def _assign_business_names(profiles_df: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Assign meaningful business names and retention actions dynamically from profile metrics."""
    at_risk_id = int(profiles_df.loc[profiles_df["churn_rate_pct"].idxmax(), "segment_id"])
    premium_id = int(profiles_df.loc[profiles_df["mean_monthly_recharge_inr"].idxmax(), "segment_id"])

    names: dict[int, str] = {}
    actions: dict[int, str] = {}

    if at_risk_id == premium_id:
        names[at_risk_id] = "High-Value At-Risk Premium Subscribers"
        actions[at_risk_id] = "Prioritize immediate retention outreach with loyalty discount or auto-renew onboarding."
    else:
        names[at_risk_id] = "New & At-Risk Subscribers"
        actions[at_risk_id] = "Trigger early onboarding check-ins, auto-renew setup calls, and targeted pack trial offers."
        names[premium_id] = "High-Value Premium Subscribers"
        actions[premium_id] = "Protect with VIP priority tech support and quarterly loyalty perks."

    remaining = profiles_df.loc[~profiles_df["segment_id"].isin(names.keys())].copy()
    # Distinguish remaining segments by mean monthly recharge / viewing hours
    remaining = remaining.sort_values("mean_monthly_recharge_inr", ascending=False)
    for idx, (_, row) in enumerate(remaining.iterrows()):
        seg_id = int(row["segment_id"])
        if idx == 0 and len(remaining) >= 2:
            names[seg_id] = "Regular Entertainment Users"
            actions[seg_id] = "Encourage auto-renew adoption and cross-sell sports or HD add-on packs."
        elif len(remaining) == 1:
            names[seg_id] = "Established Value Subscribers"
            actions[seg_id] = "Maintain steady engagement via seasonal channel bundle reminders."
        else:
            names[seg_id] = "Established Budget Viewers"
            actions[seg_id] = "Retain with low-friction UPI auto-renew nudges and affordable regional add-ons."

    return names, actions


def profile_and_assign_segments(
    seg_result: SegmentationResult,
    profiles_path: Path = SEGMENT_PROFILES_PATH,
    segments_path: Path = SEGMENTS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Profile final clusters (using churned only for description), name them, and verify manual assignment."""
    df = seg_result.subscribers_df.copy()
    df["segment_id"] = seg_result.labels.astype(int)

    grouped = (
        df.groupby("segment_id", as_index=False)
        .agg(
            subscriber_count=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_count=("churned", "sum"),
        )
        .sort_values("segment_id")
        .reset_index(drop=True)
    )
    grouped["churn_rate_pct"] = (grouped["churn_count"] / grouped["subscriber_count"]) * 100.0

    names_map, actions_map = _assign_business_names(grouped)
    grouped["segment_name"] = grouped["segment_id"].map(names_map)
    grouped["recommended_action"] = grouped["segment_id"].map(actions_map)

    for col in ("mean_tenure_months", "mean_hours_watched_per_week", "mean_monthly_recharge_inr", "churn_rate_pct"):
        grouped[col] = grouped[col].round(2)

    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(profiles_path, index=False)

    df["segment_name"] = df["segment_id"].map(names_map)
    segments_df = df[["subscriber_id", "segment_id", "segment_name"]].copy()
    segments_path.parent.mkdir(parents=True, exist_ok=True)
    segments_df.to_csv(segments_path, index=False)

    # Manual assignment for new subscriber (4 months, 15 hrs/wk, INR 520)
    raw_vec = np.array(
        [[NEW_SUBSCRIBER_SAMPLE[col] for col in CLUSTER_FEATURES]],
        dtype=float,
    )
    scaled_vec = seg_result.scaler.transform(raw_vec)
    centroids = seg_result.final_model.cluster_centers_
    distances = np.linalg.norm(centroids - scaled_vec[0], axis=1)

    manual_cluster = int(np.argmin(distances))
    sklearn_cluster = int(seg_result.final_model.predict(scaled_vec)[0])
    if manual_cluster != sklearn_cluster:
        raise AssertionError(
            f"Manual centroid assignment ({manual_cluster}) disagrees with kmeans.predict ({sklearn_cluster})."
        )

    distance_by_segment = [
        {
            "segment_id": int(idx),
            "segment_name": names_map[int(idx)],
            "euclidean_distance": round(float(dist), 4),
        }
        for idx, dist in enumerate(distances)
    ]
    distance_by_segment_sorted = sorted(distance_by_segment, key=lambda r: r["euclidean_distance"])

    return {
        "profiles": grouped.to_dict(orient="records"),
        "at_risk_segment_id": int(grouped.loc[grouped["churn_rate_pct"].idxmax(), "segment_id"]),
        "premium_segment_id": int(grouped.loc[grouped["mean_monthly_recharge_inr"].idxmax(), "segment_id"]),
        "segments_rows": int(len(segments_df)),
        "segments_unique_ids": int(segments_df["subscriber_id"].nunique()),
        "manual_assignment": {
            "original_input": dict(NEW_SUBSCRIBER_SAMPLE),
            "scaled_input": [round(float(v), 4) for v in scaled_vec[0]],
            "distances": distance_by_segment_sorted,
            "nearest_segment_id": manual_cluster,
            "kmeans_predict_segment_id": sklearn_cluster,
            "predicted_segment_name": names_map[manual_cluster],
            "manual_matches_sklearn": manual_cluster == sklearn_cluster,
        },
        "profiles_path": str(profiles_path),
        "segments_path": str(segments_path),
    }
