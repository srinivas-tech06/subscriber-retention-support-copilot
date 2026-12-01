"""K-means subscriber segmentation (K=2..8 evaluation and final K=4 fitting)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")
KMEANS_RESULTS_PATH = Path("outputs/kmeans_results.csv")
SEGMENTATION_MODEL_PATH = Path("outputs/segmentation_artifacts.joblib")

CLUSTER_FEATURES: list[str] = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
K_RANGE = list(range(2, 9))
FINAL_K = 4
RANDOM_STATE = 42


@dataclass
class SegmentationResult:
    """Container holding scaled matrix, K-sweep table, final scaler/model, and cluster labels."""

    subscribers_df: pd.DataFrame
    scaled_features: np.ndarray
    scaler: StandardScaler
    final_model: KMeans
    k_sweep_df: pd.DataFrame
    labels: np.ndarray
    summary: dict[str, Any]


def run_segmentation(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    kmeans_results_path: Path = KMEANS_RESULTS_PATH,
    artifacts_path: Path = SEGMENTATION_MODEL_PATH,
    final_k: int = FINAL_K,
    random_state: int = RANDOM_STATE,
) -> SegmentationResult:
    """Standardize the 3 clustering features across all subscribers, sweep K=2..8, and fit final K."""
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Clean subscribers dataset not found: {subscribers_path}")
    if final_k not in (3, 4, 5):
        raise ValueError(f"final_k must be chosen from {{3, 4, 5}}, got {final_k}.")

    subs_df = pd.read_csv(subscribers_path)
    missing_counts = subs_df[CLUSTER_FEATURES].isna().sum().to_dict()
    if any(v > 0 for v in missing_counts.values()):
        raise ValueError(f"Unexpected missing values in clustering features: {missing_counts}")

    x_raw = subs_df[CLUSTER_FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    sweep_rows: list[dict[str, Any]] = []
    fitted_models: dict[int, tuple[KMeans, np.ndarray]] = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels_k = km.fit_predict(x_scaled)
        sil = silhouette_score(x_scaled, labels_k)
        sweep_rows.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(sil), 4),
            }
        )
        fitted_models[k] = (km, labels_k)

    k_sweep_df = pd.DataFrame(sweep_rows)
    kmeans_results_path.parent.mkdir(parents=True, exist_ok=True)
    k_sweep_df.to_csv(kmeans_results_path, index=False)

    final_model, final_labels = fitted_models[final_k]

    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": final_model,
            "features": list(CLUSTER_FEATURES),
            "final_k": final_k,
        },
        artifacts_path,
    )

    summary = {
        "n_subscribers": int(len(subs_df)),
        "features": list(CLUSTER_FEATURES),
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "final_k": final_k,
        "random_state": random_state,
        "k_sweep": sweep_rows,
        "kmeans_results_path": str(kmeans_results_path),
        "artifacts_path": str(artifacts_path),
    }
    return SegmentationResult(
        subscribers_df=subs_df,
        scaled_features=x_scaled,
        scaler=scaler,
        final_model=final_model,
        k_sweep_df=k_sweep_df,
        labels=final_labels,
        summary=summary,
    )
