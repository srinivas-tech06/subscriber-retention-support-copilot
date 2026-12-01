"""Pearson correlation and collinearity diagnostics for Part C."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.analytics.segmentation import CLEAN_SUBSCRIBERS_PATH


COLLINEARITY_RESULTS_PATH = Path("outputs/collinearity_results.json")
COLLINEARITY_COLUMNS: list[str] = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
CORRELATION_THRESHOLD = 0.9


def analyze_collinearity(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    output_path: Path = COLLINEARITY_RESULTS_PATH,
    threshold: float = CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    """Compute Pearson correlation matrix on the 5 specified columns and list |r| > threshold pairs."""
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Clean subscribers dataset not found: {subscribers_path}")

    df = pd.read_csv(subscribers_path, usecols=COLLINEARITY_COLUMNS)
    corr_matrix = df[COLLINEARITY_COLUMNS].corr(method="pearson")

    high_pairs: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    cols = list(COLLINEARITY_COLUMNS)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            pair_entry = {
                "feature_1": cols[i],
                "feature_2": cols[j],
                "correlation": round(val, 4),
            }
            all_pairs.append(pair_entry)
            if abs(val) > threshold:
                high_pairs.append(pair_entry)

    high_pairs.sort(key=lambda r: abs(r["correlation"]), reverse=True)
    rounded_matrix = {
        row_col: {col: round(float(corr_matrix.loc[row_col, col]), 4) for col in cols}
        for row_col in cols
    }

    result = {
        "columns": cols,
        "threshold": threshold,
        "correlation_matrix": rounded_matrix,
        "high_correlation_pairs": high_pairs,
        "all_pairs": all_pairs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
