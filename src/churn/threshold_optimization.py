"""Validation-only cost-based decision threshold optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from src.churn.data_split import StratifiedSplit
from src.churn.feature_engineering import PRODUCTION_FEATURES, TARGET_COLUMN


FN_COST_INR = 1200
FP_COST_INR = 300
THRESHOLD_GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90 inclusive
VALIDATION_CURVES_PATH = Path("outputs/validation_threshold_curves.csv")


def compute_cost_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    fn_cost: int = FN_COST_INR,
    fp_cost: int = FP_COST_INR,
) -> dict[str, Any]:
    """Compute confusion matrix counts, classification metrics, and INR cost at threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(fn_cost * fn + fp_cost * fp)
    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "total_cost_inr": total_cost,
    }


def optimize_thresholds_on_validation(
    models: dict[str, Pipeline],
    split: StratifiedSplit,
    curves_output_path: Path = VALIDATION_CURVES_PATH,
) -> dict[str, Any]:
    """Evaluate thresholds 0.10..0.90 (step 0.05) on validation data only and pick min-cost threshold."""
    x_val = split.val[PRODUCTION_FEATURES]
    y_val = split.val[TARGET_COLUMN].to_numpy()

    all_curve_rows: list[dict[str, Any]] = []
    best_by_model: dict[str, dict[str, Any]] = {}

    for model_name, pipeline in models.items():
        val_probs = pipeline.predict_proba(x_val)[:, 1]
        model_curve: list[dict[str, Any]] = []
        for thr in THRESHOLD_GRID:
            row = compute_cost_metrics(y_val, val_probs, threshold=thr)
            row["model"] = model_name
            model_curve.append(row)
            all_curve_rows.append(row)

        # Deterministic tie-breaking: lowest cost, then lowest threshold (higher churn recall)
        best_row = min(model_curve, key=lambda r: (r["total_cost_inr"], r["threshold"]))
        best_by_model[model_name] = dict(best_row)

    curves_df = pd.DataFrame(all_curve_rows)[
        ["model", "threshold", "tn", "fp", "fn", "tp", "precision", "recall", "f1", "total_cost_inr"]
    ]
    curves_output_path.parent.mkdir(parents=True, exist_ok=True)
    curves_df.to_csv(curves_output_path, index=False)

    # Select winning model strictly by lowest validation cost (tie-break: higher val F1, then alphabetical)
    selected_model = min(
        best_by_model.keys(),
        key=lambda m: (best_by_model[m]["total_cost_inr"], -best_by_model[m]["f1"], m),
    )

    return {
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "thresholds_tested": list(THRESHOLD_GRID),
        "tie_breaking_rule": "Minimum total_cost_inr; ties broken by lowest threshold (higher recall).",
        "best_by_model": best_by_model,
        "selected_model": selected_model,
        "selected_threshold": best_by_model[selected_model]["threshold"],
        "selected_validation_cost_inr": best_by_model[selected_model]["total_cost_inr"],
        "curves_output_path": str(curves_output_path),
    }
