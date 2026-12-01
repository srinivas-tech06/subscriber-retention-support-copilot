"""Model persistence, reload equality verification, and test-set scoring output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.churn.data_split import StratifiedSplit
from src.churn.feature_engineering import ID_COLUMN, PRODUCTION_FEATURES, TARGET_COLUMN
from src.churn.threshold_optimization import FN_COST_INR, FP_COST_INR


MODEL_OUTPUT_PATH = Path("outputs/churn_model.joblib")
THRESHOLD_OUTPUT_PATH = Path("outputs/churn_threshold.json")
TEST_SCORES_OUTPUT_PATH = Path("outputs/test_scores.csv")


def persist_and_score(
    selected_model_name: str,
    selected_pipeline: Pipeline,
    selected_threshold: float,
    validation_cost_inr: int,
    tie_breaking_rule: str,
    split: StratifiedSplit,
    model_path: Path = MODEL_OUTPUT_PATH,
    threshold_path: Path = THRESHOLD_OUTPUT_PATH,
    test_scores_path: Path = TEST_SCORES_OUTPUT_PATH,
) -> dict[str, Any]:
    """Persist selected pipeline and threshold, verify reload prediction equality, and write test_scores.csv."""
    x_test = split.test[PRODUCTION_FEATURES]
    original_probs = selected_pipeline.predict_proba(x_test)[:, 1]
    original_preds = (original_probs >= selected_threshold).astype(int)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, model_path)

    reloaded_pipeline: Pipeline = joblib.load(model_path)
    reloaded_probs = reloaded_pipeline.predict_proba(x_test)[:, 1]
    reloaded_preds = (reloaded_probs >= selected_threshold).astype(int)

    probs_exact_match = bool(np.array_equal(original_probs, reloaded_probs))
    preds_exact_match = bool(np.array_equal(original_preds, reloaded_preds))
    if not (probs_exact_match and preds_exact_match):
        raise AssertionError("Reloaded model predictions do not exactly match original test predictions.")

    threshold_payload = {
        "selected_model": selected_model_name,
        "threshold": round(float(selected_threshold), 2),
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "validation_cost_inr": int(validation_cost_inr),
        "tie_breaking_rule": tie_breaking_rule,
    }
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    scores_df = pd.DataFrame(
        {
            ID_COLUMN: split.test[ID_COLUMN].values,
            "churn_probability": np.round(reloaded_probs, 6),
            TARGET_COLUMN: split.test[TARGET_COLUMN].astype(int).values,
        }
    )
    test_scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(test_scores_path, index=False)

    return {
        "model_path": str(model_path),
        "threshold_path": str(threshold_path),
        "test_scores_path": str(test_scores_path),
        "reload_probabilities_equal": probs_exact_match,
        "reload_predictions_equal": preds_exact_match,
        "test_scores_rows": int(len(scores_df)),
        "test_scores_unique_ids": int(scores_df[ID_COLUMN].nunique()),
        "test_scores_missing_probs": int(scores_df["churn_probability"].isna().sum()),
        "test_scores_min_prob": float(scores_df["churn_probability"].min()),
        "test_scores_max_prob": float(scores_df["churn_probability"].max()),
    }
