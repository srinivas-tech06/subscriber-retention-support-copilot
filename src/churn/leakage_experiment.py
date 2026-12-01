"""Controlled diagnostic target-leakage experiment (with vs. without leakage columns)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.churn.data_split import RANDOM_STATE, StratifiedSplit
from src.churn.feature_engineering import (
    CATEGORICAL_FEATURES,
    CLEAN_SUBSCRIBERS_PATH,
    ID_COLUMN,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.churn.preprocessing import build_preprocessor


def run_leakage_experiment(
    split: StratifiedSplit,
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare RandomForest validation metrics with and without post-decision leakage columns."""
    subs_leak = pd.read_csv(subscribers_path, usecols=[ID_COLUMN] + LEAKAGE_COLUMNS)

    train_with_leak = split.train.merge(subs_leak, on=ID_COLUMN, how="left")
    val_with_leak = split.val.merge(subs_leak, on=ID_COLUMN, how="left")

    # Experiment A — With leakage (closure_request_logged categorical, next_cycle_recharge_inr numeric)
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_cols = leaky_num + leaky_cat

    pipe_with_leak = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(leaky_num, leaky_cat)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=random_state)),
        ]
    )
    pipe_with_leak.fit(train_with_leak[leaky_cols], train_with_leak[TARGET_COLUMN])
    pred_with_leak = pipe_with_leak.predict(val_with_leak[leaky_cols])

    # Experiment B — Without leakage (production feature set only)
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe_no_leak = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=random_state)),
        ]
    )
    pipe_no_leak.fit(split.train[clean_cols], split.train[TARGET_COLUMN])
    pred_no_leak = pipe_no_leak.predict(split.val[clean_cols])

    return {
        "leakage_columns": list(LEAKAGE_COLUMNS),
        "with_leakage": {
            "accuracy": round(float(accuracy_score(val_with_leak[TARGET_COLUMN], pred_with_leak)), 4),
            "churn_f1": round(float(f1_score(val_with_leak[TARGET_COLUMN], pred_with_leak, pos_label=1, zero_division=0)), 4),
        },
        "without_leakage": {
            "accuracy": round(float(accuracy_score(split.val[TARGET_COLUMN], pred_no_leak)), 4),
            "churn_f1": round(float(f1_score(split.val[TARGET_COLUMN], pred_no_leak, pos_label=1, zero_division=0)), 4),
        },
    }
