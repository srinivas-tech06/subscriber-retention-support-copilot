"""Baseline models, unrestricted tree overfitting check, and depth sweep."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.churn.data_split import RANDOM_STATE, StratifiedSplit
from src.churn.feature_engineering import PRODUCTION_FEATURES, TARGET_COLUMN
from src.churn.preprocessing import build_preprocessor


def run_baselines_and_overfitting(
    split: StratifiedSplit,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run majority baseline, logistic regression, unrestricted trees, and depth sweep 1..10."""
    x_train = split.train[PRODUCTION_FEATURES]
    y_train = split.train[TARGET_COLUMN]
    x_val = split.val[PRODUCTION_FEATURES]
    y_val = split.val[TARGET_COLUMN]

    # 1. Majority-class baseline (predict all stay = 0)
    maj_pred = np.zeros(len(y_val), dtype=int)
    majority_baseline = {
        "accuracy": round(float(accuracy_score(y_val, maj_pred)), 4),
        "churn_f1": round(float(f1_score(y_val, maj_pred, pos_label=1, zero_division=0)), 4),
    }

    # 2. Logistic Regression
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_pipe.fit(x_train, y_train)
    lr_val_pred = lr_pipe.predict(x_val)
    logistic_regression = {
        "accuracy": round(float(accuracy_score(y_val, lr_val_pred)), 4),
        "precision": round(float(precision_score(y_val, lr_val_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, lr_val_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, lr_val_pred, pos_label=1, zero_division=0)), 4),
    }

    # 3. Unrestricted Decision Tree and Random Forest
    unrestricted_results: dict[str, dict[str, float]] = {}
    for label, clf in (
        ("decision_tree", DecisionTreeClassifier(random_state=random_state)),
        ("random_forest", RandomForestClassifier(n_estimators=100, random_state=random_state)),
    ):
        pipe = Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(x_train, y_train)
        train_acc = accuracy_score(y_train, pipe.predict(x_train))
        val_f1 = f1_score(y_val, pipe.predict(x_val), pos_label=1, zero_division=0)
        unrestricted_results[label] = {
            "train_accuracy": round(float(train_acc), 4),
            "val_f1": round(float(val_f1), 4),
        }

    # 4. Decision Tree depth sweep (max_depth = 1..10)
    depth_sweep: list[dict[str, Any]] = []
    for depth in range(1, 11):
        dt_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", DecisionTreeClassifier(max_depth=depth, random_state=random_state)),
            ]
        )
        dt_pipe.fit(x_train, y_train)
        train_acc = accuracy_score(y_train, dt_pipe.predict(x_train))
        val_f1 = f1_score(y_val, dt_pipe.predict(x_val), pos_label=1, zero_division=0)
        depth_sweep.append(
            {
                "max_depth": depth,
                "train_accuracy": round(float(train_acc), 4),
                "val_f1": round(float(val_f1), 4),
            }
        )

    return {
        "majority_baseline": majority_baseline,
        "logistic_regression": logistic_regression,
        "unrestricted": unrestricted_results,
        "depth_sweep": depth_sweep,
    }
