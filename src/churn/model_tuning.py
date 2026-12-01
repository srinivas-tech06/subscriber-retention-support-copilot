"""Stratified 5-fold cross-validation hyperparameter tuning on training data only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.churn.data_split import RANDOM_STATE, StratifiedSplit
from src.churn.feature_engineering import PRODUCTION_FEATURES, TARGET_COLUMN
from src.churn.preprocessing import build_preprocessor


@dataclass
class TuningResult:
    """Container for tuned Logistic Regression and Random Forest estimators and CV metrics."""

    lr_pipeline: Pipeline
    rf_pipeline: Pipeline
    summary: dict[str, Any]


def _extract_cv_summary(search: GridSearchCV, n_splits: int) -> dict[str, Any]:
    """Compute grid-search size and best-candidate mean/std directly from cv_results_."""
    results = search.cv_results_
    best_idx = int(search.best_index_)
    n_candidates = len(results["params"])
    per_candidate = []
    for idx in range(n_candidates):
        per_candidate.append(
            {
                "params": results["params"][idx],
                "mean_test_f1": round(float(results["mean_test_score"][idx]), 4),
                "std_test_f1": round(float(results["std_test_score"][idx]), 4),
                "rank": int(results["rank_test_score"][idx]),
            }
        )
    return {
        "n_candidates": n_candidates,
        "n_splits": n_splits,
        "total_fits": n_candidates * n_splits,
        "best_params": dict(search.best_params_),
        "best_mean_f1": round(float(results["mean_test_score"][best_idx]), 4),
        "best_std_f1": round(float(results["std_test_score"][best_idx]), 4),
        "candidates": per_candidate,
    }


def tune_models(
    split: StratifiedSplit,
    random_state: int = RANDOM_STATE,
    n_splits: int = 5,
) -> TuningResult:
    """Run StratifiedKFold GridSearchCV for Logistic Regression and Random Forest on training data only."""
    x_train = split.train[PRODUCTION_FEATURES]
    y_train = split.train[TARGET_COLUMN]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # 7.1 Logistic Regression Grid
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_grid = GridSearchCV(
        estimator=lr_pipe,
        param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=1,
    )
    lr_grid.fit(x_train, y_train)
    lr_summary = _extract_cv_summary(lr_grid, n_splits=n_splits)

    # 7.2 Random Forest Grid
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(random_state=random_state)),
        ]
    )
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid={
            "classifier__n_estimators": [50, 100, 150],
            "classifier__max_depth": [3, 4, 5, 6, 8],
            "classifier__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=1,
    )
    rf_grid.fit(x_train, y_train)
    rf_summary = _extract_cv_summary(rf_grid, n_splits=n_splits)

    return TuningResult(
        lr_pipeline=lr_grid.best_estimator_,
        rf_pipeline=rf_grid.best_estimator_,
        summary={
            "cv_splits": n_splits,
            "logistic_regression": lr_summary,
            "random_forest": rf_summary,
        },
    )
