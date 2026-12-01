"""Leakage-free scikit-learn ColumnTransformer preprocessing pipeline."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.churn.feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a ColumnTransformer with median+scaler for numerics and mode+OHE for categoricals."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
    )


def inspect_preprocessing_fit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> dict[str, Any]:
    """Fit preprocessor on training rows only, verify zero NaNs, and report learned statistics."""
    feature_cols = list(numeric_features) + list(categorical_features)
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    x_train = preprocessor.fit_transform(train_df[feature_cols])
    x_val = preprocessor.transform(val_df[feature_cols])
    x_test = preprocessor.transform(test_df[feature_cols])

    for split_name, matrix in (("train", x_train), ("val", x_val), ("test", x_test)):
        if np.isnan(matrix).any():
            raise ValueError(f"Transformed {split_name} matrix contains NaN values.")

    num_pipe: Pipeline = preprocessor.named_transformers_["num"]
    imputer: SimpleImputer = num_pipe.named_steps["imputer"]
    scaler: StandardScaler = num_pipe.named_steps["scaler"]

    num_list = list(numeric_features)
    age_idx = num_list.index("age")
    tenure_idx = num_list.index("tenure_months")

    return {
        "transformed_feature_count": int(x_train.shape[1]),
        "transformed_feature_names": [str(n) for n in preprocessor.get_feature_names_out()],
        "median_age_train": float(imputer.statistics_[age_idx]),
        "tenure_mean_train": round(float(scaler.mean_[tenure_idx]), 4),
        "tenure_mean_full": round(float(full_df["tenure_months"].mean()), 4),
        "nan_count_train": int(np.isnan(x_train).sum()),
        "nan_count_val": int(np.isnan(x_val).sum()),
        "nan_count_test": int(np.isnan(x_test).sum()),
    }
