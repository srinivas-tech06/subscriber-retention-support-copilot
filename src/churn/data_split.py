"""Deterministic three-way stratified train/validation/test split for churn modelling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.churn.feature_engineering import TARGET_COLUMN


RANDOM_STATE = 42


@dataclass(frozen=True)
class StratifiedSplit:
    """Container holding strictly separated train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any]


def create_stratified_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    random_state: int = RANDOM_STATE,
) -> StratifiedSplit:
    """Split df into 60% train, 20% validation, 20% test using two stratified splits."""
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in DataFrame.")

    remaining_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df[target_col],
        random_state=random_state,
    )
    train_df, val_df = train_test_split(
        remaining_df,
        test_size=0.25,
        stratify=remaining_df[target_col],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    summary = {
        "random_state": random_state,
        "train": {"rows": int(len(train_df)), "churners": int((train_df[target_col] == 1).sum())},
        "val": {"rows": int(len(val_df)), "churners": int((val_df[target_col] == 1).sum())},
        "test": {"rows": int(len(test_df)), "churners": int((test_df[target_col] == 1).sum())},
    }
    return StratifiedSplit(train=train_df, val=val_df, test=test_df, summary=summary)
