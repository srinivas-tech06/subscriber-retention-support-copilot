"""Automated test suite for Part B — Churn Prediction You Can Trust."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from src.churn.data_split import create_stratified_split
from src.churn.feature_engineering import (
    CATEGORICAL_FEATURES,
    CHURN_FEATURES_PATH,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    PRODUCTION_FEATURES,
    build_churn_features,
)
from src.churn.model_persistence import MODEL_OUTPUT_PATH, TEST_SCORES_OUTPUT_PATH, THRESHOLD_OUTPUT_PATH
from src.churn.pipeline import PART_B_RESULTS_PATH
from src.churn.preprocessing import inspect_preprocessing_fit
from src.churn.threshold_optimization import THRESHOLD_GRID, VALIDATION_CURVES_PATH


class TestPartBChurnPrediction(unittest.TestCase):
    """Validate Part B feature engineering, leakage controls, tuning, thresholds, and outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        if not PART_B_RESULTS_PATH.exists():
            raise unittest.SkipTest("Run python -m src.churn.pipeline before executing Part B tests.")
        cls.results = json.loads(PART_B_RESULTS_PATH.read_text(encoding="utf-8"))
        cls.features_df = pd.read_csv(CHURN_FEATURES_PATH)
        cls.split = create_stratified_split(cls.features_df)

    def test_modelling_table_and_class_balance(self) -> None:
        self.assertEqual(len(self.features_df), 2400)
        self.assertEqual(int((self.features_df["churned"] == 1).sum()), 514)
        self.assertEqual(int((self.features_df["churned"] == 0).sum()), 1886)
        self.assertEqual(len(NUMERIC_FEATURES), 12)
        self.assertEqual(len(CATEGORICAL_FEATURES), 4)
        for leak_col in LEAKAGE_COLUMNS:
            self.assertNotIn(leak_col, self.features_df.columns)
            self.assertNotIn(leak_col, PRODUCTION_FEATURES)

    def test_recharge_features_and_missing_recency(self) -> None:
        self.assertEqual(int(self.features_df["recency_days"].isna().sum()), 76)
        self.assertTrue((self.features_df["n_success_6m"] >= 0).all())
        self.assertTrue((self.features_df["n_failed_6m"] >= 0).all())
        # Verify subscribers with 0 successful recharges have NaN recency_days
        zero_succ = self.features_df["n_success_6m"] == 0
        self.assertEqual(int(zero_succ.sum()), 76)
        self.assertTrue(self.features_df.loc[zero_succ, "recency_days"].isna().all())
        # Spot-check TP00010 against clean recharges
        tp10 = self.features_df.loc[self.features_df["subscriber_id"] == "TP00010"].iloc[0]
        self.assertEqual(int(tp10["n_success_6m"]), 5)
        self.assertEqual(int(tp10["recency_days"]), 18)  # 2026-03-31 minus 2026-03-13

    def test_stratified_split_sizes_and_counts(self) -> None:
        self.assertEqual(len(self.split.train), 1440)
        self.assertEqual(int((self.split.train["churned"] == 1).sum()), 308)
        self.assertEqual(len(self.split.val), 480)
        self.assertEqual(int((self.split.val["churned"] == 1).sum()), 103)
        self.assertEqual(len(self.split.test), 480)
        self.assertEqual(int((self.split.test["churned"] == 1).sum()), 103)
        # Ensure splits are disjoint by subscriber_id
        train_ids = set(self.split.train["subscriber_id"])
        val_ids = set(self.split.val["subscriber_id"])
        test_ids = set(self.split.test["subscriber_id"])
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)

    def test_preprocessing_fit_on_train_only_and_zero_nans(self) -> None:
        prep = inspect_preprocessing_fit(self.split.train, self.split.val, self.split.test, self.features_df)
        self.assertEqual(prep["transformed_feature_count"], 31)
        self.assertEqual(prep["median_age_train"], 38.0)
        self.assertNotEqual(prep["tenure_mean_train"], prep["tenure_mean_full"])
        self.assertEqual(prep["nan_count_train"], 0)
        self.assertEqual(prep["nan_count_val"], 0)
        self.assertEqual(prep["nan_count_test"], 0)

    def test_grid_search_configuration(self) -> None:
        tuning = self.results["tuning"]
        self.assertEqual(tuning["cv_splits"], 5)
        self.assertEqual(tuning["logistic_regression"]["n_candidates"], 5)
        self.assertEqual(tuning["logistic_regression"]["total_fits"], 25)
        self.assertEqual(tuning["random_forest"]["n_candidates"], 45)
        self.assertEqual(tuning["random_forest"]["total_fits"], 225)

    def test_threshold_search_and_validation_only_selection(self) -> None:
        self.assertEqual(len(THRESHOLD_GRID), 17)
        self.assertEqual(THRESHOLD_GRID[0], 0.10)
        self.assertEqual(THRESHOLD_GRID[-1], 0.90)
        curves_df = pd.read_csv(VALIDATION_CURVES_PATH)
        self.assertEqual(len(curves_df), 34)  # 17 thresholds x 2 models

        thr_meta = json.loads(THRESHOLD_OUTPUT_PATH.read_text(encoding="utf-8"))
        sel_model = thr_meta["selected_model"]
        sel_curve = curves_df.loc[curves_df["model"] == sel_model]
        min_cost = int(sel_curve["total_cost_inr"].min())
        self.assertEqual(thr_meta["validation_cost_inr"], min_cost)
        # Check selected model actually achieved lowest validation cost across both models
        overall_min = int(curves_df["total_cost_inr"].min())
        self.assertEqual(min_cost, overall_min)

    def test_test_scores_and_model_reload_equality(self) -> None:
        scores_df = pd.read_csv(TEST_SCORES_OUTPUT_PATH)
        self.assertEqual(len(scores_df), 480)
        self.assertEqual(list(scores_df.columns), ["subscriber_id", "churn_probability", "churned"])
        self.assertEqual(scores_df["subscriber_id"].nunique(), 480)
        self.assertEqual(int(scores_df["churn_probability"].isna().sum()), 0)
        self.assertTrue((scores_df["churn_probability"] >= 0.0).all())
        self.assertTrue((scores_df["churn_probability"] <= 1.0).all())
        self.assertTrue(scores_df["subscriber_id"].equals(self.split.test["subscriber_id"]))
        self.assertTrue(scores_df["churned"].equals(self.split.test["churned"]))

        reloaded_model = joblib.load(MODEL_OUTPUT_PATH)
        reloaded_probs = np.round(reloaded_model.predict_proba(self.split.test[PRODUCTION_FEATURES])[:, 1], 6)
        self.assertTrue(np.array_equal(reloaded_probs, scores_df["churn_probability"].to_numpy()))

    def test_selected_model_meets_acceptance_bars(self) -> None:
        checks = self.results["test_evaluation"]["acceptance_checks"]
        self.assertTrue(checks["cost_passed"], f"Cost check failed: {checks}")
        self.assertTrue(checks["recall_passed"], f"Recall check failed: {checks}")
        self.assertTrue(checks["f1_passed"], f"F1 check failed: {checks}")
        self.assertTrue(checks["all_passed"])


if __name__ == "__main__":
    unittest.main()
