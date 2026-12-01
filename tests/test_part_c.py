"""Automated test suite for Part C — Segments, Spend Model, and Revenue at Risk."""

from __future__ import annotations

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from src.analytics.collinearity import COLLINEARITY_COLUMNS
from src.analytics.pipeline import PART_C_RESULTS_PATH
from src.analytics.revenue_at_risk import PRIORITY_COLUMNS, RETENTION_PRIORITY_PATH, TEST_SCORES_PATH
from src.analytics.segment_profiling import NEW_SUBSCRIBER_SAMPLE, SEGMENTS_OUTPUT_PATH
from src.analytics.segmentation import CLUSTER_FEATURES, K_RANGE, SEGMENTATION_MODEL_PATH
from src.analytics.spend_model import ALPHA_GRID, SPEND_FEATURES


class TestPartCAnalytics(unittest.TestCase):
    """Validate Part C clustering, profiling, spend regression, stability, and revenue at risk."""

    @classmethod
    def setUpClass(cls) -> None:
        if not PART_C_RESULTS_PATH.exists():
            raise unittest.SkipTest("Run python -m src.analytics.pipeline before executing Part C tests.")
        cls.results = json.loads(PART_C_RESULTS_PATH.read_text(encoding="utf-8"))

    def test_segmentation_outputs_and_features(self) -> None:
        seg = self.results["segmentation"]
        self.assertEqual(seg["features"], ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"])
        self.assertNotIn("churned", seg["features"])
        self.assertNotIn("subscriber_id", seg["features"])
        self.assertNotIn("next_cycle_recharge_inr", seg["features"])
        self.assertEqual([row["k"] for row in seg["k_sweep"]], K_RANGE)

        segs_df = pd.read_csv(SEGMENTS_OUTPUT_PATH)
        self.assertEqual(len(segs_df), 2400)
        self.assertEqual(list(segs_df.columns), ["subscriber_id", "segment_id", "segment_name"])
        self.assertEqual(segs_df["subscriber_id"].nunique(), 2400)
        self.assertEqual(int(segs_df["segment_id"].isna().sum()), 0)
        self.assertEqual(int(segs_df["segment_name"].isna().sum()), 0)

        # Verify every segment_id maps uniquely to a single segment_name
        mapping = segs_df[["segment_id", "segment_name"]].drop_duplicates()
        self.assertEqual(len(mapping), seg["final_k"])

    def test_manual_centroid_assignment_matches_kmeans_predict(self) -> None:
        artifacts = joblib.load(SEGMENTATION_MODEL_PATH)
        scaler = artifacts["scaler"]
        kmeans = artifacts["kmeans"]

        vec = np.array([[NEW_SUBSCRIBER_SAMPLE[c] for c in CLUSTER_FEATURES]], dtype=float)
        scaled = scaler.transform(vec)
        distances = np.linalg.norm(kmeans.cluster_centers_ - scaled[0], axis=1)
        manual_idx = int(np.argmin(distances))
        sklearn_idx = int(kmeans.predict(scaled)[0])
        self.assertEqual(manual_idx, sklearn_idx)

        manual_info = self.results["profiling"]["manual_assignment"]
        self.assertTrue(manual_info["manual_matches_sklearn"])
        self.assertEqual(manual_info["nearest_segment_id"], sklearn_idx)

    def test_collinearity_threshold_filtering(self) -> None:
        coll = self.results["collinearity"]
        self.assertEqual(coll["columns"], COLLINEARITY_COLUMNS)
        pair_names = {(p["feature_1"], p["feature_2"]) for p in coll["high_correlation_pairs"]}
        for pair in coll["high_correlation_pairs"]:
            self.assertGreater(abs(pair["correlation"]), 0.9)
        self.assertNotIn(("sports_hours_per_week", "channels_watched"), pair_names)

    def test_spend_models_and_lasso_coefficients(self) -> None:
        spend = self.results["spend_models"]
        self.assertEqual(spend["eligible_rows"], 1886)
        self.assertEqual(spend["train_rows"], 1508)
        self.assertEqual(spend["test_rows"], 378)
        self.assertEqual(spend["features"], SPEND_FEATURES)
        self.assertEqual(spend["alpha_grid"], ALPHA_GRID)
        self.assertEqual(len(spend["lasso_coefficients"]), 7)
        for model_name in ("linear_regression", "ridge", "lasso"):
            self.assertGreater(spend["models"][model_name]["test_r2"], 0.98)

    def test_stability_experiment_ddof_zero(self) -> None:
        stab = self.results["stability_experiment"]
        self.assertEqual(stab["ddof"], 0)
        lin_coefs = stab["linear_regression"]["coefficients"]
        ridge_coefs = stab["ridge_alpha_30"]["coefficients"]
        self.assertEqual(len(lin_coefs), 5)
        self.assertEqual(len(ridge_coefs), 5)
        self.assertAlmostEqual(
            stab["linear_regression"]["population_std"],
            float(np.std(lin_coefs, ddof=0)),
            places=2,
        )
        self.assertLess(stab["ridge_alpha_30"]["population_std"], stab["linear_regression"]["population_std"])

    def test_revenue_at_risk_and_top_15_priority(self) -> None:
        rar = self.results["revenue_at_risk"]
        self.assertEqual(rar["scored_test_subscribers"], 480)
        self.assertGreaterEqual(rar["top_15_actual_churners"], 9)

        test_scores_df = pd.read_csv(TEST_SCORES_PATH)
        self.assertEqual(len(test_scores_df), 480)

        priority_df = pd.read_csv(RETENTION_PRIORITY_PATH)
        self.assertEqual(len(priority_df), 15)
        self.assertEqual(list(priority_df.columns), PRIORITY_COLUMNS)
        self.assertEqual(priority_df["subscriber_id"].nunique(), 15)
        self.assertFalse(priority_df.isna().any().any())
        # Verify descending sort order
        rars = priority_df["revenue_at_risk_inr"].to_numpy()
        self.assertTrue(np.all(rars[:-1] >= rars[1:]))
        # Verify formula consistency
        expected_rar = np.round(
            priority_df["churn_probability"] * priority_df["predicted_next_recharge_inr"],
            2,
        )
        self.assertTrue(np.allclose(priority_df["revenue_at_risk_inr"], expected_rar, atol=0.02))


if __name__ == "__main__":
    unittest.main()
