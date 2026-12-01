"""Final test-set evaluation, policy comparison, and model explainability."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline

from src.churn.data_split import StratifiedSplit
from src.churn.feature_engineering import PRODUCTION_FEATURES, TARGET_COLUMN
from src.churn.threshold_optimization import FN_COST_INR, FP_COST_INR, compute_cost_metrics


MAX_ACCEPTABLE_COST_FACTOR = 0.60
MIN_ACCEPTABLE_RECALL = 0.55
MIN_ACCEPTABLE_F1 = 0.50


def evaluate_once_on_test(
    models: dict[str, Pipeline],
    thresholds: dict[str, float],
    selected_model: str,
    split: StratifiedSplit,
) -> dict[str, Any]:
    """Evaluate tuned models once on the untouched test set using validation-selected thresholds."""
    x_test = split.test[PRODUCTION_FEATURES]
    y_test = split.test[TARGET_COLUMN].to_numpy()

    n_test_churners = int((y_test == 1).sum())
    n_test_non_churners = int((y_test == 0).sum())

    policy_no_action_cost = FN_COST_INR * n_test_churners
    policy_offer_all_cost = FP_COST_INR * n_test_non_churners
    cost_limit = int(round(MAX_ACCEPTABLE_COST_FACTOR * policy_no_action_cost))

    test_metrics: dict[str, dict[str, Any]] = {}
    for model_name, pipeline in models.items():
        probs = pipeline.predict_proba(x_test)[:, 1]
        metrics = compute_cost_metrics(y_test, probs, threshold=thresholds[model_name])
        test_metrics[model_name] = metrics

    sel = test_metrics[selected_model]
    acceptance_checks = {
        "cost_limit_inr": cost_limit,
        "cost_passed": sel["total_cost_inr"] <= cost_limit,
        "recall_passed": sel["recall"] >= MIN_ACCEPTABLE_RECALL,
        "f1_passed": sel["f1"] >= MIN_ACCEPTABLE_F1,
    }
    acceptance_checks["all_passed"] = (
        acceptance_checks["cost_passed"]
        and acceptance_checks["recall_passed"]
        and acceptance_checks["f1_passed"]
    )

    return {
        "test_churners": n_test_churners,
        "test_non_churners": n_test_non_churners,
        "reference_policies": {
            "no_action_cost_inr": policy_no_action_cost,
            "offer_everyone_cost_inr": policy_offer_all_cost,
        },
        "models": test_metrics,
        "selected_model": selected_model,
        "acceptance_checks": acceptance_checks,
    }


def extract_explainability(
    rf_pipeline: Pipeline,
    lr_pipeline: Pipeline,
    top_k: int = 5,
) -> dict[str, Any]:
    """Extract Random Forest top feature importances and Logistic Regression coefficients."""
    rf_pre = rf_pipeline.named_steps["preprocessor"]
    rf_clf = rf_pipeline.named_steps["classifier"]
    rf_names = [str(n) for n in rf_pre.get_feature_names_out()]
    rf_pairs = sorted(
        zip(rf_names, rf_clf.feature_importances_),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    rf_top = [
        {"feature": name, "importance": round(float(val), 4)}
        for name, val in rf_pairs[:top_k]
    ]

    lr_pre = lr_pipeline.named_steps["preprocessor"]
    lr_clf = lr_pipeline.named_steps["classifier"]
    lr_names = [str(n) for n in lr_pre.get_feature_names_out()]
    lr_coefs = {
        name: round(float(coef), 4)
        for name, coef in zip(lr_names, lr_clf.coef_[0])
    }
    lr_sorted = sorted(
        [{"feature": name, "coefficient": coef} for name, coef in lr_coefs.items()],
        key=lambda item: abs(item["coefficient"]),
        reverse=True,
    )

    return {
        "random_forest_top_importances": rf_top,
        "logistic_regression_key_coefficients": {
            key: lr_coefs.get(f"num__{key}")
            for key in ("support_calls_90d", "tenure_months", "n_failed_6m", "recency_days", "hours_watched_per_week")
        },
        "logistic_regression_top_by_abs_coef": lr_sorted[:10],
    }
