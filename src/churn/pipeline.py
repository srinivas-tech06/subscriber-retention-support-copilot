"""End-to-end reproducible Part B pipeline (python -m src.churn.pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.churn.baseline_models import run_baselines_and_overfitting
from src.churn.data_split import create_stratified_split
from src.churn.evaluation import evaluate_once_on_test, extract_explainability
from src.churn.feature_engineering import build_churn_features
from src.churn.leakage_experiment import run_leakage_experiment
from src.churn.model_persistence import persist_and_score
from src.churn.model_tuning import tune_models
from src.churn.preprocessing import inspect_preprocessing_fit
from src.churn.threshold_optimization import optimize_thresholds_on_validation


PART_B_RESULTS_PATH = Path("outputs/part_b_results.json")


def run_part_b(results_path: Path = PART_B_RESULTS_PATH) -> dict[str, Any]:
    """Execute the complete leakage-safe Part B churn modelling workflow."""
    # Step 1: Feature engineering up to 2026-03-31
    features_df, fe_summary = build_churn_features()

    # Step 2: Three-way stratified split (60% train / 20% val / 20% test)
    split = create_stratified_split(features_df)

    # Step 3: Diagnostic target-leakage experiment (train -> val only)
    leakage_summary = run_leakage_experiment(split)

    # Step 4: Verify preprocessing fit on training data only
    preprocessing_summary = inspect_preprocessing_fit(
        train_df=split.train,
        val_df=split.val,
        test_df=split.test,
        full_df=features_df,
    )

    # Step 5: Baselines, overfitting check, and depth sweep (train -> val)
    baseline_summary = run_baselines_and_overfitting(split)

    # Step 6: Cross-validation hyperparameter tuning (train only)
    tuning = tune_models(split)
    tuned_models = {
        "random_forest": tuning.rf_pipeline,
        "logistic_regression": tuning.lr_pipeline,
    }

    # Step 7: Validation-only cost-based threshold optimization & model selection
    threshold_summary = optimize_thresholds_on_validation(tuned_models, split)
    selected_model = threshold_summary["selected_model"]
    selected_threshold = threshold_summary["selected_threshold"]

    # Step 8: Freeze model & threshold, then evaluate once on untouched test set
    thresholds_by_model = {
        name: info["threshold"] for name, info in threshold_summary["best_by_model"].items()
    }
    test_summary = evaluate_once_on_test(
        models=tuned_models,
        thresholds=thresholds_by_model,
        selected_model=selected_model,
        split=split,
    )

    # Step 9: Explainability extraction
    explainability_summary = extract_explainability(
        rf_pipeline=tuning.rf_pipeline,
        lr_pipeline=tuning.lr_pipeline,
    )

    # Step 10: Persist selected pipeline, threshold metadata, and test scores
    persistence_summary = persist_and_score(
        selected_model_name=selected_model,
        selected_pipeline=tuned_models[selected_model],
        selected_threshold=selected_threshold,
        validation_cost_inr=threshold_summary["selected_validation_cost_inr"],
        tie_breaking_rule=threshold_summary["tie_breaking_rule"],
        split=split,
    )

    results = {
        "feature_engineering": fe_summary,
        "split": split.summary,
        "leakage_experiment": leakage_summary,
        "preprocessing": preprocessing_summary,
        "baselines_and_overfitting": baseline_summary,
        "tuning": tuning.summary,
        "threshold_optimization": threshold_summary,
        "test_evaluation": test_summary,
        "explainability": explainability_summary,
        "persistence": persistence_summary,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_part_b()
    print("Part B pipeline completed.")
    print("  Feature engineering rows:", out["feature_engineering"]["total_rows"])
    print("  Missing recency_days:", out["feature_engineering"]["missing_recency_days"])
    print("  Split:", out["split"])
    print("  Leakage exp:", out["leakage_experiment"])
    print(
        "  Preprocessing:",
        {
            "cols": out["preprocessing"]["transformed_feature_count"],
            "median_age": out["preprocessing"]["median_age_train"],
            "tenure_train": out["preprocessing"]["tenure_mean_train"],
            "tenure_full": out["preprocessing"]["tenure_mean_full"],
        },
    )
    print("  Selected model:", out["threshold_optimization"]["selected_model"])
    print("  Selected threshold:", out["threshold_optimization"]["selected_threshold"])
    print("  Selected val cost:", out["threshold_optimization"]["selected_validation_cost_inr"])
    print("  Test acceptance:", out["test_evaluation"]["acceptance_checks"])
