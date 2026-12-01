"""End-to-end reproducible Part C pipeline (python -m src.analytics.pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.analytics.collinearity import analyze_collinearity
from src.analytics.revenue_at_risk import compute_revenue_at_risk
from src.analytics.segment_profiling import profile_and_assign_segments
from src.analytics.segmentation import run_segmentation
from src.analytics.spend_model import train_spend_models
from src.analytics.stability_experiment import run_stability_experiment


PART_C_RESULTS_PATH = Path("outputs/part_c_results.json")


def run_part_c(results_path: Path = PART_C_RESULTS_PATH) -> dict[str, Any]:
    """Execute the complete Part C segmentation, spend modelling, stability, and revenue-at-risk workflow."""
    seg_res = run_segmentation()
    profiling_summary = profile_and_assign_segments(seg_res)
    collinearity_summary = analyze_collinearity()
    spend_res = train_spend_models()
    stability_summary = run_stability_experiment(
        x_train=spend_res.x_train,
        y_train=spend_res.y_train,
    )
    rar_summary = compute_revenue_at_risk(ridge_pipeline=spend_res.ridge_pipeline)

    results = {
        "segmentation": seg_res.summary,
        "profiling": profiling_summary,
        "collinearity": collinearity_summary,
        "spend_models": spend_res.summary,
        "stability_experiment": stability_summary,
        "revenue_at_risk": rar_summary,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_part_c()
    print("Part C pipeline completed.")
    print("  K=2..8 summary:", out["segmentation"]["k_sweep"])
    print("  Final K:", out["segmentation"]["final_k"])
    print("  Manual assignment:", out["profiling"]["manual_assignment"])
    print("  High corr pairs (>0.9):", out["collinearity"]["high_correlation_pairs"])
    print("  Spend models:", out["spend_models"]["models"])
    print("  Lasso zero features:", out["spend_models"]["lasso_zero_features"])
    print("  Stability:", out["stability_experiment"])
    print(
        "  Top 15 RAR:",
        {
            "sum_inr": out["revenue_at_risk"]["top_15_revenue_at_risk_sum_inr"],
            "actual_churners": out["revenue_at_risk"]["top_15_actual_churners"],
            "churn_rate_pct": out["revenue_at_risk"]["top_15_actual_churn_rate_pct"],
        },
    )
