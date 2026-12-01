"""End-to-end reproducible Part D pipeline (python -m src.support.pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.support.copilot import run_retention_briefs
from src.support.llm_demos import run_llm_client_demos
from src.support.policy_rag import evaluate_policy_rag
from src.support.ticket_classifier import run_ticket_classification
from src.support.ticket_extractor import run_ticket_extraction


PART_D_RESULTS_PATH = Path("outputs/part_d_results.json")


def run_part_d(results_path: Path = PART_D_RESULTS_PATH) -> dict[str, Any]:
    """Execute Tasks 1–5 of Part D and persist outputs/part_d_results.json."""
    task1 = run_llm_client_demos()
    task2 = run_ticket_classification()
    task3 = run_ticket_extraction()
    task4 = evaluate_policy_rag()
    task5 = run_retention_briefs()

    results = {
        "task1_llm_client": task1,
        "task2_classification": task2,
        "task3_extraction": task3,
        "task4_policy_rag": task4,
        "task5_retention_briefs": task5,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_part_d()
    print("Part D pipeline completed.")
    print("  Task 1:", out["task1_llm_client"])
    print("  Task 2:", out["task2_classification"]["metrics_by_mode"])
    print("  Task 3 outcomes:", out["task3_extraction"]["outcome_counts"])
    print(
        "  Task 4 (400/60):",
        {
            "total_chunks": out["task4_policy_rag"]["chunk_400_60"]["total_chunks"],
            "top3": out["task4_policy_rag"]["chunk_400_60"]["top3_file_hits"],
            "top1": out["task4_policy_rag"]["chunk_400_60"]["top1_file_hits"],
            "kw_top1": out["task4_policy_rag"]["chunk_400_60"]["keyword_baseline_top1_hits"],
            "threshold": out["task4_policy_rag"]["chunk_400_60"]["calibrated_threshold"],
            "grounded_hits": out["task4_policy_rag"]["chunk_400_60"]["grounded_fact_hits"],
            "fallback_hits": out["task4_policy_rag"]["chunk_400_60"]["unanswerable_fallback_hits"],
        },
    )
    print("  Task 4 (200/30):", out["task4_policy_rag"]["chunk_200_30_ablation"])
    print(
        "  Task 5:",
        {
            "valid_briefs": out["task5_retention_briefs"]["valid_briefs_count"],
            "risk_bands": out["task5_retention_briefs"]["risk_band_counts"],
            "actions": out["task5_retention_briefs"]["recommended_action_counts"],
        },
    )
