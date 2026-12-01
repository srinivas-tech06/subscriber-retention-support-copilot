"""End-to-end reproducible runner for Part A (Audit, Clean, Store, Query)."""

from __future__ import annotations

from typing import Any

from src.data_foundation.audit import run_audit
from src.data_foundation.clean_plans import clean_plans
from src.data_foundation.clean_recharges import clean_recharges
from src.data_foundation.clean_subscribers import clean_subscribers
from src.data_foundation.database import build_database
from src.data_foundation.run_queries import run_all_queries


def run_part_a() -> dict[str, Any]:
    """Execute the full Part A pipeline in deterministic order."""
    audit_report = run_audit()
    _, subs_summary = clean_subscribers()
    _, rech_summary = clean_recharges()
    _, plans_summary = clean_plans()
    db_summary = build_database()
    sql_results = run_all_queries()
    return {
        "audit": audit_report,
        "clean_subscribers": subs_summary,
        "clean_recharges": rech_summary,
        "clean_plans": plans_summary,
        "database": db_summary,
        "sql_results": sql_results,
    }


if __name__ == "__main__":
    summary = run_part_a()
    print("Part A pipeline completed successfully.")
    print("  Clean subscribers:", summary["clean_subscribers"]["clean_rows"])
    print("  Clean recharges:", summary["clean_recharges"]["clean_rows"])
    print("  Clean plans:", summary["clean_plans"]["clean_rows"])
    print("  SQLite table counts:", summary["database"]["table_counts"])
    print("  Q2 never recharged:", summary["sql_results"]["q2_never_recharged"])
    print("  Q4 final running total:", summary["sql_results"]["q4_running_total_tp00010"]["final_running_total_inr"])
