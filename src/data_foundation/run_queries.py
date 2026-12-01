"""Execute and verify Part A analytical SQL queries from sql/queries.sql against data/tataplay.db."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.data_foundation.database import DB_PATH, get_connection


QUERIES_SQL_PATH = Path("sql/queries.sql")
CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")
CLEAN_RECHARGES_PATH = Path("data/clean/recharges.csv")
CLEAN_PLANS_PATH = Path("data/clean/plans.csv")
SQL_OUTPUT_PATH = Path("outputs/part_a_sql_results.json")


def load_named_queries(sql_path: Path = QUERIES_SQL_PATH) -> dict[str, str]:
    """Parse sql/queries.sql into a mapping of query identifiers (Q1..Q4) to SQL statements."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL queries file not found: {sql_path}")

    content = sql_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?=^--\s*Q\d+:)", content, flags=re.MULTILINE)
    queries: dict[str, str] = {}
    for block in blocks:
        stripped = block.strip()
        if not stripped:
            continue
        match = re.match(r"^--\s*(Q\d+):", stripped)
        if match:
            q_id = match.group(1)
            sql_body = "\n".join(
                line for line in stripped.splitlines() if not line.strip().startswith("--")
            ).strip()
            queries[q_id] = sql_body
    expected_keys = {"Q1", "Q2", "Q3", "Q4"}
    if set(queries.keys()) != expected_keys:
        raise ValueError(f"Expected queries {sorted(expected_keys)}, found {sorted(queries.keys())}")
    return queries


def verify_q1_with_pandas(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    recharges_path: Path = CLEAN_RECHARGES_PATH,
    plans_path: Path = CLEAN_PLANS_PATH,
    plan_name: str = "Premium",
) -> dict[str, Any]:
    """Independently compute Q1 metrics for one plan using pandas groupby."""
    subs = pd.read_csv(subscribers_path, usecols=["subscriber_id", "plan_id"])
    rech = pd.read_csv(recharges_path, usecols=["subscriber_id", "amount_inr", "status"])
    plans = pd.read_csv(plans_path, usecols=["plan_id", "plan_name"])

    merged = (
        rech.loc[rech["status"] == "success"]
        .merge(subs, on="subscriber_id", how="inner")
        .merge(plans, on="plan_id", how="inner")
    )
    grouped = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            subscriber_count=("subscriber_id", "nunique"),
        )
    )
    row = grouped.loc[grouped["plan_name"] == plan_name]
    if row.empty:
        raise ValueError(f"Plan {plan_name!r} not found in pandas Q1 verification.")
    rec = row.iloc[0]
    return {
        "plan_name": str(rec["plan_name"]),
        "revenue_inr": int(rec["revenue_inr"]),
        "avg_recharge_inr": round(float(rec["avg_recharge_inr"]), 2),
        "subscriber_count": int(rec["subscriber_count"]),
    }


def run_all_queries(
    db_path: Path = DB_PATH,
    sql_path: Path = QUERIES_SQL_PATH,
    output_path: Path = SQL_OUTPUT_PATH,
) -> dict[str, Any]:
    """Execute Q1–Q4 from sql/queries.sql on SQLite and return structured verification results."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    queries = load_named_queries(sql_path)
    conn = get_connection(db_path)
    try:
        q1_df = pd.read_sql_query(queries["Q1"], conn)
        q2_df = pd.read_sql_query(queries["Q2"], conn)
        q3_df = pd.read_sql_query(queries["Q3"], conn)
        q4_df = pd.read_sql_query(queries["Q4"], conn)

        # Also demonstrate parameterized query execution for subscriber lookup in Q4
        q4_param_rows = conn.execute(
            """
            SELECT
                recharge_id,
                subscriber_id,
                recharge_date,
                amount_inr,
                SUM(amount_inr) OVER (ORDER BY recharge_date ASC, recharge_id ASC) AS running_total_inr
            FROM recharges
            WHERE subscriber_id = ?
              AND status = ?
            ORDER BY recharge_date ASC, recharge_id ASC;
            """,
            ("TP00010", "success"),
        ).fetchall()
    finally:
        conn.close()

    q1_pandas_premium = verify_q1_with_pandas(plan_name="Premium")

    q2_total = int(len(q2_df))
    q2_tenure_zero = int((q2_df["tenure_months"] == 0).sum())

    q3_rank1_counts = (
        q3_df.loc[q3_df["rnk"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .sort_index()
        .to_dict()
    )
    q3_rownum1_counts = (
        q3_df.loc[q3_df["row_num"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .sort_index()
        .to_dict()
    )
    q3_kolkata_top4 = q3_df.loc[q3_df["city"] == "Kolkata"].head(4).to_dict(orient="records")

    q4_records = q4_df.to_dict(orient="records")
    q4_param_matches = len(q4_param_rows) == len(q4_records) and (
        int(q4_param_rows[-1]["running_total_inr"]) == int(q4_records[-1]["running_total_inr"])
        if q4_records
        else False
    )

    results = {
        "q1_revenue_by_plan": q1_df.to_dict(orient="records"),
        "q1_pandas_verification_premium": q1_pandas_premium,
        "q2_never_recharged": {
            "total_subscribers": q2_total,
            "tenure_zero_subscribers": q2_tenure_zero,
        },
        "q3_city_rankings": {
            "rank_1_counts_by_city": {k: int(v) for k, v in q3_rank1_counts.items()},
            "row_number_1_counts_by_city": {k: int(v) for k, v in q3_rownum1_counts.items()},
            "kolkata_top_4": q3_kolkata_top4,
        },
        "q4_running_total_tp00010": {
            "row_count": len(q4_records),
            "final_running_total_inr": int(q4_records[-1]["running_total_inr"]) if q4_records else 0,
            "parameterized_query_matches": q4_param_matches,
            "rows": q4_records,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_all_queries()
    print("=== Q1: Revenue by Plan ===")
    for r in res["q1_revenue_by_plan"]:
        print(f"  {r['plan_name']:<14} revenue={r['revenue_inr']} avg={r['avg_recharge_inr']} subs={r['subscriber_count']}")
    print("Q1 pandas check (Premium):", res["q1_pandas_verification_premium"])

    print("\n=== Q2: Never Successfully Recharged ===")
    print(" ", res["q2_never_recharged"])

    print("\n=== Q3: City Rankings ===")
    print("  RANK()=1 counts:", res["q3_city_rankings"]["rank_1_counts_by_city"])
    print("  ROW_NUMBER()=1 counts:", res["q3_city_rankings"]["row_number_1_counts_by_city"])
    print("  Kolkata top 4:")
    for r in res["q3_city_rankings"]["kolkata_top_4"]:
        print(f"    {r}")

    print("\n=== Q4: Running Total TP00010 ===")
    print("  row_count:", res["q4_running_total_tp00010"]["row_count"])
    print("  final_running_total_inr:", res["q4_running_total_tp00010"]["final_running_total_inr"])
    for r in res["q4_running_total_tp00010"]["rows"]:
        print(f"    {r}")
