"""Verification test suite for Part A — Data Foundation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sqlite3
import unittest

import pandas as pd

from src.data_foundation.audit import run_audit
from src.data_foundation.clean_plans import clean_plans
from src.data_foundation.clean_recharges import clean_recharges
from src.data_foundation.clean_subscribers import clean_subscribers
from src.data_foundation.database import DB_PATH, build_database
from src.data_foundation.run_queries import run_all_queries


GENERATE_DATA_SHA256 = "488EF67F81BC6129DF8AFD788EA3FFCFBBF47C9A584BDAE4C7505617E521D7AA"
MOCK_LLM_SHA256 = "479540E09BA63011A2E603B32583AACB0339210C264BE0295A0B296B809D3FFB"


class TestPartADataFoundation(unittest.TestCase):
    """Validate immutability, auditing, cleaning, SQLite persistence, and SQL checkpoints."""

    def test_immutable_source_hashes(self) -> None:
        gen_hash = hashlib.sha256(Path("generate_data.py").read_bytes()).hexdigest().upper()
        mock_hash = hashlib.sha256(Path("mock_llm.py").read_bytes()).hexdigest().upper()
        self.assertEqual(gen_hash, GENERATE_DATA_SHA256)
        self.assertEqual(mock_hash, MOCK_LLM_SHA256)

    def test_raw_audit_checkpoints(self) -> None:
        report = run_audit()
        sub_cp = report["subscribers"]["checkpoints"]
        self.assertEqual(sub_cp["total_rows"], 2415)
        self.assertEqual(sub_cp["exact_duplicate_rows"], 15)
        self.assertEqual(sub_cp["distinct_subscriber_id"], 2400)
        self.assertEqual(sub_cp["blank_age"], 99)
        self.assertEqual(sub_cp["age_outside_10_100"], 6)
        self.assertEqual(sub_cp["blank_payment_mode"], 116)
        self.assertEqual(sub_cp["distinct_raw_city_spellings"], 22)
        self.assertEqual(sub_cp["distinct_raw_auto_renew_spellings"], 6)
        self.assertEqual(sub_cp["blank_next_cycle_recharge_inr"], 516)

        rec_cp = report["recharges"]["checkpoints"]
        self.assertEqual(rec_cp["total_rows"], 13055)
        self.assertEqual(rec_cp["exact_duplicate_rows"], 60)
        self.assertEqual(rec_cp["distinct_recharge_id"], 12995)
        self.assertEqual(rec_cp["non_numeric_amount_inr"], 366)
        self.assertEqual(rec_cp["distinct_raw_status_spellings"], 6)
        self.assertEqual(rec_cp["orphan_subscriber_ids_absent_from_subscribers"], 10)

    def test_clean_subscribers_checkpoints(self) -> None:
        _, stats = clean_subscribers()
        self.assertEqual(stats["clean_rows"], 2400)
        self.assertEqual(
            stats["city_counts"],
            {
                "Mumbai": 524,
                "Delhi": 436,
                "Chennai": 391,
                "Bengaluru": 386,
                "Hyderabad": 262,
                "Pune": 245,
                "Kolkata": 156,
            },
        )
        self.assertEqual(stats["auto_renew_counts"], {"No": 1355, "Yes": 1045})
        self.assertEqual(stats["missing_counts"]["age"], 104)
        self.assertEqual(stats["missing_counts"]["payment_mode"], 114)
        self.assertEqual(stats["missing_counts"]["next_cycle_recharge_inr"], 514)
        self.assertEqual(stats["churned_subscribers"], 514)
        self.assertEqual(stats["churn_rate_pct"], 21.42)

    def test_clean_recharges_and_plans_checkpoints(self) -> None:
        _, rstats = clean_recharges()
        self.assertEqual(rstats["after_dedup_rows"], 12995)
        self.assertEqual(rstats["orphan_rows_removed"], 10)
        self.assertEqual(rstats["clean_rows"], 12985)
        self.assertEqual(
            rstats["status_counts"],
            {"success": 11442, "failed": 1422, "pending": 121},
        )
        self.assertEqual(rstats["rebuilt_amounts"], 364)
        self.assertEqual(rstats["total_successful_recharge_inr"], 6457573)

        _, pstats = clean_plans()
        self.assertTrue(pstats["byte_identical"])
        self.assertTrue(pstats["dataframe_equal"])
        self.assertEqual(pstats["clean_rows"], 6)

    def test_database_and_sql_queries(self) -> None:
        db_info = build_database()
        self.assertEqual(
            db_info["table_counts"],
            {"subscribers": 2400, "recharges": 12985, "plans": 6},
        )
        self.assertEqual(
            db_info["subscriber_null_counts"],
            {"age": 104, "payment_mode": 114, "next_cycle_recharge_inr": 514},
        )

        sql_res = run_all_queries()
        q1_by_plan = {row["plan_name"]: row for row in sql_res["q1_revenue_by_plan"]}
        self.assertEqual(q1_by_plan["Premium"]["revenue_inr"], 1471199)
        self.assertEqual(q1_by_plan["Premium"]["avg_recharge_inr"], 860.35)
        self.assertEqual(q1_by_plan["Premium"]["subscriber_count"], 339)
        self.assertEqual(q1_by_plan["Standard"]["revenue_inr"], 1323622)
        self.assertEqual(q1_by_plan["Standard HD"]["revenue_inr"], 1283471)
        self.assertEqual(q1_by_plan["Premium Plus"]["revenue_inr"], 1262398)
        self.assertEqual(q1_by_plan["Basic"]["revenue_inr"], 782554)
        self.assertEqual(q1_by_plan["Basic Lite"]["revenue_inr"], 334329)
        self.assertEqual(
            sql_res["q1_pandas_verification_premium"],
            {
                "plan_name": "Premium",
                "revenue_inr": 1471199,
                "avg_recharge_inr": 860.35,
                "subscriber_count": 339,
            },
        )

        self.assertEqual(sql_res["q2_never_recharged"]["total_subscribers"], 76)
        self.assertEqual(sql_res["q2_never_recharged"]["tenure_zero_subscribers"], 68)

        self.assertEqual(
            sql_res["q3_city_rankings"]["rank_1_counts_by_city"],
            {
                "Bengaluru": 10,
                "Chennai": 10,
                "Delhi": 5,
                "Hyderabad": 5,
                "Kolkata": 2,
                "Mumbai": 6,
                "Pune": 4,
            },
        )
        self.assertEqual(
            sql_res["q3_city_rankings"]["row_number_1_counts_by_city"],
            {c: 1 for c in ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai", "Pune"]},
        )
        self.assertEqual(
            [(r["subscriber_id"], r["total_inr"], r["rnk"], r["dense_rnk"], r["row_num"]) for r in sql_res["q3_city_rankings"]["kolkata_top_4"]],
            [
                ("TP00074", 6876, 1, 1, 1),
                ("TP00917", 6876, 1, 1, 2),
                ("TP00143", 6582, 3, 2, 3),
                ("TP01355", 6582, 3, 2, 4),
            ],
        )

        self.assertEqual(sql_res["q4_running_total_tp00010"]["row_count"], 5)
        self.assertEqual(sql_res["q4_running_total_tp00010"]["final_running_total_inr"], 2490)
        self.assertTrue(sql_res["q4_running_total_tp00010"]["parameterized_query_matches"])


if __name__ == "__main__":
    unittest.main()
