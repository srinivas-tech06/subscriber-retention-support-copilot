"""SQLite persistence module for Tata Play cleaned datasets."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd


CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")
CLEAN_RECHARGES_PATH = Path("data/clean/recharges.csv")
CLEAN_PLANS_PATH = Path("data/clean/plans.csv")
DB_PATH = Path("data/tataplay.db")

REQUIRED_TABLES = ("subscribers", "recharges", "plans")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open an explicit SQLite connection with foreign-key enforcement enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def build_database(
    subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    recharges_path: Path = CLEAN_RECHARGES_PATH,
    plans_path: Path = CLEAN_PLANS_PATH,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Load cleaned CSV datasets into SQLite tables via DataFrame.to_sql() and verify row/NULL counts."""
    for path in (subscribers_path, recharges_path, plans_path):
        if not path.exists():
            raise FileNotFoundError(f"Required cleaned dataset not found: {path}")

    subscribers_df = pd.read_csv(subscribers_path, dtype={"age": "Int64"})
    recharges_df = pd.read_csv(recharges_path)
    plans_df = pd.read_csv(plans_path)

    # Ensure deterministic column types and sortable ISO date strings
    recharges_df["recharge_date"] = pd.to_datetime(
        recharges_df["recharge_date"], format="%Y-%m-%d", errors="raise"
    ).dt.strftime("%Y-%m-%d")
    recharges_df["amount_inr"] = pd.to_numeric(recharges_df["amount_inr"], errors="raise").astype("int64")
    subscribers_df["next_cycle_recharge_inr"] = pd.to_numeric(
        subscribers_df["next_cycle_recharge_inr"], errors="coerce"
    )

    conn = get_connection(db_path)
    try:
        # Replace tables safely in dependency-safe order
        with conn:
            conn.execute("PRAGMA foreign_keys = OFF;")
            for tbl in ("recharges", "subscribers", "plans"):
                conn.execute(f"DROP TABLE IF EXISTS {tbl};")
            plans_df.to_sql("plans", conn, if_exists="replace", index=False)
            subscribers_df.to_sql(
                "subscribers",
                conn,
                if_exists="replace",
                index=False,
                dtype={"age": "INTEGER"},
            )
            recharges_df.to_sql("recharges", conn, if_exists="replace", index=False)
            conn.execute("PRAGMA foreign_keys = ON;")

        # Verify tables, row counts, and preserved NULL counts directly in SQLite
        existing_tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        missing_tables = set(REQUIRED_TABLES) - existing_tables
        if missing_tables:
            raise RuntimeError(f"Missing required SQLite tables: {sorted(missing_tables)}")

        table_counts: dict[str, int] = {}
        for tbl in REQUIRED_TABLES:
            count_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl};").fetchone()
            table_counts[tbl] = int(count_row["cnt"])

        null_checks = conn.execute(
            """
            SELECT
                SUM(CASE WHEN age IS NULL THEN 1 ELSE 0 END) AS null_age,
                SUM(CASE WHEN payment_mode IS NULL THEN 1 ELSE 0 END) AS null_payment_mode,
                SUM(CASE WHEN next_cycle_recharge_inr IS NULL THEN 1 ELSE 0 END) AS null_next_cycle_recharge_inr
            FROM subscribers;
            """
        ).fetchone()

        schema: dict[str, list[dict[str, str]]] = {}
        for tbl in REQUIRED_TABLES:
            cols = conn.execute(f"PRAGMA table_info({tbl});").fetchall()
            schema[tbl] = [{"name": c["name"], "type": c["type"]} for c in cols]
    finally:
        conn.close()

    return {
        "db_path": str(db_path),
        "table_counts": table_counts,
        "subscriber_null_counts": {
            "age": int(null_checks["null_age"]),
            "payment_mode": int(null_checks["null_payment_mode"]),
            "next_cycle_recharge_inr": int(null_checks["null_next_cycle_recharge_inr"]),
        },
        "schema": schema,
    }


if __name__ == "__main__":
    info = build_database()
    print("SQLite database build summary:")
    print(f"  db_path: {info['db_path']}")
    print(f"  table_counts: {info['table_counts']}")
    print(f"  subscriber_null_counts: {info['subscriber_null_counts']}")
