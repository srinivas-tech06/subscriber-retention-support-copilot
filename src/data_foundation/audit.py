"""Raw data quality audit for Tata Play subscriber and recharge datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_SUBSCRIBERS_PATH = Path("data/raw/subscribers.csv")
RAW_RECHARGES_PATH = Path("data/raw/recharges.csv")
AUDIT_OUTPUT_PATH = Path("outputs/part_a_audit.json")


def _audit_columns(raw_df: pd.DataFrame, typed_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute per-column types and missing-value statistics without modifying raw data."""
    total_rows = len(typed_df)
    column_stats: list[dict[str, Any]] = []

    for col in typed_df.columns:
        raw_series = raw_df[col].astype(str)
        null_count = int(typed_df[col].isna().sum())
        empty_count = int((raw_series == "").sum())
        whitespace_only_count = int(((raw_series != "") & (raw_series.str.strip() == "")).sum())
        missing_count = int((raw_series.str.strip() == "").sum())
        missing_pct = round((missing_count / total_rows) * 100.0, 4) if total_rows else 0.0

        column_stats.append(
            {
                "column": col,
                "dtype": str(typed_df[col].dtype),
                "total_rows": total_rows,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "null_count": null_count,
                "empty_string_count": empty_count,
                "whitespace_only_count": whitespace_only_count,
            }
        )
    return column_stats


def audit_subscribers(
    subscribers_path: Path = RAW_SUBSCRIBERS_PATH,
) -> dict[str, Any]:
    """Audit raw subscribers.csv and compute all required data-quality checkpoints."""
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Raw subscribers file not found: {subscribers_path}")

    raw_df = pd.read_csv(subscribers_path, dtype=str, keep_default_na=False)
    typed_df = pd.read_csv(subscribers_path)

    age_stripped = raw_df["age"].str.strip()
    age_numeric = pd.to_numeric(age_stripped.replace("", pd.NA), errors="coerce")
    non_blank_age_mask = age_stripped != ""
    invalid_age_text = int((non_blank_age_mask & age_numeric.isna()).sum())
    age_outside_range = int(((age_numeric < 10) | (age_numeric > 100)).fillna(False).sum())

    payment_stripped = raw_df["payment_mode"].str.strip()
    next_cycle_stripped = raw_df["next_cycle_recharge_inr"].str.strip()

    checkpoints = {
        "total_rows": int(len(raw_df)),
        "exact_duplicate_rows": int(raw_df.duplicated().sum()),
        "distinct_subscriber_id": int(raw_df["subscriber_id"].str.strip().nunique()),
        "blank_age": int((age_stripped == "").sum()),
        "invalid_age_non_numeric": invalid_age_text,
        "age_outside_10_100": age_outside_range,
        "blank_payment_mode": int((payment_stripped == "").sum()),
        "distinct_raw_city_spellings": int(raw_df["city"].nunique()),
        "distinct_raw_auto_renew_spellings": int(raw_df["auto_renew"].nunique()),
        "blank_next_cycle_recharge_inr": int((next_cycle_stripped == "").sum()),
    }

    return {
        "file": str(subscribers_path),
        "columns": _audit_columns(raw_df, typed_df),
        "checkpoints": checkpoints,
    }


def audit_recharges(
    recharges_path: Path = RAW_RECHARGES_PATH,
    subscribers_path: Path = RAW_SUBSCRIBERS_PATH,
) -> dict[str, Any]:
    """Audit raw recharges.csv and compute all required data-quality checkpoints."""
    if not recharges_path.exists():
        raise FileNotFoundError(f"Raw recharges file not found: {recharges_path}")
    if not subscribers_path.exists():
        raise FileNotFoundError(f"Raw subscribers file not found: {subscribers_path}")

    raw_df = pd.read_csv(recharges_path, dtype=str, keep_default_na=False)
    typed_df = pd.read_csv(recharges_path)
    subs_df = pd.read_csv(subscribers_path, dtype=str, keep_default_na=False)

    amount_stripped = raw_df["amount_inr"].str.strip()
    amount_numeric = pd.to_numeric(amount_stripped.replace("", pd.NA), errors="coerce")
    non_numeric_amount = int(((amount_stripped != "") & amount_numeric.isna()).sum())

    valid_sids = set(subs_df["subscriber_id"].str.strip())
    orphan_sids = sorted(set(raw_df["subscriber_id"].str.strip()) - valid_sids)
    orphan_rows = int((~raw_df["subscriber_id"].str.strip().isin(valid_sids)).sum())

    checkpoints = {
        "total_rows": int(len(raw_df)),
        "exact_duplicate_rows": int(raw_df.duplicated().sum()),
        "distinct_recharge_id": int(raw_df["recharge_id"].str.strip().nunique()),
        "non_numeric_amount_inr": non_numeric_amount,
        "distinct_raw_status_spellings": int(raw_df["status"].nunique()),
        "orphan_subscriber_ids_absent_from_subscribers": len(orphan_sids),
        "orphan_recharge_rows": orphan_rows,
    }

    return {
        "file": str(recharges_path),
        "columns": _audit_columns(raw_df, typed_df),
        "checkpoints": checkpoints,
    }


def run_audit(
    subscribers_path: Path = RAW_SUBSCRIBERS_PATH,
    recharges_path: Path = RAW_RECHARGES_PATH,
    output_path: Path = AUDIT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run full Part A raw audit and persist machine-readable JSON report."""
    report = {
        "subscribers": audit_subscribers(subscribers_path),
        "recharges": audit_recharges(recharges_path, subscribers_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(report: dict[str, Any]) -> None:
    """Print structured column and checkpoint tables to stdout."""
    for dataset_name in ("subscribers", "recharges"):
        section = report[dataset_name]
        print(f"\n=== AUDIT: {dataset_name} ({section['file']}) ===")
        print(f"{'Column':<28} {'Dtype':<10} {'Rows':>8} {'Missing':>8} {'Missing %':>10}")
        print("-" * 70)
        for col in section["columns"]:
            print(
                f"{col['column']:<28} {col['dtype']:<10} {col['total_rows']:>8} "
                f"{col['missing_count']:>8} {col['missing_pct']:>9.2f}%"
            )
        print("\nCheckpoints:")
        for key, val in section["checkpoints"].items():
            print(f"  {key}: {val}")


if __name__ == "__main__":
    audit_report = run_audit()
    _print_report(audit_report)
