"""Cleaning pipeline for Tata Play raw recharges dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


RAW_RECHARGES_PATH = Path("data/raw/recharges.csv")
CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")
CLEAN_RECHARGES_PATH = Path("data/clean/recharges.csv")

VALID_STATUSES = {"success", "failed", "pending"}


def clean_recharges(
    raw_recharges_path: Path = RAW_RECHARGES_PATH,
    clean_subscribers_path: Path = CLEAN_SUBSCRIBERS_PATH,
    clean_recharges_path: Path = CLEAN_RECHARGES_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw recharges.csv according to Part A specifications and save to data/clean/recharges.csv."""
    if not raw_recharges_path.exists():
        raise FileNotFoundError(f"Raw recharges file not found: {raw_recharges_path}")
    if not clean_subscribers_path.exists():
        raise FileNotFoundError(f"Clean subscribers file not found: {clean_subscribers_path}")

    df = pd.read_csv(raw_recharges_path)
    subs_df = pd.read_csv(clean_subscribers_path, usecols=["subscriber_id", "monthly_recharge_inr"])

    raw_rows = int(len(df))

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()
    deduped_rows = int(len(df))
    exact_duplicates_removed = raw_rows - deduped_rows

    # Step 2: Remove orphan subscriber references not present in cleaned subscribers
    df["subscriber_id"] = df["subscriber_id"].astype(str).str.strip()
    valid_sids = set(subs_df["subscriber_id"].astype(str).str.strip())
    orphan_mask = ~df["subscriber_id"].isin(valid_sids)
    orphan_rows_removed = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].copy()
    after_orphan_rows = int(len(df))

    # Step 3: Normalize status to lowercase and validate allowed values
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    unexpected_statuses = sorted(set(df["status"].unique()) - VALID_STATUSES)
    if unexpected_statuses:
        raise ValueError(f"Unexpected recharge status values encountered: {unexpected_statuses}")

    # Step 4: Normalize recharge amounts; rebuild non-numeric values from subscriber monthly_recharge_inr
    raw_amount_str = df["amount_inr"].where(df["amount_inr"].notna(), pd.NA).astype("string").str.strip()
    numeric_amount = pd.to_numeric(raw_amount_str.replace("", pd.NA), errors="coerce")
    needs_rebuild_mask = numeric_amount.isna()

    sub_monthly_map = subs_df.set_index("subscriber_id")["monthly_recharge_inr"]
    rebuilt_values = pd.to_numeric(df.loc[needs_rebuild_mask, "subscriber_id"].map(sub_monthly_map), errors="coerce")
    rebuilt_count = int(rebuilt_values.notna().sum())
    unrebuilt_missing_count = int(rebuilt_values.isna().sum())

    numeric_amount.loc[needs_rebuild_mask] = rebuilt_values
    if unrebuilt_missing_count == 0 and (numeric_amount % 1 == 0).all():
        df["amount_inr"] = numeric_amount.astype("int64")
    else:
        df["amount_inr"] = numeric_amount.astype("float64")

    # Step 5: Parse recharge_date into valid dates and store as ISO YYYY-MM-DD for SQL sorting
    parsed_dates = pd.to_datetime(df["recharge_date"].astype(str).str.strip(), format="%Y-%m-%d", errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count > 0:
        raise ValueError(f"Found {invalid_date_count} invalid recharge_date values that could not be parsed.")
    df["recharge_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # Step 6: Save and compute validation summary
    clean_recharges_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_recharges_path, index=False)

    status_counts = {k: int(v) for k, v in df["status"].value_counts().items()}
    success_total_inr = int(df.loc[df["status"] == "success", "amount_inr"].sum())

    summary = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "after_dedup_rows": deduped_rows,
        "orphan_rows_removed": orphan_rows_removed,
        "clean_rows": after_orphan_rows,
        "status_counts": status_counts,
        "rebuilt_amounts": rebuilt_count,
        "unrebuilt_missing_amounts": unrebuilt_missing_count,
        "total_successful_recharge_inr": success_total_inr,
        "output_path": str(clean_recharges_path),
    }
    return df, summary


if __name__ == "__main__":
    _, stats = clean_recharges()
    print("Recharges cleaning summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
