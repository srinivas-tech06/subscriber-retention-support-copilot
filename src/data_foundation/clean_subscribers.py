"""Cleaning pipeline for Tata Play raw subscribers dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


RAW_SUBSCRIBERS_PATH = Path("data/raw/subscribers.csv")
CLEAN_SUBSCRIBERS_PATH = Path("data/clean/subscribers.csv")

CITY_MAPPING: dict[str, str] = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

EXPECTED_CITIES = {"Mumbai", "Delhi", "Chennai", "Bengaluru", "Hyderabad", "Pune", "Kolkata"}

AUTO_RENEW_MAPPING: dict[str, str] = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def _normalize_city(series: pd.Series) -> pd.Series:
    """Standardize city names via whitespace stripping, case-folding, and alias mapping."""
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(CITY_MAPPING)
    unmapped = sorted(set(series[mapped.isna()].astype(str)))
    if unmapped:
        raise ValueError(f"Unexpected city values encountered: {unmapped}")
    unexpected_final = set(mapped.unique()) - EXPECTED_CITIES
    if unexpected_final:
        raise ValueError(f"Unexpected standardized cities: {sorted(unexpected_final)}")
    return mapped


def _normalize_auto_renew(series: pd.Series) -> pd.Series:
    """Standardize auto_renew values to 'Yes' or 'No' without inventing unknown values."""
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(AUTO_RENEW_MAPPING)
    unmapped = sorted(set(series[mapped.isna()].astype(str)))
    if unmapped:
        raise ValueError(f"Unexpected auto_renew values encountered: {unmapped}")
    return mapped


def _validate_age(series: pd.Series) -> pd.Series:
    """Convert non-numeric or out-of-range (<10 or >100) ages to missing (<NA>)."""
    stripped = series.where(series.notna(), pd.NA).astype("string").str.strip()
    stripped = stripped.replace("", pd.NA)
    numeric = pd.to_numeric(stripped, errors="coerce")
    invalid_mask = numeric.notna() & ((numeric < 10) | (numeric > 100))
    numeric = numeric.mask(invalid_mask, pd.NA)
    return numeric.astype("Int64")


def _normalize_blank_strings(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Normalize empty/whitespace-only strings to pd.NA without imputing missing values."""
    for col in columns:
        cleaned = df[col].where(df[col].notna(), pd.NA).astype("string").str.strip()
        df[col] = cleaned.replace("", pd.NA)
    return df


def clean_subscribers(
    raw_path: Path = RAW_SUBSCRIBERS_PATH,
    clean_path: Path = CLEAN_SUBSCRIBERS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw subscribers.csv according to Part A specifications and save to data/clean/subscribers.csv."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw subscribers file not found: {raw_path}")

    df = pd.read_csv(raw_path)
    raw_rows = len(df)

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()
    deduped_rows = len(df)

    # Step 2: Standardize city names
    df["city"] = _normalize_city(df["city"])

    # Step 3: Normalize auto_renew
    df["auto_renew"] = _normalize_auto_renew(df["auto_renew"])

    # Step 4: Validate age (10-100 inclusive; outside becomes missing)
    df["age"] = _validate_age(df["age"])

    # Step 5: Preserve other missing values without imputation
    df = _normalize_blank_strings(df, ["payment_mode"])
    df["next_cycle_recharge_inr"] = pd.to_numeric(df["next_cycle_recharge_inr"], errors="coerce")

    # Ensure expected integer/numeric types while preserving records
    df["churned"] = df["churned"].astype(int)

    # Step 6: Compute and return churn & cleaning validation summary
    total_subscribers = int(len(df))
    churned_subscribers = int((df["churned"] == 1).sum())
    churn_rate_pct = round((churned_subscribers / total_subscribers) * 100.0, 2) if total_subscribers else 0.0

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False)

    summary = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": raw_rows - deduped_rows,
        "clean_rows": total_subscribers,
        "city_counts": {k: int(v) for k, v in df["city"].value_counts().items()},
        "auto_renew_counts": {k: int(v) for k, v in df["auto_renew"].value_counts().items()},
        "missing_counts": {
            "age": int(df["age"].isna().sum()),
            "payment_mode": int(df["payment_mode"].isna().sum()),
            "next_cycle_recharge_inr": int(df["next_cycle_recharge_inr"].isna().sum()),
        },
        "churned_subscribers": churned_subscribers,
        "churn_rate_pct": churn_rate_pct,
        "output_path": str(clean_path),
    }
    return df, summary


if __name__ == "__main__":
    _, stats = clean_subscribers()
    print("Subscribers cleaning summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
