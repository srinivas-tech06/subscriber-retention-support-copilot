"""Clean plans verification and copy utility for Tata Play plans dataset."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import pandas as pd


RAW_PLANS_PATH = Path("data/raw/plans.csv")
CLEAN_PLANS_PATH = Path("data/clean/plans.csv")


def clean_plans(
    raw_path: Path = RAW_PLANS_PATH,
    clean_path: Path = CLEAN_PLANS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Copy raw plans.csv unchanged to data/clean/plans.csv and verify exact equivalence."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw plans file not found: {raw_path}")

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw_path, clean_path)

    raw_bytes = raw_path.read_bytes()
    clean_bytes = clean_path.read_bytes()
    if raw_bytes != clean_bytes:
        raise ValueError("Copied clean plans.csv does not match raw plans.csv byte-for-byte.")

    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)
    if not raw_df.equals(clean_df):
        raise ValueError("DataFrame equality check failed between raw and clean plans.csv.")

    summary = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "byte_identical": True,
        "dataframe_equal": True,
        "output_path": str(clean_path),
    }
    return clean_df, summary


if __name__ == "__main__":
    _, stats = clean_plans()
    print("Plans verification summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
