"""Data validation for the raw Telco churn dataset."""
from __future__ import annotations

import logging

import pandas as pd

from src.data.download import EXPECTED_COLUMNS

logger = logging.getLogger(__name__)

CATEGORICAL_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges"]

BINARY_YES_NO_COLUMNS = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn",
]


class ValidationError(Exception):
    """Raised when the raw dataset does not satisfy expectations."""


def validate_raw_data(df: pd.DataFrame) -> list[str]:
    """Validate the raw dataset and return a list of problems (empty = valid).

    Checks:
    - Required columns are present.
    - customerID is unique (duplicates are rejected, not merged).
    - Churn only contains Yes/No.
    - Numeric columns have plausible ranges.
    - No fully-empty rows.
    """
    problems: list[str] = []

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"Missing columns: {missing}")
        return problems

    if df.empty:
        problems.append("Dataset is empty.")
        return problems

    duplicated = df["customerID"].duplicated().sum()
    if duplicated > 0:
        problems.append(f"{duplicated} duplicate customerID values found.")

    invalid_churn = set(df["Churn"].unique()) - {"Yes", "No"}
    if invalid_churn:
        problems.append(f"Churn contains invalid values: {sorted(invalid_churn)}")

    if df["tenure"].min() < 0 or df["tenure"].max() > 72:
        problems.append("tenure outside expected range [0, 72].")

    if df["MonthlyCharges"].min() < 0 or df["MonthlyCharges"].max() > 200:
        problems.append("MonthlyCharges outside expected range [0, 200].")

    empty_rows = df.drop(columns=["customerID"]).isna().all(axis=1).sum()
    if empty_rows > 0:
        problems.append(f"{empty_rows} fully empty rows found.")

    for col in CATEGORICAL_COLUMNS:
        unknown = df[col].isna().sum()
        if unknown > 0:
            problems.append(f"{col} contains {unknown} missing values.")

    return problems


def run_validation(df: pd.DataFrame) -> None:
    problems = validate_raw_data(df)
    if problems:
        for p in problems:
            logger.error("Validation problem: %s", p)
        raise ValidationError("Raw data validation failed.")
    logger.info("Raw data validation passed: %d rows, %d columns.", *df.shape)


if __name__ == "__main__":
    import json
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.config import load_config

    cfg = load_config()
    frame = pd.read_csv(cfg.raw_path)
    run_validation(frame)

    summary = {
        "status": "valid",
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "duplicate_customer_ids": int(frame["customerID"].duplicated().sum()),
    }
    output = Path("reports/validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Validation summary written to %s", output)
