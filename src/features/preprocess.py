"""Build the scikit-learn preprocessing pipeline and the train/val/test split.

Split strategy: the Telco dataset has one row per customer and validation
rejects duplicate customerIDs, so a plain stratified random split is safe.
train / validation / test with fixed random_state for reproducibility.
"""
from __future__ import annotations

import logging

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import AppConfig, load_config
from src.data.validate import CATEGORICAL_COLUMNS

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


def coerce_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges from string to numeric.

    The raw dataset stores TotalCharges as a string and contains a small
    number of blank values (customers with zero tenure). They are treated
    as missing and later imputed inside the fitted pipeline.
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return out


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median imputation + scaling. Categorical: one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )


def build_model_pipeline(config: AppConfig) -> Pipeline:
    """Full pipeline: preprocessing + logistic regression (random_state fixed)."""
    lr_params = config.model.logistic_regression
    classifier = LogisticRegression(
        C=lr_params.get("C", 1.0),
        max_iter=lr_params.get("max_iter", 1000),
        random_state=config.model.random_state,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def load_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Drop ID column and map the target to binary labels (Yes=1, No=0)."""
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = (df[TARGET_COLUMN] == "Yes").astype(int)
    return X, y


def train_validation_test_split(
    df: pd.DataFrame, config: AppConfig
) -> dict[str, pd.DataFrame]:
    """Stratified split into train / validation / test DataFrames.

    The validation set supports model comparison and promotion decisions.
    The test set is reserved for final evaluation only and is never used
    for model selection.
    """
    y = (df[TARGET_COLUMN] == "Yes").astype(int)
    random_state = config.split.random_state

    train_df, temp_df = train_test_split(
        df,
        test_size=config.split.test_size + config.split.validation_size,
        random_state=random_state,
        stratify=y,
    )
    relative_val_size = config.split.validation_size / (
        config.split.test_size + config.split.validation_size
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - relative_val_size,
        random_state=random_state,
        stratify=(temp_df[TARGET_COLUMN] == "Yes").astype(int),
    )

    logger.info(
        "Split sizes: train=%d, validation=%d, test=%d",
        len(train_df), len(val_df), len(test_df),
    )
    return {"train": train_df, "validation": val_df, "test": test_df}


def run_preprocessing(config: AppConfig) -> None:
    """Validate raw data and write the processed splits as CSV files."""
    from src.data.validate import run_validation

    raw = pd.read_csv(config.raw_path)
    run_validation(raw)

    raw = coerce_total_charges(raw)
    splits = train_validation_test_split(raw, config)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        path = config.processed_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        logger.info("Wrote %s (%d rows)", path, len(frame))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_preprocessing(load_config())
