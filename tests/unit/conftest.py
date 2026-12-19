"""Shared pytest fixtures: a small deterministic synthetic dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    AppConfig,
    DriftConfig,
    ModelConfig,
    PromotionConfig,
    SimulationConfig,
    SplitConfig,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Deterministic raw-format dataset (mirrors Telco schema, 12 rows)."""
    rows = []
    for i in range(12):
        rows.append(
            {
                "customerID": f"1234-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": i % 3 == 0,
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": (i * 6) % 72,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL" if i % 2 == 0 else "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 3 == 0 else "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 3 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0 + i * 5.0,
                "TotalCharges": str(round((20.0 + i * 5.0) * max((i * 6) % 72, 1), 2)),
                "Churn": "Yes" if i % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def test_config(tmp_path) -> AppConfig:
    return AppConfig(
        data_url="http://example.com/data.csv",
        raw_path=Path("data/raw/test.csv"),
        processed_dir=tmp_path / "processed",
        split=SplitConfig(test_size=0.2, validation_size=0.2, random_state=42),
        model=ModelConfig(
            type="logistic_regression",
            logistic_regression={"C": 1.0, "max_iter": 1000},
            random_state=42,
        ),
        promotion=PromotionConfig(
            min_f1=0.65, min_recall=0.5, max_regression=0.01,
            comparison_split="validation",
        ),
        drift=DriftConfig(
            reference_split="train",
            report_dir=tmp_path / "drift",
            drift_share_threshold=0.3,
        ),
        simulation=SimulationConfig(n_rows=100, random_state=42),
    )
