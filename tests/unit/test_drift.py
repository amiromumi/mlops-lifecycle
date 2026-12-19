"""Tests for drift detection with Evidently and the data simulator."""
import numpy as np
import pandas as pd
import pytest

from src.config import DriftConfig
from src.monitoring.drift import run_drift_report
from src.monitoring.simulate_data import generate_incoming_data


@pytest.fixture
def drift_config(tmp_path) -> DriftConfig:
    return DriftConfig(
        reference_split="train",
        report_dir=tmp_path / "drift",
        drift_share_threshold=0.3,
    )


@pytest.fixture
def reference_df(sample_raw_df) -> pd.DataFrame:
    """300 rows in raw Telco schema, built deterministically."""
    rows = []
    for i in range(300):
        churn = i % 3 == 0
        rows.append(
            {
                "customerID": f"REF-{i:06d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": int(i % 3 == 0),
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": (i * 7) % 72,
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
                "MonthlyCharges": 20.0 + (i % 40) * 2.0,
                "TotalCharges": str(round((20.0 + (i % 40) * 2.0) * ((i * 7) % 72), 2)),
                "Churn": "Yes" if churn else "No",
            }
        )
    return pd.DataFrame(rows)


def test_simulated_ids_are_unique(reference_df):
    incoming = generate_incoming_data(reference_df, 50, random_state=42)
    assert incoming["customerID"].is_unique
    assert set(incoming.columns) == set(reference_df.columns)


def test_drift_not_detected_for_reference_like_data(
    reference_df, drift_config, tmp_path
):
    current = generate_incoming_data(reference_df, 300, random_state=42, drifted=False)
    summary = run_drift_report(
        reference_df, current, drift_config, output_dir=tmp_path / "out", run_id="t1"
    )
    assert summary["n_columns_compared"] == 6
    assert not summary["significant_drift"]
    assert (tmp_path / "out" / "drift_report_t1.json").exists()
    assert (tmp_path / "out" / "drift_report_t1.html").exists()


def test_drift_detected_for_shifted_data(reference_df, drift_config, tmp_path):
    current = generate_incoming_data(reference_df, 300, random_state=42, drifted=True)
    summary = run_drift_report(
        reference_df, current, drift_config, output_dir=tmp_path / "out", run_id="t2"
    )
    assert summary["dataset_drift"]
    assert summary["significant_drift"]
    assert "tenure" in summary["drifted_features"]
    assert "MonthlyCharges" in summary["drifted_features"]


def test_drift_summary_is_json_serializable(reference_df, drift_config, tmp_path):
    import json

    current = generate_incoming_data(reference_df, 100, random_state=1, drifted=True)
    summary = run_drift_report(
        reference_df, current, drift_config, output_dir=tmp_path / "out", run_id="t3"
    )
    json.dumps(summary)
    assert isinstance(summary["drifted_features"], list)


def test_drifted_tenure_is_bounded(reference_df):
    current = generate_incoming_data(reference_df, 200, random_state=7, drifted=True)
    assert current["tenure"].between(0, 15).all()
    assert current["MonthlyCharges"].min() >= 0
    assert np.isfinite(current["MonthlyCharges"]).all()
