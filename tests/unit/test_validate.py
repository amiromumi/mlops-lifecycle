"""Tests for raw data validation."""
import pandas as pd
import pytest

from src.data.validate import ValidationError, run_validation, validate_raw_data


def test_valid_data_passes(sample_raw_df):
    assert validate_raw_data(sample_raw_df) == []
    run_validation(sample_raw_df)


def test_duplicate_customer_id_rejected(sample_raw_df):
    broken = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    problems = validate_raw_data(broken)
    assert any("duplicate customerID" in p for p in problems)
    with pytest.raises(ValidationError):
        run_validation(broken)


def test_missing_column_rejected(sample_raw_df):
    broken = sample_raw_df.drop(columns=["tenure"])
    problems = validate_raw_data(broken)
    assert any("Missing columns" in p for p in problems)


def test_invalid_churn_value_rejected(sample_raw_df):
    broken = sample_raw_df.copy()
    broken.loc[0, "Churn"] = "Maybe"
    problems = validate_raw_data(broken)
    assert any("Churn contains invalid values" in p for p in problems)


def test_out_of_range_tenure_rejected(sample_raw_df):
    broken = sample_raw_df.copy()
    broken.loc[0, "tenure"] = 100
    assert any("tenure outside expected range" in p for p in validate_raw_data(broken))


def test_empty_dataframe_rejected():
    problems = validate_raw_data(pd.DataFrame(columns=["customerID"]))
    assert any("Missing columns" in p for p in problems)
