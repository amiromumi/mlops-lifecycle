"""Tests for preprocessing and the model pipeline."""
import numpy as np
import pandas as pd

from src.features.preprocess import (
    build_model_pipeline,
    build_preprocessor,
    coerce_total_charges,
    load_features_and_target,
    train_validation_test_split,
)


def test_coerce_total_charges_handles_blanks(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "TotalCharges"] = " "
    out = coerce_total_charges(df)
    assert pd.isna(out.loc[0, "TotalCharges"])
    assert out["TotalCharges"].dtype == float


def test_split_is_deterministic_and_disjoint(sample_raw_df, test_config):
    df = coerce_total_charges(sample_raw_df)
    split_a = train_validation_test_split(df, test_config)
    split_b = train_validation_test_split(df, test_config)

    assert split_a["train"].equals(split_b["train"])
    assert split_a["validation"].equals(split_b["validation"])
    assert split_a["test"].equals(split_b["test"])

    ids_a = set(
        pd.concat([split_a["train"], split_a["validation"], split_a["test"]])["customerID"]
    )
    assert len(ids_a) == len(sample_raw_df)


def test_split_preserves_target_balance(sample_raw_df, test_config):
    df = coerce_total_charges(sample_raw_df)
    splits = train_validation_test_split(df, test_config)
    overall_rate = (df["Churn"] == "Yes").mean()
    for name, frame in splits.items():
        assert frame["Churn"].isin(["Yes", "No"]).all(), name
        split_rate = (frame["Churn"] == "Yes").mean()
        assert abs(split_rate - overall_rate) < 0.35, name


def test_preprocessor_output_shape(sample_raw_df):
    df = coerce_total_charges(sample_raw_df)
    X, _ = load_features_and_target(df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(df)
    assert not np.isnan(transformed).any()


def test_pipeline_fit_predict(sample_raw_df, test_config):
    df = coerce_total_charges(sample_raw_df)
    X, y = load_features_and_target(df)
    pipeline = build_model_pipeline(test_config)
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    assert set(preds).issubset({0, 1})
    proba = pipeline.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_id_column_not_a_feature(sample_raw_df):
    X, _ = load_features_and_target(sample_raw_df)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns


def test_preprocessor_fitted_only_on_train(sample_raw_df, test_config):
    """Data leakage check: scaler statistics must come from train only."""
    from sklearn.preprocessing import StandardScaler

    df = coerce_total_charges(sample_raw_df)
    splits = train_validation_test_split(df, test_config)
    X_train, y_train = load_features_and_target(splits["train"])
    X_all, _ = load_features_and_target(df)

    pipeline = build_model_pipeline(test_config)
    pipeline.fit(X_train, y_train)

    fitted_scaler = pipeline.named_steps["preprocessor"].transformers_[0][1].named_steps[
        "scaler"
    ]
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]

    manual_train_only = StandardScaler().fit(X_train[numeric])
    manual_all_data = StandardScaler().fit(X_all[numeric])

    assert np.allclose(fitted_scaler.mean_, manual_train_only.mean_)
    if len(X_train) < len(X_all):
        assert not np.allclose(fitted_scaler.mean_, manual_all_data.mean_)


def test_unknown_category_does_not_crash(sample_raw_df, test_config):
    """handle_unknown='ignore' must keep inference safe for new categories."""
    df = coerce_total_charges(sample_raw_df)
    X, y = load_features_and_target(df)
    pipeline = build_model_pipeline(test_config).fit(X, y)

    X_unknown = X.copy()
    X_unknown.loc[X_unknown.index[0], "PaymentMethod"] = "Cryptocurrency"
    X_unknown.loc[X_unknown.index[1], "InternetService"] = "Satellite"
    preds = pipeline.predict(X_unknown)
    assert set(preds).issubset({0, 1})
