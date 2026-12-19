"""Integration tests: full ML pipeline and CT scenarios on synthetic data.

These tests wire the real components together (validation -> preprocessing
-> training -> evaluation -> promotion) without network access, using a
deterministic synthetic dataset with the exact Telco schema.
"""
from __future__ import annotations

import json

import joblib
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
from src.data.validate import run_validation
from src.evaluation.evaluate import compute_baseline, evaluate_split
from src.features.preprocess import (
    build_model_pipeline,
    coerce_total_charges,
    load_features_and_target,
    train_validation_test_split,
)
from src.registry.model_manager import (
    decide_promotion,
    load_champion_metadata,
    promote_candidate,
)
from src.training.ct import run_ct


def _synthetic_raw(n: int, seed: int = 42) -> pd.DataFrame:
    """Deterministic raw-schema dataset with learnable + noisy churn signal."""
    rows = []
    for i in range(n):
        high_risk = i % 3 == 0
        # Deterministic label noise (10%) on TOP of the feature signal, so
        # the task is not trivially separable and weak/strong models
        # genuinely differ in quality.
        label_risk = high_risk
        if i % 10 == 7:
            label_risk = not label_risk
        rows.append(
            {
                "customerID": f"INT-{seed:02d}-{i:06d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": int(i % 3 == 0),
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": 2 if high_risk else 40 + (i % 30),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if high_risk else "DSL",
                "OnlineSecurity": "No" if high_risk else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if high_risk else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if high_risk else "Credit card (automatic)",
                "MonthlyCharges": 85.0 + ((i * 13) % 7) if high_risk else 25.0 + ((i * 11) % 7),
                "TotalCharges": " " if i % 97 == 0 else str(round((85.0 if high_risk else 25.0) * (2 if high_risk else 40), 2)),
                "Churn": "Yes" if label_risk else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def integration_config(tmp_path) -> AppConfig:
    return AppConfig(
        data_url="http://example.com/data.csv",
        raw_path=tmp_path / "raw.csv",
        processed_dir=tmp_path / "processed",
        split=SplitConfig(test_size=0.2, validation_size=0.2, random_state=42),
        model=ModelConfig(
            type="logistic_regression",
            logistic_regression={"C": 1.0, "max_iter": 1000},
            random_state=42,
        ),
        promotion=PromotionConfig(
            min_f1=0.60, min_recall=0.50, max_regression=0.01,
            comparison_split="validation",
        ),
        drift=DriftConfig(
            reference_split="train",
            report_dir=tmp_path / "drift",
            drift_share_threshold=0.3,
        ),
        simulation=SimulationConfig(n_rows=200, random_state=42),
    )


@pytest.fixture
def prepared_splits(tmp_path, integration_config) -> dict:
    """Run validation + preprocessing on synthetic data, write splits."""
    raw = _synthetic_raw(600)
    run_validation(raw)
    raw = coerce_total_charges(raw)
    splits = train_validation_test_split(raw, integration_config)
    integration_config.processed_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(integration_config.processed_dir / f"{name}.csv", index=False)
    return splits


def _fit_and_save(df: pd.DataFrame, config: AppConfig, path):
    X, y = load_features_and_target(df)
    pipeline = build_model_pipeline(config).fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return pipeline


def test_full_pipeline_produces_valid_artifacts(
    prepared_splits, integration_config, tmp_path
):
    model_path = tmp_path / "models" / "model.joblib"
    _fit_and_save(prepared_splits["train"], integration_config, model_path)

    loaded = joblib.load(model_path)
    X_val, y_val = load_features_and_target(prepared_splits["validation"])
    preds = loaded.predict(X_val)
    assert set(preds).issubset({0, 1})

    metrics = evaluate_split(loaded, prepared_splits["validation"])
    baseline = compute_baseline(prepared_splits["validation"])
    assert metrics["f1"] > baseline["f1"] + 0.3
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == len(X_val)


def test_ct_rejects_invalid_incoming_data(prepared_splits, integration_config, tmp_path):
    broken = _synthetic_raw(50)
    broken.loc[3, "Churn"] = "Maybe"
    incoming_path = tmp_path / "broken.csv"
    broken.to_csv(incoming_path, index=False)

    result = run_ct(
        integration_config,
        incoming_path=incoming_path,
        force_retrain=True,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert result["status"] == "invalid_data"
    assert result["data_valid"] is False
    assert result["candidate_trained"] is False
    assert (tmp_path / "reports" / "ct" / "ct_result.json").exists()


def test_ct_promotes_better_candidate(prepared_splits, integration_config, tmp_path):
    models_dir = tmp_path / "models"

    # Champion trained on a tiny subset with randomized labels -> weak.
    weak_train = prepared_splits["train"].head(30).copy()
    weak_train["Churn"] = list(weak_train["Churn"])[::-1]
    weak_metrics = evaluate_split(
        _fit_and_save(weak_train, integration_config, models_dir / "weak.joblib"),
        prepared_splits["validation"],
    )
    promote_candidate(
        models_dir / "weak.joblib",
        weak_metrics,
        integration_config,
        models_dir,
        "weak test champion",
    )
    assert load_champion_metadata(models_dir)["version"] == 1

    # CT with fresh (same-distribution) incoming data trains a much
    # stronger candidate on train + incoming.
    incoming = _synthetic_raw(200, seed=99)
    incoming_path = tmp_path / "incoming.csv"
    incoming.to_csv(incoming_path, index=False)

    result = run_ct(
        integration_config,
        incoming_path=incoming_path,
        force_retrain=True,
        models_dir=models_dir,
        reports_dir=tmp_path / "reports",
    )
    assert result["status"] == "promoted"
    assert result["promotion"]["accepted"] is True
    champion = load_champion_metadata(models_dir)
    assert champion["version"] == 2
    assert champion["metrics"]["f1"] > weak_metrics["f1"]


def test_ct_rejects_worse_candidate_and_keeps_champion(
    prepared_splits, integration_config, tmp_path
):
    models_dir = tmp_path / "models"

    # Strong champion trained on the full training split.
    strong_metrics = evaluate_split(
        _fit_and_save(
            prepared_splits["train"], integration_config, models_dir / "strong.joblib"
        ),
        prepared_splits["validation"],
    )
    promote_candidate(
        models_dir / "strong.joblib",
        strong_metrics,
        integration_config,
        models_dir,
        "strong test champion",
    )

    # Poisoned incoming data: labels are random noise, so a candidate
    # trained on train + garbage must not beat the champion.
    poisoned = _synthetic_raw(300, seed=7)
    poisoned["Churn"] = ["Yes" if (i * 7919) % 5 == 0 else "No" for i in range(300)]
    incoming_path = tmp_path / "poisoned.csv"
    poisoned.to_csv(incoming_path, index=False)

    result = run_ct(
        integration_config,
        incoming_path=incoming_path,
        force_retrain=True,
        models_dir=models_dir,
        reports_dir=tmp_path / "reports",
    )
    assert result["status"] == "rejected"
    assert result["promotion"]["accepted"] is False
    assert result["promotion"]["reasons"]

    champion = load_champion_metadata(models_dir)
    assert champion["version"] == 1
    assert champion["metrics"]["f1"] == strong_metrics["f1"]


def test_ct_skips_retraining_without_drift(prepared_splits, integration_config, tmp_path):
    incoming = _synthetic_raw(200, seed=123)
    incoming_path = tmp_path / "incoming.csv"
    incoming.to_csv(incoming_path, index=False)

    result = run_ct(
        integration_config,
        incoming_path=incoming_path,
        force_retrain=False,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert result["data_valid"] is True
    assert result["candidate_trained"] is False
    assert result["status"] in ("no_retrain_needed", "rejected", "promoted")
    if result["status"] == "no_retrain_needed":
        assert result["retrain_triggered"] is False


def test_decide_promotion_uses_fixed_split_config(integration_config):
    assert integration_config.promotion.comparison_split == "validation"
    decision = decide_promotion(
        {"f1": 0.9, "recall": 0.9, "precision": 0.9, "accuracy": 0.9},
        {"f1": 0.8, "recall": 0.8, "precision": 0.8, "accuracy": 0.8},
        integration_config,
    )
    assert decision.accepted
    json.dumps(decision.comparisons)
