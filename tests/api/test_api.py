"""API tests using FastAPI TestClient against a real trained model."""
from __future__ import annotations

import joblib
import pytest
from fastapi.testclient import TestClient

from src.config import (
    AppConfig,
    DriftConfig,
    ModelConfig,
    PromotionConfig,
    SimulationConfig,
    SplitConfig,
)
from src.features.preprocess import (
    build_model_pipeline,
    coerce_total_charges,
    load_features_and_target,
    train_validation_test_split,
)

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 846.0,
}


def _synthetic_raw(n: int) -> dict:
    rows = []
    for i in range(n):
        churn = i % 3 == 0
        rows.append(
            {
                "customerID": f"API-{i:06d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": int(i % 3 == 0),
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": 2 if churn else 40 + (i % 30),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if churn else "DSL",
                "OnlineSecurity": "No" if churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if churn else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if churn else "Credit card (automatic)",
                "MonthlyCharges": 85.0 if churn else 25.0,
                "TotalCharges": str(170.0 if churn else 1000.0),
                "Churn": "Yes" if churn else "No",
            }
        )
    import pandas as pd

    return pd.DataFrame(rows)


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    """Train a small model, promote it as champion in a temp MODEL_DIR."""
    config = AppConfig(
        data_url="http://example.com",
        raw_path=tmp_path / "raw.csv",
        processed_dir=tmp_path / "processed",
        split=SplitConfig(0.2, 0.2, 42),
        model=ModelConfig("logistic_regression", {"C": 1.0, "max_iter": 1000}, 42),
        promotion=PromotionConfig(0.6, 0.5, 0.01, "validation"),
        drift=DriftConfig("train", tmp_path / "drift", 0.3),
        simulation=SimulationConfig(100, 42),
    )
    raw = coerce_total_charges(_synthetic_raw(400))
    splits = train_validation_test_split(raw, config)
    X, y = load_features_and_target(splits["train"])
    pipeline = build_model_pipeline(config).fit(X, y)

    champion_dir = tmp_path / "models" / "champion"
    champion_dir.mkdir(parents=True)
    joblib.dump(pipeline, champion_dir / "model.joblib")
    (champion_dir / "metadata.json").write_text(
        __import__("json").dumps(
            {
                "version": 1,
                "model_type": "logistic_regression",
                "promoted_at": "2026-01-01T00:00:00+00:00",
                "metrics": {"f1": 0.9, "recall": 0.9, "precision": 0.9, "accuracy": 0.9},
                "git_commit": None,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    import src.api.main as api_main

    api_main._state["model"] = None
    api_main._state["metadata"] = {}
    api_main.stats = type(api_main.stats)()  # reset shared counters
    with TestClient(api_main.app) as client:
        yield client, tmp_path


def test_health_ok(api_env):
    client, _ = api_env
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(api_env):
    client, _ = api_env
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == 1
    assert body["status"] == "serving"
    assert "f1" in body["metrics"]


def test_predict_valid_customer(api_env):
    client, _ = api_env
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["prediction_label"] in ("Yes", "No")
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == 1


def test_predict_high_risk_customer(api_env):
    client, _ = api_env
    high_risk = dict(
        VALID_CUSTOMER,
        tenure=1,
        InternetService="Fiber optic",
        Contract="Month-to-month",
        MonthlyCharges=95.0,
    )
    low_risk = dict(
        VALID_CUSTOMER,
        tenure=60,
        InternetService="DSL",
        OnlineSecurity="Yes",
        Contract="Two year",
        MonthlyCharges=25.0,
    )
    high = client.post("/predict", json=high_risk).json()
    low = client.post("/predict", json=low_risk).json()
    assert high["probability"] > low["probability"]


def test_predict_null_total_charges(api_env):
    client, _ = api_env
    customer = dict(VALID_CUSTOMER, TotalCharges=None)
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    assert 0.0 <= response.json()["probability"] <= 1.0


def test_predict_rejects_invalid_input(api_env):
    client, _ = api_env
    bad = dict(VALID_CUSTOMER, tenure=999)
    assert client.post("/predict", json=bad).status_code == 422
    bad = dict(VALID_CUSTOMER, gender=123)
    assert client.post("/predict", json=bad).status_code == 422
    bad = dict(VALID_CUSTOMER, unexpected_field="x")
    assert client.post("/predict", json=bad).status_code == 422


def test_stats_endpoint(api_env):
    client, _ = api_env
    client.post("/predict", json=VALID_CUSTOMER)
    client.post("/predict", json=VALID_CUSTOMER)
    response = client.get("/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["stats"]["predictions"] == 2
    assert body["model_version"] == 1


def test_predict_returns_503_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "empty"))
    monkeypatch.chdir(tmp_path)
    import src.api.main as api_main

    api_main._state["model"] = None
    api_main._state["metadata"] = {}
    with TestClient(api_main.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        response = client.post("/predict", json=VALID_CUSTOMER)
        assert response.status_code == 503
        assert client.get("/model/info").status_code == 503
