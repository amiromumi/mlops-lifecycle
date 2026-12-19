"""FastAPI application serving the champion churn model.

The API loads models/champion/model.joblib (the approved model), never a
candidate. The saved scikit-learn Pipeline contains the fitted
preprocessing, so no preprocessing is re-implemented here.
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.api.schemas import (
    CustomerFeatures,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
)
from src.monitoring.performance import PredictionStats, PredictionTimer

logger = logging.getLogger(__name__)

_state: dict = {"model": None, "metadata": {}}
stats = PredictionStats()


def _champion_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", "models")) / "champion"


def _load_champion() -> None:
    champion = _champion_dir()
    model_path = champion / "model.joblib"
    metadata_path = champion / "metadata.json"
    if model_path.exists():
        _state["model"] = joblib.load(model_path)
        if metadata_path.exists():
            _state["metadata"] = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        logger.info("Champion model loaded from %s", model_path)
    else:
        logger.warning("Champion model not found at %s", model_path)
        _state["model"] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
    _load_champion()
    yield


app = FastAPI(
    title="mlops-lifecycle churn API",
    description="Customer churn prediction served from the champion model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if _state["model"] is not None else "degraded",
        model_loaded=_state["model"] is not None,
    )


@app.get("/model/info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    meta = _state["metadata"]
    if not meta:
        raise HTTPException(status_code=503, detail="No champion model is loaded")
    return ModelInfo(
        model_version=meta.get("version"),
        model_type=meta.get("model_type"),
        promoted_at=meta.get("promoted_at"),
        metrics=meta.get("metrics"),
        git_commit=meta.get("git_commit"),
        status="serving",
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    if _state["model"] is None:
        stats.record_error()
        raise HTTPException(status_code=503, detail="Model is not loaded")

    try:
        features = customer.model_dump()
        row = {k: [v] for k, v in features.items()}
        frame = pd.DataFrame(row)
        # An unknown TotalCharges arrives as None -> NaN; the pipeline's
        # fitted median imputer handles it exactly like in training.
        if features["TotalCharges"] is None:
            frame["TotalCharges"] = float("nan")

        with PredictionTimer() as timer:
            probability = float(_state["model"].predict_proba(frame)[0][1])
            prediction = int(probability >= 0.5)
        stats.record_prediction(probability, timer.elapsed)
        return PredictionResponse(
            prediction=prediction,
            prediction_label="Yes" if prediction else "No",
            probability=round(probability, 6),
            model_version=_state["metadata"].get("version"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        stats.record_error()
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


@app.get("/stats")
def monitoring_stats() -> JSONResponse:
    """Privacy-safe serving statistics (no customer data)."""
    return JSONResponse(
        {
            "model_version": _state["metadata"].get("version"),
            "stats": stats.snapshot(),
        }
    )
