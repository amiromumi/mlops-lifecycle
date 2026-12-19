"""Pydantic schemas for the prediction API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input schema: the 19 feature columns of the Telco churn dataset."""

    gender: str = Field(description="Female / Male")
    SeniorCitizen: int = Field(ge=0, le=1, description="1 if senior citizen")
    Partner: str = Field(description="Yes / No")
    Dependents: str = Field(description="Yes / No")
    tenure: int = Field(ge=0, le=72, description="months with the company")
    PhoneService: str = Field(description="Yes / No")
    MultipleLines: str = Field(description="Yes / No / No phone service")
    InternetService: str = Field(description="DSL / Fiber optic / No")
    OnlineSecurity: str = Field(description="Yes / No / No internet service")
    OnlineBackup: str = Field(description="Yes / No / No internet service")
    DeviceProtection: str = Field(description="Yes / No / No internet service")
    TechSupport: str = Field(description="Yes / No / No internet service")
    StreamingTV: str = Field(description="Yes / No / No internet service")
    StreamingMovies: str = Field(description="Yes / No / No internet service")
    Contract: str = Field(description="Month-to-month / One year / Two year")
    PaperlessBilling: str = Field(description="Yes / No")
    PaymentMethod: str = Field(
        description="Electronic check / Mailed check / "
        "Bank transfer (automatic) / Credit card (automatic)"
    )
    MonthlyCharges: float = Field(ge=0, le=350)
    TotalCharges: float | None = Field(
        default=None, ge=0, description="total amount charged; null if unknown"
    )

    model_config = {"extra": "forbid"}


class PredictionResponse(BaseModel):
    prediction: int = Field(description="1 = churn, 0 = no churn")
    prediction_label: str = Field(description="'Yes' (churn) or 'No'")
    probability: float = Field(description="predicted churn probability")
    model_version: int | None = Field(description="champion model version")


class ModelInfo(BaseModel):
    model_version: int | None
    model_type: str | None
    promoted_at: str | None
    metrics: dict | None
    git_commit: str | None
    status: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
