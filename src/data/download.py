"""Download the Telco Customer Churn dataset."""
from __future__ import annotations

import logging
from pathlib import Path

import requests

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def download_dataset(config: AppConfig | None = None) -> Path:
    """Download the raw dataset if it does not already exist locally."""
    cfg = config or load_config()
    target = cfg.raw_path
    if target.exists():
        logger.info("Dataset already exists at %s, skipping download.", target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s", cfg.data_url)
    response = requests.get(cfg.data_url, timeout=60)
    response.raise_for_status()
    target.write_bytes(response.content)
    logger.info("Dataset saved to %s (%d bytes)", target, len(response.content))
    return target


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_dataset()
