"""Evaluate a trained model pipeline on a dataset split."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import AppConfig, load_config
from src.features.preprocess import load_features_and_target

logger = logging.getLogger(__name__)

SPLIT_METRICS = ("accuracy", "precision", "recall", "f1")


def compute_metrics(y_true, y_pred) -> dict:
    """Return the standard metric set plus the confusion matrix."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(
            float(precision_score(y_true, y_pred, zero_division=0)), 6
        ),
        "recall": round(float(recall_score(y_true, y_pred)), 6),
        "f1": round(float(f1_score(y_true, y_pred)), 6),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_split(model, df: pd.DataFrame) -> dict:
    X, y = load_features_and_target(df)
    y_pred = model.predict(X)
    return compute_metrics(y, y_pred)


def load_split(config: AppConfig, split: str) -> pd.DataFrame:
    path = config.processed_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run preprocessing first.")
    return pd.read_csv(path)


def compute_baseline(df: pd.DataFrame) -> dict:
    """DummyClassifier baseline (majority class) for context.

    A model is only useful if it clearly beats this naive baseline.
    """
    _, y = load_features_and_target(df)
    dummy = DummyClassifier(strategy="most_frequent", random_state=0)
    dummy.fit(np.zeros((len(y), 1)), y)
    y_pred = dummy.predict(np.zeros((len(y), 1)))
    return compute_metrics(y, y_pred)


def run_evaluation(config: AppConfig, model_path: Path = Path("models/model.joblib")) -> dict:
    """Evaluate on validation (promotion decisions) and test (final report)."""
    model = joblib.load(model_path)

    results = {}
    for split in ("validation", "test"):
        df = load_split(config, split)
        results[split] = evaluate_split(model, df)
        logger.info(
            "%s: %s", split,
            {k: v for k, v in results[split].items() if k != "confusion_matrix"},
        )

    results["dummy_baseline"] = compute_baseline(
        load_split(config, "validation")
    )
    logger.info(
        "dummy_baseline (most_frequent): %s",
        {k: v for k, v in results["dummy_baseline"].items()
         if k != "confusion_matrix"},
    )

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    output_path = reports_dir / "metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Metrics written to %s", output_path)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_evaluation(load_config())
