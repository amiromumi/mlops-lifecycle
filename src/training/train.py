"""Train the churn model on the training split and persist it."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from src.config import AppConfig, load_config
from src.features.preprocess import build_model_pipeline, load_features_and_target

logger = logging.getLogger(__name__)


def train_model(config: AppConfig) -> Path:
    """Fit the pipeline on the train split and save it to models/model.joblib."""
    train_path = config.processed_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run preprocessing first "
            "(python -m src.features.preprocess)."
        )

    train_df = pd.read_csv(train_path)
    X_train, y_train = load_features_and_target(train_df)

    pipeline = build_model_pipeline(config)
    pipeline.fit(X_train, y_train)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    train_accuracy = pipeline.score(X_train, y_train)
    metadata = {
        "model_type": config.model.type,
        "train_rows": len(train_df),
        "train_accuracy": round(float(train_accuracy), 6),
        "random_state": config.model.random_state,
    }
    (models_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Model saved to %s (train accuracy %.4f)", model_path, train_accuracy)
    return model_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_model(load_config())
