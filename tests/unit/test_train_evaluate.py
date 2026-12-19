"""Tests for training reproducibility and evaluation metrics."""
import numpy as np
import pytest

from src.evaluation.evaluate import compute_metrics, evaluate_split
from src.features.preprocess import (
    build_model_pipeline,
    coerce_total_charges,
    load_features_and_target,
    train_validation_test_split,
)


@pytest.fixture
def trained_artifacts(sample_raw_df, test_config):
    df = coerce_total_charges(sample_raw_df)
    splits = train_validation_test_split(df, test_config)
    X_train, y_train = load_features_and_target(splits["train"])
    pipeline = build_model_pipeline(test_config)
    pipeline.fit(X_train, y_train)
    return pipeline, splits


def test_training_is_reproducible(sample_raw_df, test_config):
    df = coerce_total_charges(sample_raw_df)
    X, y = load_features_and_target(df)

    p1 = build_model_pipeline(test_config).fit(X, y)
    p2 = build_model_pipeline(test_config).fit(X, y)
    assert np.array_equal(p1.predict(X), p2.predict(X))


def test_evaluation_metrics_structure(trained_artifacts):
    pipeline, splits = trained_artifacts
    metrics = evaluate_split(pipeline, splits["validation"])
    for key in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= metrics[key] <= 1.0, key
    cm = metrics["confusion_matrix"]
    assert len(cm) == 2 and len(cm[0]) == 2
    assert cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1] == len(splits["validation"])


def test_compute_metrics_known_values():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 0, 1, 1]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == round(4 / 6, 6)
    assert m["precision"] == round(2 / 3, 6)
    assert m["recall"] == round(2 / 3, 6)
    assert m["f1"] == round(2 / 3, 6)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
