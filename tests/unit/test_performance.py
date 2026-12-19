"""Tests for serving-time monitoring helpers."""
from src.monitoring.performance import (
    PredictionStats,
    PredictionTimer,
    compute_performance,
)


def test_prediction_stats_aggregates():
    stats = PredictionStats()
    stats.record_prediction(0.8, 0.01)
    stats.record_prediction(0.3, 0.03)
    stats.record_error()

    snap = stats.snapshot()
    assert snap["predictions"] == 2
    assert snap["errors"] == 1
    assert snap["positive_predictions"] == 1
    assert snap["positive_rate"] == 0.5
    assert snap["avg_probability"] == 0.55
    assert 0 < snap["avg_latency_ms"] < 1000


def test_prediction_stats_empty_snapshot():
    snap = PredictionStats().snapshot()
    assert snap["predictions"] == 0
    assert snap["avg_probability"] is None


def test_prediction_timer_measures_elapsed():
    with PredictionTimer() as timer:
        sum(range(1000))
    assert timer.elapsed >= 0


def test_compute_performance_with_labels():
    metrics = compute_performance([1, 0, 1, 0], [1, 0, 0, 0])
    assert metrics["accuracy"] == 0.75
    assert metrics["recall"] == 0.5
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]


def test_compute_performance_length_mismatch():
    import pytest

    with pytest.raises(ValueError):
        compute_performance([1, 0], [1])
