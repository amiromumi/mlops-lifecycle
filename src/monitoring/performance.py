"""Serving-time monitoring helpers.

Collects lightweight, privacy-safe statistics about predictions and, when
labels become available, computes real model performance metrics.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from src.evaluation.evaluate import compute_metrics


@dataclass
class PredictionStats:
    """Thread-safe in-memory counters for the serving layer.

    No customer data is stored: only aggregate counts and probabilities.
    """

    predictions: int = 0
    errors: int = 0
    positive_predictions: int = 0
    _probability_sum: float = 0.0
    _latency_sum: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_prediction(self, probability: float, latency_seconds: float) -> None:
        with self._lock:
            self.predictions += 1
            self._probability_sum += probability
            self._latency_sum += latency_seconds
            if probability >= 0.5:
                self.positive_predictions += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            n = self.predictions
            return {
                "predictions": n,
                "errors": self.errors,
                "positive_predictions": self.positive_predictions,
                "positive_rate": round(self.positive_predictions / n, 6) if n else None,
                "avg_probability": round(self._probability_sum / n, 6) if n else None,
                "avg_latency_ms": round(self._latency_sum / n * 1000, 3) if n else None,
            }


class PredictionTimer:
    """Context manager that measures prediction latency."""

    def __enter__(self) -> PredictionTimer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.elapsed = time.perf_counter() - self.start


def compute_performance(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute real model metrics once ground-truth labels arrive."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    return compute_metrics(y_true, y_pred)
