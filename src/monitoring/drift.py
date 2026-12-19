"""Data drift detection using Evidently.

Compares a reference dataset (training distribution) with a current dataset
(incoming production-like data) and produces:
- an HTML report for humans (reports/drift/*.html)
- a machine-readable JSON summary (reports/drift/*.json)

Scientific note: data drift is a change in the input feature distribution.
It does NOT by itself prove that model quality has degraded. Concept drift
(a change in the feature->target relationship) and real performance
degradation require labeled observations, which this project simulates only
in lab scenarios. Retraining is never triggered by drift alone; a candidate
model must pass quality gates before promotion.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.config import DriftConfig

logger = logging.getLogger(__name__)

DRIFT_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
]


def run_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    config: DriftConfig,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> dict:
    """Compare reference vs current data and write drift reports.

    Returns a machine-readable summary:
    {dataset_drift, drift_share, drifted_features, n_columns, ...}
    """
    columns = [c for c in DRIFT_COLUMNS if c in reference.columns]
    ref = reference[columns].copy()
    cur = current[columns].copy()

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)

    raw = report.as_dict()
    drift_result = next(
        m["result"] for m in raw["metrics"] if "drift_by_columns" in m["result"]
    )
    drifted_features = sorted(
        col
        for col, info in drift_result["drift_by_columns"].items()
        if info["drift_detected"]
    )

    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = output_dir or config.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_dir / f"drift_report_{run_id}.html"))

    summary = {
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "columns_compared": columns,
        "n_columns_compared": len(columns),
        "n_drifted_columns": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_share": drift_result.get("share_of_drifted_columns", 0.0),
        "dataset_drift": bool(drift_result.get("dataset_drift", False)),
        "drift_share_threshold": config.drift_share_threshold,
        "significant_drift": (
            drift_result.get("share_of_drifted_columns", 0.0)
            >= config.drift_share_threshold
        ),
    }
    (out_dir / f"drift_report_{run_id}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Drift report: dataset_drift=%s, drifted_features=%s",
        summary["dataset_drift"],
        drifted_features,
    )
    return summary


if __name__ == "__main__":
    import argparse

    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run drift detection")
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", required=True, help="path to current data CSV")
    args = parser.parse_args()

    cfg = load_config()
    run_drift_report(
        pd.read_csv(args.reference),
        pd.read_csv(args.current),
        cfg.drift,
    )
