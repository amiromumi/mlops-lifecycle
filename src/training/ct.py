"""Continuous Training (CT) orchestration.

Flow:
1. Obtain incoming data (a real file if provided, otherwise simulated).
2. Validate it (same rules as the base pipeline) - hard failure stops CT.
3. Run drift detection against the training distribution.
4. Decide whether to train a candidate:
   - significant data drift -> train a candidate for evaluation, or
   - force=True (manual / scheduled run) always trains a candidate.
   Drift alone NEVER promotes anything; it only triggers evaluation.
5. Train the candidate on train + validated incoming data.
6. Evaluate the candidate on the fixed comparison split (validation).
7. Compare against the champion and promote only if quality gates pass.
8. Write a machine-readable result to reports/ct/ct_result.json.

Known limitation: real production labels are unavailable in this project,
so incoming data (including its labels) is SIMULATED. This is a lab scenario
demonstrating the mechanics of a CT loop, not real-world retraining.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from src.config import AppConfig, load_config
from src.data.validate import ValidationError, run_validation
from src.evaluation.evaluate import evaluate_split
from src.features.preprocess import (
    build_model_pipeline,
    coerce_total_charges,
    load_features_and_target,
)
from src.monitoring.drift import run_drift_report
from src.monitoring.simulate_data import generate_incoming_data
from src.registry.model_manager import (
    DEFAULT_MODELS_DIR,
    decide_promotion,
    load_champion_metadata,
    promote_candidate,
)

logger = logging.getLogger(__name__)


def _train_candidate(
    combined_train: pd.DataFrame, config: AppConfig, output_path: Path
) -> Path:
    X, y = load_features_and_target(combined_train)
    pipeline = build_model_pipeline(config)
    pipeline.fit(X, y)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return output_path


def run_ct(
    config: AppConfig,
    incoming_path: Path | None = None,
    force_retrain: bool = True,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = Path("reports"),
) -> dict:
    """Execute one full CT cycle and return the machine-readable result."""
    result = {
        "started_at": datetime.now(UTC).isoformat(),
        "incoming_source": None,
        "data_valid": False,
        "drift": None,
        "retrain_triggered": False,
        "candidate_trained": False,
        "candidate_metrics": None,
        "champion_metrics": None,
        "promotion": None,
        "status": None,
    }

    # 1-2. Incoming data + validation (fail fast, keep the current champion).
    if incoming_path is not None and Path(incoming_path).exists():
        incoming = pd.read_csv(incoming_path)
        result["incoming_source"] = str(incoming_path)
    else:
        reference = pd.read_csv(config.processed_dir / "train.csv")
        incoming = generate_incoming_data(
            reference, config.simulation.n_rows, config.simulation.random_state
        )
        result["incoming_source"] = "simulated (reference-like)"

    try:
        run_validation(incoming)
    except ValidationError as exc:
        result["status"] = "invalid_data"
        result["error"] = str(exc)
        _write_result(result, reports_dir)
        logger.error("Incoming data failed validation, CT stopped: %s", exc)
        return result
    result["data_valid"] = True

    # Normalize incoming data (e.g. string TotalCharges -> float) so the
    # drift comparison sees consistent dtypes, then detect drift.
    incoming = coerce_total_charges(incoming)

    # 3. Drift detection against the training distribution.
    reference = pd.read_csv(
        config.processed_dir / f"{config.drift.reference_split}.csv"
    )
    drift_summary = run_drift_report(
        reference, incoming, config.drift, output_dir=reports_dir / "drift"
    )
    result["drift"] = drift_summary

    # 4. Retrain policy: significant drift, or forced (manual/scheduled) run.
    result["retrain_triggered"] = force_retrain or drift_summary["significant_drift"]
    if not result["retrain_triggered"]:
        result["status"] = "no_retrain_needed"
        _write_result(result, reports_dir)
        logger.info("No significant drift and retraining not forced. Keeping champion.")
        return result

    # 5. Train candidate on train + incoming (both validated, same schema).
    train = pd.read_csv(config.processed_dir / "train.csv")
    combined = pd.concat([train, coerce_total_charges(incoming)], ignore_index=True)
    candidate_path = models_dir / "candidate" / "model.joblib"
    _train_candidate(combined, config, candidate_path)
    result["candidate_trained"] = True

    # 6. Evaluate candidate on the fixed comparison split.
    comparison_df = pd.read_csv(
        config.processed_dir / f"{config.promotion.comparison_split}.csv"
    )
    candidate_model = joblib.load(candidate_path)
    candidate_metrics = evaluate_split(candidate_model, comparison_df)
    result["candidate_metrics"] = {
        k: v for k, v in candidate_metrics.items() if k != "confusion_matrix"
    }
    result["candidate_metrics"]["confusion_matrix"] = candidate_metrics[
        "confusion_matrix"
    ]

    # 7. Compare with champion.
    champion_meta = load_champion_metadata(models_dir)
    champion_metrics = champion_meta.get("metrics") if champion_meta else None
    result["champion_metrics"] = champion_metrics

    decision = decide_promotion(
        {k: candidate_metrics[k] for k in candidate_metrics},
        champion_metrics,
        config,
    )

    # 8. Promote or reject.
    if decision.accepted:
        metadata = promote_candidate(
            candidate_path,
            candidate_metrics,
            config,
            models_dir,
            promotion_reason="CT run passed quality gates",
        )
        result["promotion"] = {
            "accepted": True,
            "new_version": metadata["version"],
            "reasons": decision.reasons,
        }
        result["status"] = "promoted"
    else:
        result["promotion"] = {
            "accepted": False,
            "reasons": decision.reasons,
            "comparisons": decision.comparisons,
        }
        result["status"] = "rejected"
        logger.warning("Candidate rejected: %s", decision.reasons)

    _write_result(result, reports_dir)
    return result


def _write_result(result: dict, reports_dir: Path) -> None:
    out = Path(reports_dir) / "ct"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ct_result.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    logger.info("CT result written to %s (status=%s)", path, result["status"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run one continuous-training cycle")
    parser.add_argument(
        "--incoming", default=None, help="path to incoming data CSV (raw schema)"
    )
    parser.add_argument(
        "--no-force",
        action="store_true",
        help="only retrain when significant drift is detected",
    )
    args = parser.parse_args()

    run_ct(
        load_config(),
        incoming_path=Path(args.incoming) if args.incoming else None,
        force_retrain=not args.no_force,
    )
