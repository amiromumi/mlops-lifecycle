"""Champion / Candidate model registry (file-based, intentionally simple).

Concepts:
- Champion: the currently approved model that serves production traffic.
- Candidate: a newly trained model that must pass quality gates before it
  may replace the champion.

State is stored on disk (models/champion, models/candidate) plus a JSON
metadata file for traceability (version, metrics, git commit, dataset hash).
A heavy external Model Registry is deliberately avoided at this stage.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.config import AppConfig

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path("models")
QUALITY_METRICS = ("f1", "recall", "precision", "accuracy")


@dataclass
class PromotionDecision:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    comparisons: dict = field(default_factory=dict)


def champion_dir(models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    return Path(models_dir) / "champion"


def candidate_dir(models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    return Path(models_dir) / "candidate"


def load_champion_metadata(models_dir: Path = DEFAULT_MODELS_DIR) -> dict | None:
    path = champion_dir(models_dir) / "metadata.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _file_md5(path: Path) -> str | None:
    try:
        return hashlib.md5(path.read_bytes()).hexdigest()
    except OSError:
        return None


def decide_promotion(
    candidate_metrics: dict,
    champion_metrics: dict | None,
    config: AppConfig,
) -> PromotionDecision:
    """Apply quality gates to a candidate model.

    Gates:
    1. Absolute thresholds: candidate F1 >= min_f1 and recall >= min_recall.
    2. Regression gate: if a champion exists, the candidate must not be worse
       than the champion by more than max_regression on any quality metric.
    Metrics are compared on the same fixed evaluation split
    (promotion.comparison_split) for fairness.
    """
    reasons: list[str] = []
    comparisons: dict = {}

    if candidate_metrics["f1"] < config.promotion.min_f1:
        reasons.append(
            f"candidate f1={candidate_metrics['f1']:.4f} < min_f1={config.promotion.min_f1}"
        )
    if candidate_metrics["recall"] < config.promotion.min_recall:
        reasons.append(
            f"candidate recall={candidate_metrics['recall']:.4f} "
            f"< min_recall={config.promotion.min_recall}"
        )

    if champion_metrics:
        for metric in QUALITY_METRICS:
            delta = round(candidate_metrics[metric] - champion_metrics[metric], 6)
            comparisons[metric] = {
                "champion": champion_metrics[metric],
                "candidate": candidate_metrics[metric],
                "delta": delta,
            }
            if delta < -config.promotion.max_regression:
                reasons.append(
                    f"regression on {metric}: {delta:+.4f} "
                    f"(max allowed {-config.promotion.max_regression})"
                )
    else:
        comparisons = {
            m: {"champion": None, "candidate": candidate_metrics[m], "delta": None}
            for m in QUALITY_METRICS
        }

    return PromotionDecision(
        accepted=len(reasons) == 0, reasons=reasons, comparisons=comparisons
    )


def promote_candidate(
    candidate_model_path: Path,
    candidate_metrics: dict,
    config: AppConfig,
    models_dir: Path = DEFAULT_MODELS_DIR,
    promotion_reason: str = "",
) -> dict:
    """Copy the candidate to models/champion and write traceable metadata."""
    src = Path(candidate_model_path)
    if not src.exists():
        raise FileNotFoundError(f"Candidate model not found: {src}")

    champion = champion_dir(models_dir)
    champion.mkdir(parents=True, exist_ok=True)
    previous = load_champion_metadata(models_dir)
    version = (previous["version"] + 1) if previous else 1

    shutil.copy2(src, champion / "model.joblib")
    metadata = {
        "version": version,
        "model_type": config.model.type,
        "promoted_at": datetime.now(UTC).isoformat(),
        "metrics": {m: candidate_metrics[m] for m in QUALITY_METRICS},
        "comparison_split": config.promotion.comparison_split,
        "reason": promotion_reason,
        "git_commit": _git_commit(),
        "model_md5": _file_md5(champion / "model.joblib"),
        "previous_version": previous["version"] if previous else None,
    }
    (champion / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Candidate promoted as champion version %d", version)
    return metadata


def bootstrap_champion(
    model_path: Path = Path("models/model.joblib"),
    metrics: dict | None = None,
    config: AppConfig | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict:
    """Initialize the champion from the pipeline's base model (version 1).

    This is a one-time bootstrap, not a promotion: it has no quality gate
    because there is no champion to compare against yet. Metrics, if
    provided, are recorded for traceability.
    """
    from src.config import load_config

    config = config or load_config()
    if load_champion_metadata(models_dir) is not None:
        logger.info("Champion already exists, skipping bootstrap.")
        return load_champion_metadata(models_dir)

    if metrics is None:
        report = Path("reports/metrics.json")
        if report.exists():
            all_metrics = json.loads(report.read_text(encoding="utf-8"))
            metrics = all_metrics.get("validation")

    return promote_candidate(
        model_path,
        metrics or {},
        config,
        models_dir,
        promotion_reason="initial bootstrap from base pipeline",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    bootstrap_champion()
