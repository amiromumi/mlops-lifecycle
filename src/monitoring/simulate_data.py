"""Generate synthetic incoming data for CT scenarios.

IMPORTANT: everything produced here is SIMULATED data used to exercise the
continuous-training loop in a lab setting. It is NOT real production data.

Two generators are provided:
- generate_incoming_data(..., drifted=False): bootstrap sample of the
  reference data with small noise (distribution approximately unchanged).
- generate_incoming_data(..., drifted=True): controlled distribution shifts
  on selected features (tenure, MonthlyCharges, Contract).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AppConfig

logger = logging.getLogger(__name__)


def generate_incoming_data(
    reference: pd.DataFrame,
    n_rows: int,
    random_state: int,
    drifted: bool = False,
) -> pd.DataFrame:
    """Bootstrap-sample rows from the reference dataset, optionally drifting.

    The result keeps the exact raw schema (including customerID and Churn)
    so it can flow through the same validation / preprocessing path as real
    incoming data. customerIDs are re-generated to guarantee uniqueness.
    """
    rng = np.random.default_rng(random_state)
    sampled = reference.sample(n=n_rows, replace=True, random_state=random_state)
    incoming = sampled.reset_index(drop=True).copy()

    incoming["customerID"] = [f"SYN-{random_state:04d}-{i:06d}" for i in range(n_rows)]

    if not drifted:
        noise = rng.normal(0, 1.0, n_rows)
        incoming["MonthlyCharges"] = np.clip(
            incoming["MonthlyCharges"] + noise, 0, 300
        ).round(2)
        logger.info("Generated %d reference-like synthetic rows.", n_rows)
        return incoming

    # Controlled drift scenario:
    # 1. tenure shifts towards short-tenure customers (new-customer influx).
    incoming["tenure"] = rng.integers(0, 15, n_rows)
    # 2. MonthlyCharges distribution shifts upward (price change).
    incoming["MonthlyCharges"] = np.clip(
        incoming["MonthlyCharges"] * 1.35 + rng.normal(0, 5, n_rows), 0, 350
    ).round(2)
    # 3. Contract mix moves towards month-to-month (business change).
    incoming["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_rows, p=[0.8, 0.15, 0.05]
    )
    incoming["TotalCharges"] = (
        incoming["MonthlyCharges"] * incoming["tenure"]
    ).round(2)
    logger.info("Generated %d drifted synthetic rows.", n_rows)
    return incoming


def write_incoming_file(
    reference: pd.DataFrame, path, config: AppConfig, drifted: bool
) -> Path:
    """Generate incoming data and persist it under data/incoming/."""
    incoming = generate_incoming_data(
        reference, config.simulation.n_rows, config.simulation.random_state, drifted
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming.to_csv(path, index=False)
    logger.info("Incoming data written to %s (drifted=%s)", path, drifted)
    return path


if __name__ == "__main__":
    import argparse

    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic incoming data")
    parser.add_argument(
        "--drifted", action="store_true", help="apply controlled distribution shifts"
    )
    parser.add_argument("--output", default=None, help="output CSV path")
    args = parser.parse_args()

    cfg = load_config()
    ref = pd.read_csv(cfg.processed_dir / "train.csv")
    out = args.output or (
        f"data/incoming/incoming_{'drifted' if args.drifted else 'stable'}.csv"
    )
    write_incoming_file(ref, out, cfg, args.drifted)
