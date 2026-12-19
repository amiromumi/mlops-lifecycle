"""Configuration loading utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SplitConfig:
    test_size: float
    validation_size: float
    random_state: int


@dataclass(frozen=True)
class ModelConfig:
    type: str
    logistic_regression: dict
    random_state: int


@dataclass(frozen=True)
class PromotionConfig:
    min_f1: float
    min_recall: float
    max_regression: float
    comparison_split: str


@dataclass(frozen=True)
class DriftConfig:
    reference_split: str
    report_dir: Path
    drift_share_threshold: float


@dataclass(frozen=True)
class SimulationConfig:
    n_rows: int
    random_state: int


@dataclass(frozen=True)
class AppConfig:
    data_url: str
    raw_path: Path
    processed_dir: Path
    split: SplitConfig
    model: ModelConfig
    promotion: PromotionConfig
    drift: DriftConfig
    simulation: SimulationConfig


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load params.yaml and return a typed configuration object."""
    path = config_path or PROJECT_ROOT / "params.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig(
        data_url=raw["data"]["url"],
        raw_path=Path(raw["data"]["raw_path"]),
        processed_dir=Path(raw["data"]["processed_dir"]),
        split=SplitConfig(**raw["split"]),
        model=ModelConfig(**raw["model"]),
        promotion=PromotionConfig(**raw["promotion"]),
        drift=DriftConfig(
            reference_split=raw["drift"]["reference_split"],
            report_dir=Path(raw["drift"]["report_dir"]),
            drift_share_threshold=raw["drift"]["drift_share_threshold"],
        ),
        simulation=SimulationConfig(**raw["simulation"]),
    )
