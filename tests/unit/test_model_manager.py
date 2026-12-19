"""Tests for champion/candidate promotion logic."""
import json
from pathlib import Path

import pytest

from src.config import (
    AppConfig,
    DriftConfig,
    ModelConfig,
    PromotionConfig,
    SimulationConfig,
    SplitConfig,
)
from src.registry.model_manager import (
    decide_promotion,
    load_champion_metadata,
    promote_candidate,
)


@pytest.fixture
def promotion_config() -> PromotionConfig:
    return PromotionConfig(
        min_f1=0.60,
        min_recall=0.50,
        max_regression=0.01,
        comparison_split="validation",
    )


@pytest.fixture
def app_config(promotion_config, tmp_path) -> AppConfig:
    return AppConfig(
        data_url="http://example.com/data.csv",
        raw_path=Path("data/raw/test.csv"),
        processed_dir=tmp_path / "processed",
        split=SplitConfig(test_size=0.2, validation_size=0.2, random_state=42),
        model=ModelConfig(
            type="logistic_regression",
            logistic_regression={"C": 1.0, "max_iter": 1000},
            random_state=42,
        ),
        promotion=promotion_config,
        drift=DriftConfig("train", tmp_path / "drift", 0.3),
        simulation=SimulationConfig(n_rows=100, random_state=42),
    )


def _metrics(f1, recall, precision=0.7, accuracy=0.8):
    return {"f1": f1, "recall": recall, "precision": precision, "accuracy": accuracy}


def test_promotion_accepted_when_better(app_config):
    champion = _metrics(0.62, 0.55)
    candidate = _metrics(0.65, 0.58)
    decision = decide_promotion(candidate, champion, app_config)
    assert decision.accepted
    assert decision.comparisons["f1"]["delta"] == pytest.approx(0.03)


def test_promotion_rejected_below_absolute_thresholds(app_config):
    candidate = _metrics(0.55, 0.58)
    decision = decide_promotion(candidate, None, app_config)
    assert not decision.accepted
    assert any("min_f1" in r for r in decision.reasons)


def test_promotion_rejected_on_regression(app_config):
    champion = _metrics(0.65, 0.58)
    candidate = _metrics(0.63, 0.40)
    decision = decide_promotion(candidate, champion, app_config)
    assert not decision.accepted
    assert any("regression on recall" in r for r in decision.reasons)


def test_promotion_tolerates_small_regression(app_config):
    champion = _metrics(0.65, 0.58)
    candidate = _metrics(0.645, 0.575)
    decision = decide_promotion(candidate, champion, app_config)
    assert decision.accepted


def test_first_model_has_no_regression_gate(app_config):
    candidate = _metrics(0.61, 0.51)
    decision = decide_promotion(candidate, None, app_config)
    assert decision.accepted


def test_promote_candidate_versions_and_metadata(app_config, tmp_path, sample_raw_df):
    import joblib

    from src.features.preprocess import build_model_pipeline, load_features_and_target

    X, y = load_features_and_target(sample_raw_df)
    model_path = tmp_path / "candidate" / "model.joblib"
    model_path.parent.mkdir()
    joblib.dump(build_model_pipeline(app_config).fit(X, y), model_path)

    metrics = _metrics(0.65, 0.58)
    meta1 = promote_candidate(model_path, metrics, app_config, tmp_path, "test")
    assert meta1["version"] == 1
    assert (tmp_path / "champion" / "model.joblib").exists()

    meta2 = promote_candidate(model_path, metrics, app_config, tmp_path, "test 2")
    assert meta2["version"] == 2
    assert meta2["previous_version"] == 1

    loaded = load_champion_metadata(tmp_path)
    assert loaded["version"] == 2
    assert json.loads(json.dumps(loaded))["metrics"]["f1"] == 0.65


def test_load_champion_metadata_missing(tmp_path):
    assert load_champion_metadata(tmp_path) is None
