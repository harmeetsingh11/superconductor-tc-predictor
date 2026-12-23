import json

import numpy as np
import pytest
import xgboost as xgb
from pydantic import ValidationError

from superconductor_tc.artifacts import METADATA_FILE, MODEL_FILES, QUANTILE_FILE, REGRESSOR_FILE
from superconductor_tc.config import PROJECT_ROOT
from superconductor_tc.dataset import load_clean_dataset
from superconductor_tc.features import FEATURE_COLUMNS, FormulaFeaturizer
from superconductor_tc.training import TrainConfig, best_f1_threshold, save_artifacts, train

CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"


def test_project_config_is_valid():
    config = TrainConfig.from_yaml(CONFIG_PATH)
    assert config.regressor.n_estimators > 0
    assert config.intervals.quantiles == (0.1, 0.9)


def test_config_rejects_typos_and_invalid_values():
    base = TrainConfig.from_yaml(CONFIG_PATH).model_dump()
    with pytest.raises(ValidationError, match="lerning_rate"):
        TrainConfig.model_validate({**base, "lerning_rate": 0.1})
    with pytest.raises(ValidationError, match="subsample"):
        TrainConfig.model_validate({**base, "regressor": {**base["regressor"], "subsample": 8}})


def test_best_f1_threshold_separates_the_classes():
    labels = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    assert 0.3 < best_f1_threshold(labels, proba) <= 0.6


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """Fast end-to-end run of the real training code: a data subset and tiny models."""
    settings = TrainConfig.from_yaml(CONFIG_PATH).model_dump()
    for model in ("regressor", "classifier"):
        settings[model].update(n_estimators=30, max_depth=4)
    settings["threshold_folds"] = 3
    config = TrainConfig.model_validate(settings)

    data = load_clean_dataset().sample(4000, random_state=0)
    result = train(config, data=data)
    output = tmp_path_factory.mktemp("models")
    return result, save_artifacts(result, output), output


def test_all_artifacts_are_written(small_run):
    _, paths, output = small_run
    assert {p.name for p in paths} == {*MODEL_FILES, METADATA_FILE}
    assert all((output / name).stat().st_size > 0 for name in (*MODEL_FILES, METADATA_FILE))


def test_metadata_has_what_the_service_needs(small_run):
    _, _, output = small_run
    metadata = json.loads((output / METADATA_FILE).read_text())
    assert metadata["feature_names"] == FEATURE_COLUMNS
    assert 0 < metadata["decision_threshold"] < 1
    assert "*" in metadata["intervals"]["margins"]
    assert "Cu" in metadata["elements_seen_in_training"]
    assert len(metadata["model_id"]) == 12


def test_metrics_are_sensible_even_for_tiny_models(small_run):
    metrics = small_run[0].metadata["test_metrics"]
    assert metrics["regression"]["rmse"] < 25
    assert metrics["classification"]["roc_auc"] > 0.85
    assert 0.6 < metrics["intervals"]["coverage"]["all"] <= 1
    assert set(metrics["regression_by_family"]) == {"cuprate", "iron-based", "other"}


def test_saved_models_reload_with_identical_predictions(small_run):
    result, _, output = small_run
    X = FormulaFeaturizer().transform(["YBa2Cu3O7", "MgB2", "Nb3Sn"])

    regressor = xgb.XGBRegressor()
    regressor.load_model(output / REGRESSOR_FILE)
    np.testing.assert_allclose(regressor.predict(X), result.regressor.predict(X), rtol=1e-6)

    quantile = xgb.XGBRegressor()
    quantile.load_model(output / QUANTILE_FILE)
    bounds = quantile.predict(X)
    assert bounds.shape == (3, 2)
    np.testing.assert_allclose(bounds, result.quantile.predict(X), rtol=1e-6)
