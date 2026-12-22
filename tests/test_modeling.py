import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from superconductor_tc.modeling import (
    classification_metrics,
    cv_classification,
    cv_regression,
    log_target,
    regression_metrics,
    split_train_test,
)


@pytest.fixture
def toy_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "material": [f"m{i}" for i in range(n)],
            "tc": rng.uniform(1, 120, n),
            "above_77k": (np.arange(n) % 5 == 0).astype(int),  # 20% positive
        }
    )


def test_split_is_disjoint_and_stratified(toy_data):
    train, test = split_train_test(toy_data, test_size=0.25)
    assert len(train) == 150 and len(test) == 50
    assert set(train["material"]).isdisjoint(test["material"])
    assert train["above_77k"].mean() == pytest.approx(test["above_77k"].mean(), abs=0.02)


def test_split_is_reproducible(toy_data):
    a, _ = split_train_test(toy_data)
    b, _ = split_train_test(toy_data)
    assert a.index.equals(b.index)


def test_log_target_predicts_in_original_units():
    X = np.arange(1, 50, dtype=float).reshape(-1, 1)
    y = np.exp(0.1 * X.ravel()) - 1  # exactly linear in log(1 + y)
    model = log_target(LinearRegression()).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, rtol=1e-6)


def test_regression_metrics_perfect_and_known_values():
    assert regression_metrics([1, 2, 3], [1, 2, 3]) == {"rmse": 0.0, "mae": 0.0, "r2": 1.0}
    m = regression_metrics([0, 0], [3, 4])
    assert m["rmse"] == pytest.approx(np.sqrt(12.5))
    assert m["mae"] == pytest.approx(3.5)


def test_classification_metrics_perfect_ranking():
    assert classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
    }


def test_cv_regression_returns_kelvin_scores(toy_data):
    X = toy_data[["tc"]]  # leaking the target makes a perfect linear model
    result = cv_regression(LinearRegression(), X, toy_data["tc"], n_folds=3)
    assert result["rmse"] == pytest.approx(0, abs=1e-9)
    assert result["r2"] == pytest.approx(1)
    baseline = cv_regression(DummyRegressor(), X, toy_data["tc"], n_folds=3)
    assert baseline["rmse"] > 10 and baseline["rmse_std"] >= 0


def test_cv_classification_scores(toy_data):
    X = toy_data[["above_77k"]]
    perfect = cv_classification(LogisticRegression(), X, toy_data["above_77k"], n_folds=3)
    assert perfect["roc_auc"] == pytest.approx(1)
    chance = cv_classification(DummyClassifier(), X, toy_data["above_77k"], n_folds=3)
    assert chance["roc_auc"] == pytest.approx(0.5)
