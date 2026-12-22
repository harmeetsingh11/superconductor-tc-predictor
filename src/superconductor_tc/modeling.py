"""Shared modelling utilities: the train/test split, cross-validation and metrics.

The notebook (model selection) and `train.py` (final model) both use these functions,
so the test set and the way models are scored are identical in both places.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5


def split_train_test(
    data: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a test set, stratified by the 77 K label.

    `data` must be the cleaned table (one row per unique composition), so this random
    split is automatically grouped by material: no material is on both sides.
    """
    train, test = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=data["above_77k"]
    )
    return train, test


def log_target(regressor) -> TransformedTargetRegressor:
    """Wrap a regressor so it learns log(1 + Tc) but predicts (and is scored) in kelvin."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """RMSE, MAE (kelvin) and R²."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, proba) -> dict[str, float]:
    """ROC AUC and PR AUC (average precision) from predicted probabilities."""
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
    }


def _summarise(scores: dict, names: dict[str, str], sign: dict[str, int]) -> dict[str, float]:
    summary = {}
    for name, key in names.items():
        values = sign[name] * scores[f"test_{key}"]
        summary[name] = float(values.mean())
        summary[f"{name}_std"] = float(values.std())
    summary["fit_seconds"] = float(scores["fit_time"].mean())
    return summary


def cv_regression(model, X, y, n_folds: int = N_FOLDS, seed: int = SEED) -> dict[str, float]:
    """K-fold cross-validated RMSE, MAE and R² (mean and std over folds), in kelvin."""
    names = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
    scores = cross_validate(
        model, X, y, scoring=list(names.values()),
        cv=KFold(n_splits=n_folds, shuffle=True, random_state=seed),
    )  # fmt: skip
    return _summarise(scores, names, {"rmse": -1, "mae": -1, "r2": 1})


def cv_classification(model, X, y, n_folds: int = N_FOLDS, seed: int = SEED) -> dict[str, float]:
    """Stratified K-fold cross-validated ROC AUC and PR AUC (mean and std over folds)."""
    names = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}
    scores = cross_validate(
        model, X, y, scoring=list(names.values()),
        cv=StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed),
    )  # fmt: skip
    return _summarise(scores, names, {"roc_auc": 1, "pr_auc": 1})
