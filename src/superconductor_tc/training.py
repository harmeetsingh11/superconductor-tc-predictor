"""Train the final models and save them for the prediction service.

Reproduces the procedure chosen in notebook.ipynb (sections 13-16):

1. Clean data and the same hold-out test split as the notebook.
2. XGBoost regressor for Tc, trained on the training set.
3. XGBoost classifier for Tc >= 77 K. Its decision threshold maximises F1 on
   out-of-fold predictions over the training set (the test set is never used for it).
4. XGBoost quantile model for the interval ends, trained on part of the training set and
   conformally calibrated, per material family, on the rest (superconductor_tc.intervals).
5. Each model is evaluated once on the test set, and the evaluated models are the ones
   saved: what is tested is what is shipped.

Artifacts: three XGBoost models in XGBoost's own binary format (.ubj: portable, and unlike
pickle it cannot execute code when loaded) plus metadata.json with the configuration,
test metrics, decision threshold, interval margins, data checksum and library versions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from superconductor_tc import __version__
from superconductor_tc.artifacts import (
    CLASSIFIER_FILE,
    METADATA_FILE,
    QUANTILE_FILE,
    REGRESSOR_FILE,
)
from superconductor_tc.config import CHECKSUM_FILE, LIQUID_NITROGEN_K, RAW_DIR
from superconductor_tc.data import files_are_valid, sha256_of
from superconductor_tc.dataset import EXCLUDED_MATERIALS, clean, load_raw
from superconductor_tc.elements import ELEMENTS
from superconductor_tc.features import FEATURE_COLUMNS, FormulaFeaturizer
from superconductor_tc.intervals import apply_margins, calibrate_margins
from superconductor_tc.modeling import classification_metrics, regression_metrics, split_train_test

logger = logging.getLogger(__name__)

FAMILIES = ("cuprate", "iron-based", "other")


# --------------------------------------------------------------------------------------
# Configuration (validated, so a typo in configs/train.yaml fails fast with a clear error)
# --------------------------------------------------------------------------------------
class BoosterParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_depth: int = Field(gt=0)
    n_estimators: int = Field(gt=0)
    min_child_weight: float = Field(default=1.0, ge=0)
    subsample: float = Field(default=1.0, gt=0, le=1)
    colsample_bytree: float = Field(default=1.0, gt=0, le=1)


class IntervalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    coverage: float = Field(gt=0, lt=1)
    calibration_size: float = Field(gt=0, lt=1)
    min_group_size: int = Field(ge=1)

    @property
    def quantiles(self) -> tuple[float, float]:
        """Lower and upper quantile, e.g. (0.1, 0.9) for 80% coverage."""
        tail = (1 - self.coverage) / 2
        return round(tail, 6), round(1 - tail, 6)


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    test_size: float = Field(default=0.2, gt=0, lt=1)
    learning_rate: float = Field(gt=0, le=1)
    regressor: BoosterParams
    classifier: BoosterParams
    threshold_folds: int = Field(default=5, ge=2)
    intervals: IntervalConfig

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
@dataclass
class TrainingResult:
    regressor: xgb.XGBRegressor
    classifier: xgb.XGBClassifier
    quantile: xgb.XGBRegressor
    metadata: dict


def best_f1_threshold(y_true, proba) -> float:
    """Probability threshold (0.05-0.95, step 0.01) with the highest F1 score."""
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in thresholds]
    return float(round(thresholds[int(np.argmax(scores))], 2))


def _common_params(config: TrainConfig) -> dict:
    return {
        "tree_method": "hist",
        "learning_rate": config.learning_rate,
        "random_state": config.seed,
        "n_jobs": -1,
    }


def train(config: TrainConfig, data: pd.DataFrame | None = None) -> TrainingResult:
    """Train, calibrate and evaluate all three models. `data` defaults to the clean dataset."""
    started = time.perf_counter()
    data_checksum = excluded_rows = None
    if data is None:
        if not files_are_valid():
            raise RuntimeError("Training data missing or corrupted; run `make data`.")
        raw = load_raw()
        excluded_rows = int(raw["material"].isin(EXCLUDED_MATERIALS).sum())
        data = clean(raw)
        data_checksum = sha256_of(RAW_DIR / "unique_m.csv")

    train_df, test_df = split_train_test(data, test_size=config.test_size, seed=config.seed)
    featurizer = FormulaFeaturizer()
    X_train = featurizer.transform(train_df["material"])
    X_test = featurizer.transform(test_df["material"])
    y_train, c_train = train_df["tc"], train_df["above_77k"]
    logger.info("Data: %d training and %d test materials", len(train_df), len(test_df))

    # 1. Regressor -------------------------------------------------------------------
    regressor = xgb.XGBRegressor(**_common_params(config), **config.regressor.model_dump())
    regressor.fit(X_train, y_train)
    test_pred = regressor.predict(X_test)
    logger.info("Regressor trained (%d trees)", config.regressor.n_estimators)

    # 2. Classifier and its decision threshold ---------------------------------------
    classifier = xgb.XGBClassifier(**_common_params(config), **config.classifier.model_dump())
    folds = StratifiedKFold(config.threshold_folds, shuffle=True, random_state=config.seed)
    oof_proba = cross_val_predict(classifier, X_train, c_train, cv=folds, method="predict_proba")
    threshold = best_f1_threshold(c_train, oof_proba[:, 1])
    classifier.fit(X_train, c_train)
    test_proba = classifier.predict_proba(X_test)[:, 1]
    logger.info("Classifier trained; decision threshold %.2f", threshold)

    # 3. Quantile model + conformal calibration (same split as the notebook) -----------
    X_fit, X_cal, y_fit, y_cal, family_fit, family_cal = train_test_split(
        X_train, y_train, train_df["family"],
        test_size=config.intervals.calibration_size, random_state=config.seed, stratify=c_train,
    )  # fmt: skip
    quantile = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=np.array(config.intervals.quantiles),
        **_common_params(config),
        **config.regressor.model_dump(),
    )
    quantile.fit(X_fit, y_fit)
    cal_bounds = quantile.predict(X_cal)
    margins = calibrate_margins(
        cal_bounds[:, 0], cal_bounds[:, 1], y_cal, family_cal,
        coverage=config.intervals.coverage, min_group_size=config.intervals.min_group_size,
    )  # fmt: skip
    margins = {str(group): float(margin) for group, margin in margins.items()}
    test_bounds = quantile.predict(X_test)
    low, high = apply_margins(test_bounds[:, 0], test_bounds[:, 1], test_df["family"], margins)
    logger.info("Interval model trained and calibrated: margins %s", margins)

    # 4. Test-set evaluation -----------------------------------------------------------
    metrics = _evaluate(test_df, test_pred, test_proba, threshold, test_bounds, low, high)
    logger.info(
        "Test set: RMSE %.2f K, R² %.3f | ROC AUC %.3f, PR AUC %.3f | interval coverage %.3f",
        metrics["regression"]["rmse"], metrics["regression"]["r2"],
        metrics["classification"]["roc_auc"], metrics["classification"]["pr_auc"],
        metrics["intervals"]["coverage"]["all"],
    )  # fmt: skip

    present = X_train[[f"frac_{e}" for e in ELEMENTS]].to_numpy().any(axis=0)
    metadata = {
        "model_id": _model_id(config, data_checksum),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_seconds": round(time.perf_counter() - started, 1),
        "package_version": __version__,
        "versions": {
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data": {
            "file": "data/raw/unique_m.csv",
            "sha256": data_checksum,
            "checksum_file": CHECKSUM_FILE.name,
            "excluded_raw_rows": excluded_rows,
            "clean_materials": len(data),
            "train_materials": len(train_df),
            "test_materials": len(test_df),
        },
        "config": config.model_dump(),
        "feature_names": list(FEATURE_COLUMNS),
        "elements_seen_in_training": [e for e, seen in zip(ELEMENTS, present, strict=True) if seen],
        "families": list(FAMILIES),
        "liquid_nitrogen_k": LIQUID_NITROGEN_K,
        "decision_threshold": threshold,
        "intervals": {
            "coverage": config.intervals.coverage,
            "quantiles": list(config.intervals.quantiles),
            "margins": margins,
        },
        "test_metrics": metrics,
    }
    return TrainingResult(regressor, classifier, quantile, metadata)


def _evaluate(test_df, test_pred, test_proba, threshold, raw_bounds, low, high) -> dict:
    y, labels, family = test_df["tc"].to_numpy(), test_df["above_77k"].to_numpy(), test_df["family"]
    predicted_labels = (test_proba >= threshold).astype(int)

    def coverage(lo, hi, mask):
        return float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])))

    masks = {"all": np.ones(len(y), dtype=bool)}
    masks.update({f: (family == f).to_numpy() for f in FAMILIES})
    return {
        "regression": regression_metrics(y, test_pred),
        "regression_by_family": {
            f: {
                "materials": int(masks[f].sum()),
                **regression_metrics(y[masks[f]], test_pred[masks[f]]),
            }
            for f in FAMILIES
        },
        "classification": {
            **classification_metrics(labels, test_proba),
            "threshold": threshold,
            "precision": float(precision_score(labels, predicted_labels)),
            "recall": float(recall_score(labels, predicted_labels)),
            "f1": float(f1_score(labels, predicted_labels)),
        },
        "intervals": {
            "coverage_before_calibration": {
                k: coverage(raw_bounds[:, 0], raw_bounds[:, 1], m) for k, m in masks.items()
            },
            "coverage": {k: coverage(low, high, m) for k, m in masks.items()},
            "mean_width_k": {k: float(np.mean(high[m] - low[m])) for k, m in masks.items()},
        },
    }


def _model_id(config: TrainConfig, data_checksum: str | None) -> str:
    """Short, deterministic ID of the training inputs (configuration + data)."""
    payload = json.dumps(config.model_dump(), sort_keys=True) + str(data_checksum)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------
def save_artifacts(result: TrainingResult, output_dir: Path) -> list[Path]:
    """Write the three models and metadata.json to output_dir. Returns the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for model, name in [
        (result.regressor, REGRESSOR_FILE),
        (result.classifier, CLASSIFIER_FILE),
        (result.quantile, QUANTILE_FILE),
    ]:
        path = output_dir / name
        model.save_model(path)
        paths.append(path)
    metadata_path = output_dir / METADATA_FILE
    metadata_path.write_text(json.dumps(result.metadata, indent=2) + "\n", encoding="utf-8")
    paths.append(metadata_path)
    return paths
