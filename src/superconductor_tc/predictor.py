"""Load the trained models and turn chemical formulas into predictions.

`TcPredictor` is what the web service (predict.py) uses. It is independent of FastAPI, so
it can also be used from a notebook or a script, and it is tested on its own.

For each formula it returns:
- the predicted critical temperature (kelvin),
- a calibrated 80% prediction interval (conformalized quantile regression),
- the probability that Tc >= 77 K and the resulting yes/no answer,
- the material family,
- the features that pushed this prediction up or down most (SHAP contributions, kelvin),
- warnings, e.g. for elements the model never saw during training.

The post-processing rules are shared with the ONNX serverless function (postprocess.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import xgboost as xgb

from superconductor_tc.artifacts import (
    CLASSIFIER_FILE,
    METADATA_FILE,
    MODELS_DIR,
    QUANTILE_FILE,
    REGRESSOR_FILE,
)
from superconductor_tc.features import FEATURE_COLUMNS, FormulaFeaturizer
from superconductor_tc.formula import parse_formula
from superconductor_tc.postprocess import Prediction, build_predictions

__all__ = ["Prediction", "TcPredictor", "describe_feature"]

# Human-readable names for the engineered features, used in explanations.
FEATURE_DESCRIPTIONS = {
    "n_elements": "number of elements",
    "z_mean": "mean atomic number",
    "z_std": "spread of atomic numbers",
    "z_min": "lightest element (atomic number)",
    "z_max": "heaviest element (atomic number)",
    "period_mean": "mean periodic-table row",
    "group_mean": "mean periodic-table column",
    "group_std": "spread of periodic-table columns",
    "mixing_entropy": "mixing entropy",
    "max_fraction": "share of the most abundant element",
    "is_cuprate": "cuprate (contains Cu and O)",
    "is_iron_based": "iron-based superconductor",
}


def describe_feature(name: str) -> str:
    if name.startswith("frac_"):
        return f"{name.removeprefix('frac_')} fraction"
    return FEATURE_DESCRIPTIONS.get(name, name)


class TcPredictor:
    """The three trained models plus their metadata, loaded once and reused."""

    def __init__(self, models_dir: Path | str | None = None, top_k: int = 5):
        models_dir = Path(models_dir or os.environ.get("MODELS_DIR") or MODELS_DIR)
        metadata_path = models_dir / METADATA_FILE
        if not metadata_path.exists():
            raise FileNotFoundError(f"No trained models in {models_dir}; run `make train`.")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata["feature_names"] != FEATURE_COLUMNS:
            raise RuntimeError(
                "The saved models were trained with different features than this code "
                "computes; retrain them with `make train`."
            )

        self._regressor = self._load_booster(models_dir / REGRESSOR_FILE)
        self._quantile = self._load_booster(models_dir / QUANTILE_FILE)
        self._classifier = self._load_booster(models_dir / CLASSIFIER_FILE)
        self._featurizer = FormulaFeaturizer()
        self.top_k = top_k

    @staticmethod
    def _load_booster(path: Path) -> xgb.Booster:
        booster = xgb.Booster()
        booster.load_model(path)
        booster.set_param({"nthread": 1})  # one thread per request; the server scales out
        return booster

    @property
    def model_id(self) -> str:
        return self.metadata["model_id"]

    @property
    def threshold(self) -> float:
        return self.metadata["decision_threshold"]

    def predict(self, formula: str) -> Prediction:
        """Predict one formula. Raises FormulaError if the formula is invalid."""
        return self.predict_many([formula])[0]

    def predict_many(self, formulas: list[str], explain: bool = True) -> list[Prediction]:
        """Predict several formulas at once (vectorised).

        explain=False skips the SHAP explanation, which is about 97% of the compute
        (roughly 3 ms per formula versus 0.15 ms without it).

        Raises FormulaError on the first invalid formula; validate them first (e.g. with
        parse_formula) to report errors individually.
        """
        if not formulas:
            return []
        compositions = [parse_formula(f) for f in formulas]
        X = self._featurizer.transform(formulas)

        predictions = build_predictions(
            formulas,
            compositions,
            raw_tc=self._regressor.inplace_predict(X),
            raw_bounds=self._quantile.inplace_predict(X),
            probability=self._classifier.inplace_predict(X),
            metadata=self.metadata,
        )
        if explain:
            contributions = self._regressor.predict(xgb.DMatrix(X), pred_contribs=True)
            for prediction, row in zip(predictions, contributions, strict=True):
                # The last column is the model's baseline (its average prediction);
                # baseline + all contributions = the raw prediction.
                prediction.baseline_k = round(float(row[-1]), 2)
                prediction.top_contributions = self._top_contributions(row[:-1])
        return predictions

    def _top_contributions(self, row: np.ndarray) -> list[dict]:
        order = np.argsort(-np.abs(row))[: self.top_k]
        return [
            {
                "feature": FEATURE_COLUMNS[j],
                "description": describe_feature(FEATURE_COLUMNS[j]),
                "contribution_k": round(float(row[j]), 2),
            }
            for j in order
        ]
