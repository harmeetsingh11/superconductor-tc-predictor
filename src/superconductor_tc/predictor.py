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
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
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
from superconductor_tc.features import (
    FEATURE_COLUMNS,
    FormulaFeaturizer,
    material_family,
)
from superconductor_tc.formula import parse_formula
from superconductor_tc.intervals import apply_margins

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


@dataclass
class Prediction:
    formula: str
    family: str
    tc_k: float
    interval_low_k: float
    interval_high_k: float
    interval_coverage: float
    probability_above_77k: float
    above_77k: bool
    warnings: list[str] = field(default_factory=list)
    # SHAP explanation; None when the prediction was made with explain=False
    baseline_k: float | None = None
    top_contributions: list[dict] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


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
        self._seen_elements = set(self.metadata["elements_seen_in_training"])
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
        families = [material_family(c) for c in compositions]
        X = self._featurizer.transform(formulas)

        tc = self._regressor.inplace_predict(X)
        bounds = self._quantile.inplace_predict(X)
        probability = self._classifier.inplace_predict(X)
        contributions = (
            self._regressor.predict(xgb.DMatrix(X), pred_contribs=True) if explain else None
        )

        intervals = self.metadata["intervals"]
        low, high = apply_margins(bounds[:, 0], bounds[:, 1], families, intervals["margins"])
        tc_clipped = np.maximum(tc, 0.0)  # Tc cannot be negative
        # The point estimate and the interval come from different models; keep the point
        # inside its interval (this only ever widens the interval, so coverage holds).
        low, high = np.minimum(low, tc_clipped), np.maximum(high, tc_clipped)

        predictions = []
        for i, (formula, composition, family) in enumerate(
            zip(formulas, compositions, families, strict=True)
        ):
            prediction = Prediction(
                formula=formula,
                family=family,
                tc_k=round(float(tc_clipped[i]), 2),
                interval_low_k=round(float(low[i]), 2),
                interval_high_k=round(float(high[i]), 2),
                interval_coverage=intervals["coverage"],
                probability_above_77k=round(float(probability[i]), 4),
                above_77k=bool(probability[i] >= self.threshold),
                warnings=self._warnings(composition, float(tc[i])),
            )
            if contributions is not None:
                # The last column is the model's baseline (its average prediction);
                # baseline + all contributions = the raw prediction.
                prediction.baseline_k = round(float(contributions[i, -1]), 2)
                prediction.top_contributions = self._top_contributions(contributions[i, :-1])
            predictions.append(prediction)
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

    def _warnings(self, composition: dict[str, float], raw_tc: float) -> list[str]:
        warnings = []
        unseen = sorted(set(composition) - self._seen_elements)
        if unseen:
            warnings.append(
                f"Contains element(s) never seen in training: {', '.join(unseen)}. "
                "The prediction is an extrapolation and may be unreliable."
            )
        if raw_tc < 0:
            warnings.append(
                f"The model's raw estimate was negative ({raw_tc:.1f} K) and was set to 0 K."
            )
        return warnings
