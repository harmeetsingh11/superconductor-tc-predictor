"""Turn raw model outputs into the predictions the services return.

Shared by the XGBoost-based API (`predictor.TcPredictor`) and the ONNX-based serverless
function (`onnx_predictor.OnnxTcPredictor`), so both apply exactly the same rules:
Tc is clipped at 0 K, the point estimate is kept inside its calibrated interval, the
77 K decision uses the threshold chosen at training time, and unusual inputs get warnings.
NumPy only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from superconductor_tc.descriptors import material_family
from superconductor_tc.intervals import apply_margins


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
    # SHAP explanation; None when the prediction was made without one
    baseline_k: float | None = None
    top_contributions: list[dict] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_predictions(
    formulas: Sequence[str],
    compositions: Sequence[Mapping[str, float]],
    raw_tc: np.ndarray,
    raw_bounds: np.ndarray,
    probability: np.ndarray,
    metadata: Mapping,
) -> list[Prediction]:
    """Combine the three models' raw outputs (one row per formula) into predictions.

    raw_tc: (n,) regressor output; raw_bounds: (n, 2) lower and upper quantiles;
    probability: (n,) P(Tc >= 77 K); metadata: the training metadata.json contents.
    """
    raw_tc = np.asarray(raw_tc, dtype=float).reshape(-1)
    raw_bounds = np.asarray(raw_bounds, dtype=float).reshape(-1, 2)
    probability = np.asarray(probability, dtype=float).reshape(-1)
    families = [material_family(c) for c in compositions]
    intervals = metadata["intervals"]
    threshold = metadata["decision_threshold"]
    seen_elements = set(metadata["elements_seen_in_training"])

    low, high = apply_margins(raw_bounds[:, 0], raw_bounds[:, 1], families, intervals["margins"])
    tc = np.maximum(raw_tc, 0.0)  # Tc cannot be negative
    # The point estimate and the interval come from different models; keep the point
    # inside its interval (this only ever widens the interval, so coverage holds).
    low, high = np.minimum(low, tc), np.maximum(high, tc)

    return [
        Prediction(
            formula=formula,
            family=families[i],
            tc_k=round(float(tc[i]), 2),
            interval_low_k=round(float(low[i]), 2),
            interval_high_k=round(float(high[i]), 2),
            interval_coverage=intervals["coverage"],
            probability_above_77k=round(float(probability[i]), 4),
            above_77k=bool(probability[i] >= threshold),
            warnings=prediction_warnings(composition, seen_elements, float(raw_tc[i])),
        )
        for i, (formula, composition) in enumerate(zip(formulas, compositions, strict=True))
    ]


def response_dict(prediction: Prediction, *, threshold: float, model_id: str) -> dict:
    """The JSON shape both services return for one prediction (see predict.py's schemas)."""
    explanation = None
    if prediction.top_contributions is not None:
        explanation = {
            "baseline_k": prediction.baseline_k,
            "top_contributions": prediction.top_contributions,
        }
    return {
        "formula": prediction.formula,
        "family": prediction.family,
        "tc_k": prediction.tc_k,
        "interval": {
            "low_k": prediction.interval_low_k,
            "high_k": prediction.interval_high_k,
            "coverage": prediction.interval_coverage,
        },
        "above_77k": {
            "probability": prediction.probability_above_77k,
            "predicted": prediction.above_77k,
            "threshold": threshold,
        },
        "explanation": explanation,
        "warnings": prediction.warnings,
        "model_id": model_id,
    }


def prediction_warnings(
    composition: Mapping[str, float], seen_elements: set[str], raw_tc: float
) -> list[str]:
    warnings = []
    unseen = sorted(set(composition) - seen_elements)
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
