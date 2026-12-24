"""Predictions from the exported ONNX model, with onnxruntime and NumPy only.

Used by the serverless function (serverless/lambda_function.py). It returns the same
predictions as `TcPredictor` (the post-processing is shared, see postprocess.py) except
the per-prediction explanations, because SHAP contributions need the XGBoost trees.
Importing this module never imports pandas, scikit-learn or XGBoost.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from superconductor_tc.artifacts import METADATA_FILE, MODELS_DIR, ONNX_FILE
from superconductor_tc.descriptors import FEATURE_COLUMNS, featurize_many
from superconductor_tc.formula import parse_formula
from superconductor_tc.postprocess import Prediction, build_predictions


class OnnxTcPredictor:
    """models/model.onnx plus metadata.json, loaded once and reused."""

    def __init__(self, models_dir: Path | str | None = None):
        models_dir = Path(models_dir or os.environ.get("MODELS_DIR") or MODELS_DIR)
        onnx_path = models_dir / ONNX_FILE
        if not onnx_path.exists():
            raise FileNotFoundError(f"No {ONNX_FILE} in {models_dir}; run `make onnx`.")
        self.metadata = json.loads((models_dir / METADATA_FILE).read_text(encoding="utf-8"))

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # one request at a time per Lambda environment
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        props = self._session.get_modelmeta().custom_metadata_map
        if props.get("model_id") != self.metadata["model_id"]:
            raise RuntimeError(
                f"{ONNX_FILE} was exported from different models than {METADATA_FILE} "
                "describes; run `make onnx`."
            )
        if props.get("feature_names", "").split(",") != FEATURE_COLUMNS:
            raise RuntimeError(f"{ONNX_FILE} expects different features; run `make onnx`.")

    @property
    def model_id(self) -> str:
        return self.metadata["model_id"]

    @property
    def threshold(self) -> float:
        return self.metadata["decision_threshold"]

    def predict(self, formula: str) -> Prediction:
        """Predict one formula. Raises FormulaError if the formula is invalid."""
        return self.predict_many([formula])[0]

    def predict_many(self, formulas: list[str]) -> list[Prediction]:
        """Predict several formulas in one ONNX call. Raises FormulaError on the first
        invalid formula."""
        if not formulas:
            return []
        compositions = [parse_formula(f) for f in formulas]
        features = featurize_many(formulas).astype(np.float32)
        tc, quantiles, probability = self._session.run(
            ["tc", "quantiles", "p_above_77k"], {"features": features}
        )
        return build_predictions(formulas, compositions, tc, quantiles, probability, self.metadata)
