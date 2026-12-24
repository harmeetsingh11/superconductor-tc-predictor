"""Names of the files that `train.py` writes and the prediction service reads."""

from __future__ import annotations

from superconductor_tc.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"

REGRESSOR_FILE = "regressor.ubj"  # XGBoost regressor: Tc in kelvin
CLASSIFIER_FILE = "classifier.ubj"  # XGBoost classifier: P(Tc >= 77 K)
QUANTILE_FILE = "quantile.ubj"  # XGBoost quantile model: interval ends before calibration
METADATA_FILE = "metadata.json"  # config, metrics, threshold, interval margins, versions

MODEL_FILES = (REGRESSOR_FILE, CLASSIFIER_FILE, QUANTILE_FILE)


# Written by `make onnx` (superconductor_tc.onnx_export) for the serverless function
ONNX_FILE = "model.onnx"  # all three models in one ONNX graph
ONNX_REPORT_FILE = "onnx_parity.json"  # proof that model.onnx reproduces the XGBoost models
