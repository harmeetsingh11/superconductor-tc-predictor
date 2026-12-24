"""The ONNX export reproduces the XGBoost models, and the ONNX predictor matches the API."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from superconductor_tc.artifacts import METADATA_FILE, MODELS_DIR, ONNX_FILE, ONNX_REPORT_FILE
from superconductor_tc.onnx_predictor import OnnxTcPredictor

needs_onnx_file = pytest.mark.skipif(
    not (MODELS_DIR / ONNX_FILE).exists(), reason="no model.onnx; run `make onnx`"
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@needs_onnx_file
def test_onnx_service_matches_the_xgboost_service_on_every_material():
    from superconductor_tc.dataset import load_clean_dataset
    from superconductor_tc.predictor import TcPredictor

    materials = load_clean_dataset()["material"].tolist()
    from_onnx = OnnxTcPredictor().predict_many(materials)
    from_xgb = TcPredictor().predict_many(materials, explain=False)

    def numbers(predictions):
        return np.array(
            [
                [p.tc_k, p.interval_low_k, p.interval_high_k, p.probability_above_77k]
                for p in predictions
            ]
        )

    # Both services round (kelvin to 0.01, probability to 4 decimals). The raw outputs agree
    # to < 0.001 K and < 1e-5 (onnx_parity.json), so after rounding they may differ by at
    # most one rounding step (a raw value right on a rounding boundary), plus float noise.
    worst = np.abs(numbers(from_onnx) - numbers(from_xgb)).max(axis=0)
    assert worst[:3].max() <= 0.01 + 1e-9
    assert worst[3] <= 1e-4 + 1e-9
    for a, b in zip(from_onnx, from_xgb, strict=True):
        assert (a.family, a.above_77k, a.warnings) == (b.family, b.above_77k, b.warnings)


@needs_onnx_file
def test_parity_report_describes_the_committed_files():
    report = json.loads((MODELS_DIR / ONNX_REPORT_FILE).read_text())
    metadata = json.loads((MODELS_DIR / METADATA_FILE).read_text())
    assert report["model_id"] == metadata["model_id"]
    assert report["onnx_sha256"] == _sha256((MODELS_DIR / ONNX_FILE).read_bytes())
    assert report["materials_checked"] == 15144
    for output, tolerance in report["tolerance"].items():
        assert report["max_abs_difference"][output] <= tolerance


@needs_onnx_file
def test_committed_onnx_file_is_up_to_date_with_the_xgboost_models():
    pytest.importorskip("onnx")
    from superconductor_tc.onnx_export import build_onnx_model

    rebuilt = build_onnx_model(MODELS_DIR).SerializeToString()  # deterministic
    assert _sha256(rebuilt) == _sha256((MODELS_DIR / ONNX_FILE).read_bytes()), (
        "models/model.onnx is out of date with the XGBoost models: run `make onnx`"
    )


def test_onnx_predictor_never_imports_the_training_stack():
    code = (
        "import sys, superconductor_tc.onnx_predictor; "
        "print(sorted({m.split('.')[0] for m in sys.modules} "
        "& {'pandas', 'sklearn', 'scipy', 'xgboost'}))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@needs_onnx_file
def test_onnx_file_from_other_models_is_refused(tmp_path):
    (tmp_path / ONNX_FILE).write_bytes((MODELS_DIR / ONNX_FILE).read_bytes())
    metadata = json.loads((MODELS_DIR / METADATA_FILE).read_text())
    metadata["model_id"] = "000000000000"  # e.g. retrained without re-exporting
    (tmp_path / METADATA_FILE).write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="make onnx"):
        OnnxTcPredictor(tmp_path)


def test_missing_onnx_file_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make onnx"):
        OnnxTcPredictor(tmp_path)


@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic"])
def test_tree_conversion_is_exact_including_missing_values(objective):
    """The converter on small fresh models, with NaNs (which the real features never have)."""
    pytest.importorskip("onnx")
    import onnxruntime as ort
    import xgboost as xgb
    from onnx import TensorProto, helper

    from superconductor_tc.onnx_export import INPUT_NAME, tree_ensemble_node

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5)).astype(np.float32)
    X[rng.random(X.shape) < 0.2] = np.nan
    y = np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) ** 2
    if objective == "binary:logistic":
        y = (y > np.median(y)).astype(float)
    params = {"objective": objective, "max_depth": 4, "eta": 0.3, "base_score": 0.4}
    booster = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=20)

    node, _ = tree_ensemble_node(booster, "margin", "trees")
    nodes, output = [node], "margin"
    if objective == "binary:logistic":
        nodes.append(helper.make_node("Sigmoid", ["margin"], ["prob"]))
        output = "prob"
    graph = helper.make_graph(
        nodes,
        "test",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, [None, 5])],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [None, 1])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)]
    )
    model.ir_version = 8
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = session.run([output], {INPUT_NAME: X})[0].ravel()
    expected = booster.inplace_predict(X)
    np.testing.assert_allclose(got, expected, atol=1e-5)
