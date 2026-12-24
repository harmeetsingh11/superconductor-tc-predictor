"""Export the three trained XGBoost models to one ONNX file, and prove it is exact.

    uv run python -m superconductor_tc.onnx_export        (or: make onnx)

Why ONNX: the serverless function then needs only onnxruntime and NumPy, not XGBoost,
pandas or scikit-learn. The single graph has one input and three outputs:

    features (n, 98) --> tc (n, 1)             Tc regressor, kelvin
                     --> quantiles (n, 2)      interval model, before calibration
                     --> p_above_77k (n, 1)    classifier, probability

XGBoost returns each row's quantiles in sorted order, even where the raw tree sums cross
(the 10% sum above the 90% sum: 39 of 15,144 training materials), so the graph sorts them
too (a TopK node). The parity check found this.

Why a custom converter: onnxmltools (1.17) converts the interval model wrongly. That model
predicts two quantiles at once (num_target = 2), and the converter treats it as a two-class
classifier, so its output is meaningless. XGBoost trees map one-to-one onto ONNX's standard
TreeEnsembleRegressor operator, so the conversion is short, and `check_parity` compares
every output with XGBoost on all 15,144 training materials before the file is accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import xgboost as xgb
from onnx import TensorProto, helper

from superconductor_tc.artifacts import (
    CLASSIFIER_FILE,
    METADATA_FILE,
    MODELS_DIR,
    ONNX_FILE,
    ONNX_REPORT_FILE,
    QUANTILE_FILE,
    REGRESSOR_FILE,
)
from superconductor_tc.descriptors import FEATURE_COLUMNS

INPUT_NAME = "features"
OUTPUT_NAMES = ("tc", "quantiles", "p_above_77k")
OPSET = 17  # default ONNX domain (Sigmoid and TopK)
ML_OPSET = 3  # ai.onnx.ml domain: TreeEnsembleRegressor

# Largest acceptable |ONNX - XGBoost| difference. Both evaluate the trees in 32-bit floats,
# so only the order of the additions differs.
TOLERANCE = {"tc": 1e-3, "quantiles": 1e-3, "p_above_77k": 1e-5}

_IDENTITY_OBJECTIVES = {"reg:squarederror", "reg:absoluteerror", "reg:quantileerror"}
_LOGISTIC_OBJECTIVES = {"binary:logistic"}


def tree_ensemble_node(booster: xgb.Booster, output: str, name: str) -> tuple[onnx.NodeProto, int]:
    """One TreeEnsembleRegressor node reproducing the booster's raw (margin) output.

    Returns the node and its number of outputs (targets).
    """
    model = json.loads(booster.save_raw("json"))
    learner = model["learner"]
    gbtree = learner["gradient_booster"]
    if gbtree["name"] != "gbtree":
        raise ValueError(f"only gbtree boosters are supported, not {gbtree['name']!r}")
    objective = learner["objective"]["name"]
    n_targets = int(learner["learner_model_param"]["num_target"])
    base_score = json.loads(learner["learner_model_param"]["base_score"])  # "[...]" in 3.x
    base_score = [float(v) for v in np.atleast_1d(base_score)]

    if objective in _LOGISTIC_OBJECTIVES:
        # XGBoost stores base_score as a probability; the trees add up in logit space.
        base_values = [math.log(p / (1 - p)) for p in base_score]
    elif objective in _IDENTITY_OBJECTIVES:
        base_values = base_score
    else:
        raise ValueError(f"unsupported objective {objective!r}")
    if len(base_values) != n_targets:
        raise ValueError(f"{len(base_values)} base scores for {n_targets} targets")

    trees = gbtree["model"]["trees"]
    tree_targets = gbtree["model"]["tree_info"]  # which output each tree adds to
    attrs: dict[str, list] = defaultdict(list)
    for tree_id, (tree, target) in enumerate(zip(trees, tree_targets, strict=True)):
        if any(tree["split_type"]):
            raise ValueError("categorical splits are not supported")
        left, right = tree["left_children"], tree["right_children"]
        conditions, features = tree["split_conditions"], tree["split_indices"]
        for node in range(len(left)):
            attrs["nodes_treeids"].append(tree_id)
            attrs["nodes_nodeids"].append(node)
            if left[node] == -1:  # leaf: XGBoost keeps the leaf value in split_conditions
                attrs["nodes_modes"].append("LEAF")
                attrs["nodes_featureids"].append(0)
                attrs["nodes_values"].append(0.0)
                attrs["nodes_truenodeids"].append(0)
                attrs["nodes_falsenodeids"].append(0)
                attrs["nodes_missing_value_tracks_true"].append(0)
                attrs["target_treeids"].append(tree_id)
                attrs["target_nodeids"].append(node)
                attrs["target_ids"].append(target)
                attrs["target_weights"].append(conditions[node])
            else:  # XGBoost goes left when feature < threshold, or when missing and default_left
                attrs["nodes_modes"].append("BRANCH_LT")
                attrs["nodes_featureids"].append(features[node])
                attrs["nodes_values"].append(conditions[node])
                attrs["nodes_truenodeids"].append(left[node])
                attrs["nodes_falsenodeids"].append(right[node])
                attrs["nodes_missing_value_tracks_true"].append(tree["default_left"][node])

    node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=[INPUT_NAME],
        outputs=[output],
        name=name,
        domain="ai.onnx.ml",
        n_targets=n_targets,
        base_values=base_values,
        aggregate_function="SUM",
        post_transform="NONE",
        **attrs,
    )
    return node, n_targets


def build_onnx_model(models_dir: Path) -> onnx.ModelProto:
    """Combine the regressor, interval model and classifier into one ONNX graph."""
    metadata = json.loads((models_dir / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata["feature_names"] != FEATURE_COLUMNS:
        raise RuntimeError("models were trained with different features; run `make train`")
    boosters = {}
    for file in (REGRESSOR_FILE, QUANTILE_FILE, CLASSIFIER_FILE):
        boosters[file] = xgb.Booster()
        boosters[file].load_model(models_dir / file)

    tc_node, n_tc = tree_ensemble_node(boosters[REGRESSOR_FILE], "tc", "tc_regressor")
    q_node, n_q = tree_ensemble_node(boosters[QUANTILE_FILE], "raw_quantiles", "interval_model")
    clf_node, n_clf = tree_ensemble_node(boosters[CLASSIFIER_FILE], "logit", "classifier")
    if (n_tc, n_q, n_clf) != (1, 2, 1):
        raise RuntimeError(f"unexpected model outputs: {(n_tc, n_q, n_clf)}")
    # Sort each row's quantiles ascending, as XGBoost does (k smallest of k = all, sorted).
    sort_quantiles = helper.make_node(
        "TopK",
        ["raw_quantiles", "n_quantiles"],
        ["quantiles", "quantile_order"],
        name="sort_quantiles",
        axis=1,
        largest=0,
        sorted=1,
    )
    sigmoid = helper.make_node("Sigmoid", ["logit"], ["p_above_77k"], name="probability")

    n_features = len(FEATURE_COLUMNS)
    graph = helper.make_graph(
        [tc_node, q_node, sort_quantiles, clf_node, sigmoid],
        name="superconductor_tc",
        inputs=[helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, [None, n_features])],
        initializer=[helper.make_tensor("n_quantiles", TensorProto.INT64, [1], [n_q])],
        outputs=[
            helper.make_tensor_value_info("tc", TensorProto.FLOAT, [None, 1]),
            helper.make_tensor_value_info("quantiles", TensorProto.FLOAT, [None, 2]),
            helper.make_tensor_value_info("p_above_77k", TensorProto.FLOAT, [None, 1]),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET), helper.make_opsetid("ai.onnx.ml", ML_OPSET)],
        producer_name="superconductor-tc-predictor",
        doc_string="Superconductor critical temperature: Tc, interval quantiles, P(Tc >= 77 K)",
    )
    model.ir_version = 8  # readable by onnxruntime >= 1.10
    helper.set_model_props(
        model,
        {"model_id": metadata["model_id"], "feature_names": ",".join(FEATURE_COLUMNS)},
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def xgboost_outputs(models_dir: Path, X: np.ndarray) -> dict[str, np.ndarray]:
    """Reference outputs from the original XGBoost models."""
    out = {}
    files = (REGRESSOR_FILE, QUANTILE_FILE, CLASSIFIER_FILE)
    for name, file in zip(OUTPUT_NAMES, files, strict=True):
        booster = xgb.Booster()
        booster.load_model(models_dir / file)
        booster.feature_names = None  # X is a plain array in FEATURE_COLUMNS order
        out[name] = np.asarray(booster.inplace_predict(X)).reshape(len(X), -1)
    return out


def onnx_outputs(model_bytes: bytes, X: np.ndarray) -> dict[str, np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    results = session.run(list(OUTPUT_NAMES), {INPUT_NAME: X.astype(np.float32)})
    return dict(zip(OUTPUT_NAMES, results, strict=True))


def check_parity(models_dir: Path, model_bytes: bytes, X: np.ndarray) -> dict[str, float]:
    """Maximum |ONNX - XGBoost| difference per output; raises if any exceeds TOLERANCE."""
    reference = xgboost_outputs(models_dir, X)
    candidate = onnx_outputs(model_bytes, X)
    diffs = {
        name: float(np.max(np.abs(reference[name] - candidate[name]))) for name in OUTPUT_NAMES
    }
    failed = {name: d for name, d in diffs.items() if not d <= TOLERANCE[name]}
    if failed:
        raise AssertionError(f"ONNX does not reproduce XGBoost: {failed} (tolerance {TOLERANCE})")
    return diffs


def export(models_dir: Path = MODELS_DIR) -> dict:
    """Build models/model.onnx, check it against XGBoost and write models/onnx_parity.json."""
    import onnxruntime as ort

    from superconductor_tc.dataset import load_clean_dataset
    from superconductor_tc.descriptors import featurize_many

    model = build_onnx_model(models_dir)
    model_bytes = model.SerializeToString()
    materials = load_clean_dataset()["material"].tolist()
    diffs = check_parity(models_dir, model_bytes, featurize_many(materials))

    (models_dir / ONNX_FILE).write_bytes(model_bytes)
    report = {
        "model_id": dict((p.key, p.value) for p in model.metadata_props)["model_id"],
        "onnx_file": ONNX_FILE,
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "onnx_size_bytes": len(model_bytes),
        "opsets": {"ai.onnx": OPSET, "ai.onnx.ml": ML_OPSET},
        "materials_checked": len(materials),
        "max_abs_difference": diffs,
        "tolerance": TOLERANCE,
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "xgboost": xgb.__version__,
        },
    }
    report_path = models_dir / ONNX_REPORT_FILE
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained models to ONNX.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    report = export(args.models_dir)
    print(f"Wrote {args.models_dir / ONNX_FILE} ({report['onnx_size_bytes'] / 1e6:.1f} MB)")
    print(f"Parity on {report['materials_checked']} materials (max |ONNX - XGBoost|):")
    for name, diff in report["max_abs_difference"].items():
        print(f"  {name:<12} {diff:.2e}  (tolerance {TOLERANCE[name]:.0e})")


if __name__ == "__main__":
    main()
