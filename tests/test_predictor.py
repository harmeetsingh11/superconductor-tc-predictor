"""Tests of the prediction logic with the committed, trained models in models/."""

import json

import pytest

from superconductor_tc.artifacts import METADATA_FILE, MODELS_DIR
from superconductor_tc.formula import FormulaError
from superconductor_tc.predictor import TcPredictor, describe_feature


@pytest.fixture(scope="module")
def predictor() -> TcPredictor:
    if not (MODELS_DIR / METADATA_FILE).exists():
        pytest.skip("no trained models; run `make train`")
    return TcPredictor()


def test_well_known_cuprate(predictor):
    p = predictor.predict("YBa2Cu3O7")  # measured Tc about 92 K
    assert p.family == "cuprate"
    assert 80 < p.tc_k < 100
    assert p.above_77k and p.probability_above_77k > 0.9
    assert p.warnings == []


def test_well_known_conventional_superconductor(predictor):
    p = predictor.predict("MgB2")  # measured Tc about 39 K
    assert p.family == "other"
    assert 25 < p.tc_k < 45
    assert not p.above_77k


def test_point_estimate_lies_inside_its_interval(predictor):
    for p in predictor.predict_many(["YBa2Cu3O7", "MgB2", "Nb3Sn", "Al", "XeF2"]):
        assert 0 <= p.interval_low_k <= p.tc_k <= p.interval_high_k
        assert p.interval_coverage == 0.8


def test_contributions_explain_the_prediction(predictor):
    p = predictor.predict("YBa2Cu3O7")
    assert len(p.top_contributions) == predictor.top_k
    sizes = [abs(c["contribution_k"]) for c in p.top_contributions]
    assert sizes == sorted(sizes, reverse=True)  # biggest effect first
    assert p.top_contributions[0]["feature"] == "is_cuprate"


def test_explain_false_skips_only_the_explanation(predictor):
    explained = predictor.predict("YBa2Cu3O7")
    plain = predictor.predict_many(["YBa2Cu3O7"], explain=False)[0]
    assert plain.top_contributions is None and plain.baseline_k is None
    assert plain.tc_k == explained.tc_k
    assert plain.interval_high_k == explained.interval_high_k


def test_unseen_element_and_negative_estimate_produce_warnings(predictor):
    p = predictor.predict("XeF2")  # xenon never appears in the training data
    assert p.tc_k >= 0
    assert any("never seen in training: Xe" in w for w in p.warnings)


def test_batch_prediction_matches_single_predictions(predictor):
    formulas = ["YBa2Cu3O7", "MgB2", "Nb"]
    batch = predictor.predict_many(formulas)
    assert [p.to_dict() for p in batch] == [predictor.predict(f).to_dict() for f in formulas]
    assert predictor.predict_many([]) == []


def test_invalid_formula_raises(predictor):
    with pytest.raises(FormulaError):
        predictor.predict("Xx2")


def test_mismatched_features_are_refused(tmp_path):
    metadata = json.loads((MODELS_DIR / METADATA_FILE).read_text())
    metadata["feature_names"] = metadata["feature_names"][:-1]  # simulate old models
    (tmp_path / METADATA_FILE).write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="different features"):
        TcPredictor(tmp_path)


def test_missing_models_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make train"):
        TcPredictor(tmp_path)


def test_feature_descriptions():
    assert describe_feature("frac_Cu") == "Cu fraction"
    assert describe_feature("is_cuprate") == "cuprate (contains Cu and O)"
