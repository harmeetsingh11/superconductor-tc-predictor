"""Tests of the AWS Lambda handler (serverless/lambda_function.py), called directly."""

import base64
import json

import pytest

pytest.importorskip("onnxruntime")

from superconductor_tc.artifacts import MODELS_DIR, ONNX_FILE

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / ONNX_FILE).exists(), reason="no model.onnx; run `make onnx`"
)


@pytest.fixture(scope="module")
def invoke():
    from serverless.lambda_function import lambda_handler

    def call(event):
        response = lambda_handler(event, None)
        assert response["headers"]["Content-Type"] == "application/json"
        return response["statusCode"], json.loads(response["body"])

    return call


def test_direct_invocation(invoke):
    status, body = invoke({"formula": "YBa2Cu3O7"})
    assert status == 200
    assert body["family"] == "cuprate" and 80 < body["tc_k"] < 100
    assert body["interval"]["low_k"] <= body["tc_k"] <= body["interval"]["high_k"]
    assert body["above_77k"]["predicted"] is True
    assert body["explanation"] is None  # no SHAP without the XGBoost trees


def test_http_request_through_a_function_url(invoke):
    event = {"body": json.dumps({"formula": "MgB2"}), "isBase64Encoded": False}
    status, body = invoke(event)
    assert status == 200 and body["formula"] == "MgB2"

    encoded = base64.b64encode(json.dumps({"formula": "MgB2"}).encode()).decode()
    assert invoke({"body": encoded, "isBase64Encoded": True}) == (status, body)


def test_same_response_shape_as_the_api(invoke):
    from fastapi.testclient import TestClient

    from predict import app

    with TestClient(app) as client:
        api = client.post("/predict", json={"formula": "YBa2Cu3O7"}).json()
    _, body = invoke({"formula": "YBa2Cu3O7"})
    assert body.keys() == api.keys()
    assert abs(body["tc_k"] - api["tc_k"]) <= 0.011


def test_batch_is_ranked_and_reports_bad_formulas(invoke):
    formulas = ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O", "Nb3Sn"]
    status, body = invoke({"formulas": formulas})
    assert status == 200 and body["ranked"] == 3
    assert [r["rank"] for r in body["results"]] == [1, 2, 3]
    assert body["results"][0]["formula"] == "HgBa2Ca2Cu3O8"
    assert body["errors"] == [
        {"formula": "Cu-O", "error": "unexpected character '-' at position 3"}
    ]


@pytest.mark.parametrize(
    ("event", "status", "fragment"),
    [
        ({"formula": "Xx2"}, 422, "unknown element symbol"),
        ({"formula": ""}, 400, "non-empty string"),
        ({"formula": 42}, 400, "non-empty string"),
        ({"formulas": []}, 400, "1 to 1000"),
        ({"formulas": ["Nb"] * 1001}, 400, "1 to 1000"),
        ({"formulas": "MgB2"}, 400, "list of strings"),
        ({"something": "else"}, 400, '"formula" or a "formulas"'),
        ({"body": "not json"}, 400, "not valid JSON"),
        ({"body": "[1, 2]"}, 400, "JSON object"),
    ],
)
def test_bad_requests_get_a_clear_error(invoke, event, status, fragment):
    got_status, body = invoke(event)
    assert got_status == status
    assert fragment in body["error"]
