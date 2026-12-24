"""HTTP-level tests of the web service (predict.py), using FastAPI's test client."""

import pytest
from fastapi.testclient import TestClient

from superconductor_tc.artifacts import METADATA_FILE, MODELS_DIR

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / METADATA_FILE).exists(), reason="no trained models; run `make train`"
)


@pytest.fixture(scope="module")
def client():
    from predict import app

    with TestClient(app) as test_client:  # runs start-up, which loads the models
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and len(body["model_id"]) == 12


def test_root_serves_the_demo_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>Superconductor critical temperature predictor</title>" in response.text
    assert 'href="docs"' in response.text  # relative links work behind any path prefix


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["test_metrics"]["regression"]["rmse"] < 15
    assert body["data"]["clean_materials"] == 15144


def test_predict(client):
    response = client.post("/predict", json={"formula": "YBa2Cu3O7"})
    assert response.status_code == 200
    body = response.json()
    assert body["family"] == "cuprate"
    assert body["interval"]["low_k"] <= body["tc_k"] <= body["interval"]["high_k"]
    assert body["above_77k"]["predicted"] is True
    assert body["explanation"]["top_contributions"][0]["feature"] == "is_cuprate"
    assert "X-Process-Time-Ms" in response.headers
    assert response.headers["X-Served-By"]  # host name: the pod name in Kubernetes


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ({"formula": "Xx2"}, "unknown element symbol"),
        ({"formula": "U1Pt3"}, "heavier than radon"),
        ({"formula": ""}, "at least 1 character"),
        ({}, "Field required"),
    ],
)
def test_predict_rejects_bad_input_with_a_reason(client, payload, fragment):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert fragment in str(response.json()["detail"])


def test_screen_ranks_by_tc_and_reports_errors(client):
    formulas = ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O", "Nb3Sn", "YBa2Cu3O7"]
    response = client.post("/screen", json={"formulas": formulas})
    assert response.status_code == 200
    body = response.json()
    assert body["ranked"] == 4
    tcs = [r["tc_k"] for r in body["results"]]
    assert tcs == sorted(tcs, reverse=True)
    assert [r["rank"] for r in body["results"]] == [1, 2, 3, 4]
    assert body["results"][0]["formula"] == "HgBa2Ca2Cu3O8"
    assert body["errors"] == [
        {"formula": "Cu-O", "error": "unexpected character '-' at position 3"}
    ]


def test_screen_explains_only_the_top_candidates(client):
    formulas = ["MgB2", "HgBa2Ca2Cu3O8", "Nb3Sn", "YBa2Cu3O7"]
    body = client.post("/screen", json={"formulas": formulas, "explain_top": 2}).json()
    explained = [r["explanation"] is not None for r in body["results"]]
    assert explained == [True, True, False, False]


def test_screen_limits(client):
    assert client.post("/screen", json={"formulas": []}).status_code == 422
    assert client.post("/screen", json={"formulas": ["Nb"] * 1001}).status_code == 422
    too_many = {"formulas": ["Nb"], "explain_top": 101}
    assert client.post("/screen", json=too_many).status_code == 422


def test_security_headers(client):
    page = client.get("/")
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "script-src 'sha256-" in policy and "style-src 'sha256-" in policy
    assert "frame-ancestors 'self' https://huggingface.co" in policy
    api = client.post("/predict", json={"formula": "MgB2"})
    for response in (page, api):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_largest_legitimate_request_is_accepted(client):
    formulas = ["Nb3Sn" * 40] * 1000  # 1,000 formulas of the maximum 200 characters
    response = client.post("/screen", json={"formulas": formulas, "explain_top": 0})
    assert response.status_code == 200 and response.json()["ranked"] == 1000


def test_oversized_request_bodies_are_refused(client):
    too_big = {"formulas": ["Nb3Sn" * 40] * 2000}  # about 400 KB
    response = client.post("/screen", json=too_big)
    assert response.status_code == 413 and "too large" in response.json()["detail"]

    def streamed():  # chunked upload without a Content-Length header
        for _ in range(300):
            yield b"x" * 1024

    headers = {"Content-Type": "application/json"}
    assert client.post("/screen", content=streamed(), headers=headers).status_code == 413
    assert client.post("/predict", json={"formula": "MgB2"}).status_code == 200
