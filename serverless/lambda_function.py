"""AWS Lambda handler: the prediction service as a serverless function (ONNX runtime).

Requests (direct invocation, or an HTTP request through a Lambda function URL or API Gateway,
where this JSON is the request body):
    {"formula": "YBa2Cu3O7"}                     one prediction, same JSON as POST /predict
    {"formulas": ["MgB2", "Nb3Sn", ...]}         up to 1,000, ranked like POST /screen

Responses use the HTTP envelope {"statusCode", "headers", "body"}; the body is JSON.
Explanations are always null here: SHAP contributions need the XGBoost trees, which this
image deliberately leaves out (use the FastAPI service for explanations).
"""

from __future__ import annotations

import base64
import json
import logging

from superconductor_tc.formula import FormulaError, parse_formula
from superconductor_tc.onnx_predictor import OnnxTcPredictor
from superconductor_tc.postprocess import response_dict

MAX_FORMULAS = 1000

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Loaded once per execution environment (the cold start) and reused by later invocations.
PREDICTOR = OnnxTcPredictor()


def lambda_handler(event, context):
    try:
        payload = _payload(event)
    except ValueError as error:
        return _response(400, {"error": str(error)})

    if "formula" in payload:
        return _predict_one(payload["formula"])
    if "formulas" in payload:
        return _predict_many(payload["formulas"])
    return _response(400, {"error": 'expected a "formula" or a "formulas" field'})


def _predict_one(formula) -> dict:
    if not isinstance(formula, str) or not formula:
        return _response(400, {"error": '"formula" must be a non-empty string'})
    try:
        prediction = PREDICTOR.predict(formula)
    except FormulaError as error:
        return _response(422, {"error": str(error), "formula": formula})
    return _response(200, _to_dict(prediction))


def _predict_many(formulas) -> dict:
    if not isinstance(formulas, list) or not all(isinstance(f, str) for f in formulas):
        return _response(400, {"error": '"formulas" must be a list of strings'})
    if not 1 <= len(formulas) <= MAX_FORMULAS:
        return _response(400, {"error": f'"formulas" must hold 1 to {MAX_FORMULAS} formulas'})

    valid, errors = [], []
    for formula in formulas:
        try:
            parse_formula(formula)
            valid.append(formula)
        except FormulaError as error:
            errors.append({"formula": formula, "error": str(error)})

    ranked = sorted(PREDICTOR.predict_many(valid), key=lambda p: p.tc_k, reverse=True)
    results = [{**_to_dict(p), "rank": rank} for rank, p in enumerate(ranked, start=1)]
    body = {"model_id": PREDICTOR.model_id, "ranked": len(results), "results": results}
    return _response(200, {**body, "errors": errors})


def _payload(event) -> dict:
    """The request JSON, from an HTTP event's body or from a direct invocation."""
    if isinstance(event, dict) and "body" in event:
        body = event.get("body") or ""
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode("utf-8")
        try:
            event = json.loads(body)
        except json.JSONDecodeError as error:
            raise ValueError("the request body is not valid JSON") from error
    if not isinstance(event, dict):
        raise ValueError("expected a JSON object")
    return event


def _to_dict(prediction) -> dict:
    return response_dict(prediction, threshold=PREDICTOR.threshold, model_id=PREDICTOR.model_id)


def _response(status: int, body: dict) -> dict:
    if status >= 400:
        logger.info("rejected request (%s): %s", status, body.get("error"))
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }
