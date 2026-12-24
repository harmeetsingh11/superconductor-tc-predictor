"""Superconductor Tc prediction service (FastAPI).

Run locally:
    uv run uvicorn predict:app --host 0.0.0.0 --port 9696     (or: make serve)

Then open http://localhost:9696 for the demo page, or /docs for the API documentation.

The models are loaded once at start-up from models/ (override with the MODELS_DIR
environment variable). Model loading and inference live in superconductor_tc.predictor;
this module only defines the HTTP interface.
"""

from __future__ import annotations

import logging
import os
import socket
import time
from contextlib import asynccontextmanager
from importlib.resources import files

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from superconductor_tc import __version__
from superconductor_tc.formula import MAX_FORMULA_LENGTH, FormulaError, parse_formula
from superconductor_tc.postprocess import response_dict
from superconductor_tc.predictor import Prediction, TcPredictor
from superconductor_tc.security import (
    SECURITY_HEADERS,
    BodySizeLimitMiddleware,
    content_security_policy,
)

logger = logging.getLogger("superconductor_tc.api")
MAX_SCREEN_FORMULAS = 1000
MAX_EXPLAINED = 100
SERVED_BY = socket.gethostname()  # the pod name in Kubernetes, the container ID in Docker
# Demo web page served at "/" (it calls /predict and /screen from the browser)
DEMO_PAGE = (files("superconductor_tc") / "web" / "index.html").read_text(encoding="utf-8")
DEMO_PAGE_CSP = content_security_policy(DEMO_PAGE)


# --------------------------------------------------------------------------------------
# Request and response schemas (they also generate the /docs page)
# --------------------------------------------------------------------------------------
class FormulaRequest(BaseModel):
    formula: str = Field(
        min_length=1,
        max_length=MAX_FORMULA_LENGTH,
        description="Chemical formula, e.g. YBa2Cu3O7, Ba0.6K0.4Fe2As2 or (Ba0.6K0.4)Fe2As2",
        examples=["YBa2Cu3O7"],
    )


class ScreenRequest(BaseModel):
    formulas: list[str] = Field(
        min_length=1,
        max_length=MAX_SCREEN_FORMULAS,
        description=f"Candidate formulas to rank (at most {MAX_SCREEN_FORMULAS})",
        examples=[["HgBa2Ca2Cu3O8", "MgB2", "Nb3Sn", "YBa2Cu3O7"]],
    )
    explain_top: int = Field(
        default=10,
        ge=0,
        le=MAX_EXPLAINED,
        description="Explain only the N highest-ranked candidates (explanations are the "
        "expensive part of a prediction); the others get explanation = null",
    )


class Interval(BaseModel):
    low_k: float
    high_k: float
    coverage: float = Field(description="Target share of true values inside the interval")


class Above77K(BaseModel):
    probability: float = Field(description="Predicted probability that Tc >= 77 K")
    predicted: bool = Field(description="probability >= threshold")
    threshold: float


class Contribution(BaseModel):
    feature: str
    description: str
    contribution_k: float = Field(description="How many kelvin this feature added (or removed)")


class Explanation(BaseModel):
    baseline_k: float = Field(description="Average prediction before any feature is considered")
    top_contributions: list[Contribution]


class PredictionResponse(BaseModel):
    formula: str
    family: str = Field(description="cuprate, iron-based or other")
    tc_k: float = Field(description="Predicted critical temperature in kelvin")
    interval: Interval
    above_77k: Above77K
    explanation: Explanation | None
    warnings: list[str]
    model_id: str


class RankedPrediction(PredictionResponse):
    rank: int = Field(description="1 = highest predicted Tc")


class ScreenError(BaseModel):
    formula: str
    error: str


class ScreenResponse(BaseModel):
    model_id: str
    ranked: int = Field(description="Number of valid formulas ranked")
    results: list[RankedPrediction]
    errors: list[ScreenError]


class HealthResponse(BaseModel):
    status: str
    model_id: str
    version: str


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = TcPredictor()
    logger.info("Loaded model %s", app.state.predictor.model_id)
    yield


app = FastAPI(
    title="Superconductor Critical Temperature Predictor",
    version=__version__,
    description=(
        "Predicts the critical temperature (Tc) of a superconductor from its chemical "
        "formula, with a calibrated 80% prediction interval, the probability that "
        "Tc >= 77 K (liquid-nitrogen cooling), and a per-prediction explanation. "
        "All training materials are superconductors: the model estimates how high Tc "
        "would be, not whether a compound superconducts at all."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def add_response_headers(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{1000 * (time.perf_counter() - started):.1f}"
    response.headers["X-Served-By"] = SERVED_BY  # shows load balancing across replicas
    response.headers.update(SECURITY_HEADERS)
    return response


# Outermost: oversized bodies are refused before anything reads them.
app.add_middleware(BodySizeLimitMiddleware)


def _predictor(request: Request) -> TcPredictor:
    return request.app.state.predictor


def _to_response(prediction: Prediction, predictor: TcPredictor) -> dict:
    return response_dict(prediction, threshold=predictor.threshold, model_id=predictor.model_id)


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def demo_page():
    """A small web page for trying the service in a browser."""
    return HTMLResponse(DEMO_PAGE, headers={"Content-Security-Policy": DEMO_PAGE_CSP})


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health(request: Request):
    """Liveness/readiness check used by Docker and Kubernetes."""
    return {"status": "ok", "model_id": _predictor(request).model_id, "version": __version__}


@app.get("/model-info", tags=["service"])
def model_info(request: Request):
    """Which model is being served, how it was trained, and its test-set performance."""
    meta = _predictor(request).metadata
    keys = ["model_id", "created_at", "versions", "data", "config", "decision_threshold"]
    return {
        **{key: meta[key] for key in keys},
        "intervals": meta["intervals"],
        "test_metrics": meta["test_metrics"],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["predictions"])
def predict(body: FormulaRequest, request: Request):
    """Predict Tc for one chemical formula. Invalid formulas get a 422 with the reason."""
    predictor = _predictor(request)
    try:
        prediction = predictor.predict(body.formula)
    except FormulaError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _to_response(prediction, predictor)


@app.post("/screen", response_model=ScreenResponse, tags=["predictions"])
def screen(body: ScreenRequest, request: Request):
    """Rank many candidate formulas by predicted Tc (highest first).

    Invalid formulas do not fail the request: they are listed under `errors`.
    Only the top `explain_top` candidates are explained, which keeps a 1,000-formula
    screen fast (about 0.2 s instead of about 4 s).
    """
    predictor = _predictor(request)
    valid, errors = [], []
    for formula in body.formulas:
        try:
            parse_formula(formula)
            valid.append(formula)
        except FormulaError as error:
            errors.append({"formula": formula, "error": str(error)})

    predictions = sorted(
        predictor.predict_many(valid, explain=False), key=lambda p: p.tc_k, reverse=True
    )
    top = predictions[: body.explain_top]
    predictions[: len(top)] = predictor.predict_many([p.formula for p in top], explain=True)
    results = [
        {**_to_response(p, predictor), "rank": rank} for rank, p in enumerate(predictions, start=1)
    ]
    return {
        "model_id": predictor.model_id,
        "ranked": len(results),
        "results": results,
        "errors": errors,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "9696")))
