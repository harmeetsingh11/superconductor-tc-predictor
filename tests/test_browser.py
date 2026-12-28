"""The in-browser demo (web/browser.js) gives exactly the API's answers.

The JavaScript runs under Node.js (the engine family of Chrome and Edge). Locally, the
tests that need it are skipped when `node` is not installed; in CI they are required.
"""

import base64
import ctypes
import gzip
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from superconductor_tc.browser_export import browser_page, build_site
from superconductor_tc.dataset import load_clean_dataset
from superconductor_tc.descriptors import deterministic_log, featurize_many

RUNNER = Path(__file__).parent / "js" / "browser_runner.mjs"
GLIBC = platform.libc_ver()[0] == "glibc"  # the C library XGBoost uses on Linux
needs_node = pytest.mark.skipif(
    shutil.which("node") is None and not os.environ.get("CI"),  # never skipped in CI
    reason="Node.js is not installed",
)

# Formulas whose error message (or acceptance) must match the API exactly.
EDGE_CASES = [
    "Xx2",
    "U1Pt3",
    "Og",
    "",
    "   ",
    "Cu-O",
    "(",
    "Cu)",
    "()",
    "Cu0",
    "Cu0.0",
    "(CuO",
    "CuO)2",
    "2Cu",
    "cu",
    ".5Cu",
    "Cu.5",
    "Cu1.",
    "Cu\u0663",  # Arabic-Indic digit three
    "Y Ba2\u3000Cu3O7",
    "Cu\x1cO",
    "Cu\ufeffO",
    "\U0001f4a1Cu",
    "Cu\U0001f4a1",
    "Y" * 201,
    "(Ba0.6K0.4)Fe2As2",
    "Ca2.5Ba2(Cu3O7)2",
    "((H2)3)2O",
]


def _float32(values) -> list[float]:
    return [float(v) for v in np.array(values, dtype=np.float32)]


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("site")
    build_site(directory)
    return directory


@pytest.fixture(scope="module")
def materials() -> list[str]:
    return load_clean_dataset()["material"].tolist()


@pytest.fixture(scope="module")
def sample(materials) -> list[str]:
    return random.Random(0).sample(materials, 150)


@pytest.fixture(scope="module")
def js(site, materials, sample, tmp_path_factory):
    """Run the JavaScript once for every test in this module."""
    rng = random.Random(1)
    request = {
        "logs": [rng.random() for _ in range(5000)]
        + [5e-324, 1e-310, 2.2250738585072014e-308, 1.0, 1 + 2**-30, 1 - 2**-30, 1e308],
        "fsums": [
            [rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20) for _ in range(rng.randint(1, 90))]
            for _ in range(1000)
        ]
        + [[1e-16, 1, 1e16], [0.1] * 10, [1e100, 1.0, -1e100]],
        "expf": _float32(
            [rng.uniform(-105, 88.7) for _ in range(20000)]
            + [0.0, 1.0, -1.0, 88.7, 88.72283172607422, -87.5, -103.97207641601562, -104.0]
        ),
        "logf": _float32(
            [10 ** rng.uniform(-44, 38) for _ in range(20000)]
            + [1.0, 1.0000001192092896, 0.9999999403953552, 1e-45, 3.4028234663852886e38]
        ),
        "features": materials,
        "raw": materials,
        "unexplained": materials,
        "predict": sample + EDGE_CASES,
        "contributions": sample,
        "screen": {
            "formulas": ["MgB2", "HgBa2Ca2Cu3O8", "Cu-O", "XeF2", "Nb3Sn"],
            "explain_top": 2,
        },
    }
    path = tmp_path_factory.mktemp("js") / "request.json"
    path.write_text(json.dumps(request))
    result = subprocess.run(
        ["node", str(RUNNER), str(site), str(path)], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr
    answer = json.loads(result.stdout)
    answer["request"] = request
    return answer


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from predict import app

    with TestClient(app) as test_client:
        yield test_client


def _api_answer(client, formula: str) -> dict:
    response = client.post("/predict", json={"formula": formula})
    if response.status_code == 200:
        return {"ok": response.json()}
    detail = response.json()["detail"]
    return {"error": detail if isinstance(detail, str) else detail[0]["msg"]}


# ---- deterministic arithmetic -----------------------------------------------------------
def test_deterministic_log_is_accurate():
    rng = random.Random(2)
    for x in [rng.random() for _ in range(20000)] + [5e-324, 1e-300, 1.0, 2.0, 1e308]:
        assert abs(deterministic_log(x) - math.log(x)) <= math.ulp(math.log(x))
    with pytest.raises(ValueError):
        deterministic_log(0.0)


@needs_node
def test_logarithm_is_bit_identical(js):
    assert js["logs"] == [deterministic_log(x) for x in js["request"]["logs"]]


@needs_node
def test_fsum_is_bit_identical(js):
    # JSON writes large whole numbers without an exponent, so compare as floats
    assert [float(v) for v in js["fsums"]] == [math.fsum(v) for v in js["request"]["fsums"]]


@needs_node
@pytest.mark.skipif(not GLIBC, reason="compares with glibc, the C library of the API's image")
def test_expf_and_logf_are_bit_identical_to_glibc(js):
    libm = ctypes.CDLL("libm.so.6")
    for name in ("expf", "logf"):
        function = getattr(libm, name)
        function.restype, function.argtypes = ctypes.c_float, [ctypes.c_float]
        # JSON writes large whole numbers without an exponent, so compare as floats
        assert [float(v) for v in js[name]] == [function(x) for x in js["request"][name]], name


# ---- features, predictions, explanations ---------------------------------------------
@needs_node
def test_features_are_bit_identical_for_every_material(js, materials):
    assert np.array_equal(np.array(js["features"]), featurize_many(materials))


@needs_node
def test_raw_model_outputs_are_bit_identical_to_xgboost(js, materials):
    """Before any rounding, every output is the exact float32 value XGBoost computes.
    The probability uses the C library's expf: exact with glibc (Linux); elsewhere
    (macOS, Windows) it may differ by a couple of float32 steps."""
    import xgboost as xgb

    from superconductor_tc.artifacts import (
        CLASSIFIER_FILE,
        MODELS_DIR,
        QUANTILE_FILE,
        REGRESSOR_FILE,
    )

    def predict(file, **kwargs):
        booster = xgb.Booster()
        booster.load_model(MODELS_DIR / file)
        booster.feature_names = None
        data = xgb.DMatrix(featurize_many(materials))
        return booster.predict(data, **kwargs).reshape(len(materials), -1)

    expected = np.hstack(
        [
            predict(REGRESSOR_FILE),
            predict(QUANTILE_FILE),
            predict(CLASSIFIER_FILE, output_margin=True),
        ]
    ).astype(np.float32)
    raw = np.array(js["raw"], dtype=np.float32)
    assert np.array_equal(raw[:, :4].view(np.uint32), expected.view(np.uint32))
    probability = predict(CLASSIFIER_FILE).astype(np.float32).ravel()
    steps = np.abs(raw[:, 4].view(np.int32).astype(np.int64) - probability.view(np.int32))
    assert steps.max() <= (0 if GLIBC else 2)


@needs_node
def test_predictions_are_identical_for_every_material(js, materials):
    from superconductor_tc.postprocess import response_dict
    from superconductor_tc.predictor import TcPredictor

    predictor = TcPredictor()
    for p in predictor.predict_many(materials, explain=False):
        expected = response_dict(p, threshold=predictor.threshold, model_id=predictor.model_id)
        assert js["unexplained"][p.formula] == expected, p.formula


@needs_node
def test_explained_predictions_and_errors_match_the_api(js, client, sample):
    for formula, answer in zip(sample + EDGE_CASES, js["predict"], strict=True):
        assert answer == _api_answer(client, formula), repr(formula)


@needs_node
def test_contributions_match_xgboost(js, sample):
    import xgboost as xgb

    from superconductor_tc.artifacts import MODELS_DIR, REGRESSOR_FILE

    booster = xgb.Booster()
    booster.load_model(MODELS_DIR / REGRESSOR_FILE)
    booster.feature_names = None
    expected = booster.predict(xgb.DMatrix(featurize_many(sample)), pred_contribs=True)
    assert np.abs(np.array(js["contributions"]) - expected).max() < 1e-4  # kelvin


@needs_node
def test_screen_matches_the_api(js, client):
    api = client.post("/screen", json=js["request"]["screen"]).json()
    assert js["screen"] == {"ok": api}


# ---- the static site --------------------------------------------------------------------
def test_static_site_is_small_text_files(site):
    """Hugging Face serves small text files from the Space itself, but redirects binary (and
    large) files to its CDN, another origin, which the page's policy (connect-src 'self')
    refuses. So every file must be UTF-8 text without NUL bytes, well under 10 MB."""
    assert sorted(p.name for p in site.iterdir()) == [
        "browser.js",
        "index.html",
        "model.json",
        "trees.txt",
    ]
    for path in site.iterdir():
        data = path.read_bytes()
        assert b"\0" not in data and len(data) < 5_000_000, path.name
        data.decode("utf-8")
    manifest = json.loads((site / "model.json").read_text())
    assert manifest["trees_encoding"] == "gzip+base64"
    trees = gzip.decompress(base64.b64decode((site / "trees.txt").read_text()))
    assert len(trees) == manifest["trees_bytes"]


def test_static_page_runs_in_browser_mode_under_a_strict_policy(site):
    page = (site / "index.html").read_text()
    assert '<html lang="en" data-backend="browser">' in page
    policy = page.split('http-equiv="Content-Security-Policy" content="')[1].split('"')[0]
    assert "script-src 'self' 'sha256-" in policy and "unsafe" not in policy
    assert "frame-ancestors" not in policy  # not allowed in a <meta> policy
    assert 'href="docs"' not in page  # the static site has no /docs


def test_static_page_opens_other_sites_in_a_new_tab(site):
    """On Hugging Face the page runs in a sandboxed frame that may open new tabs but not
    navigate the page around it, and GitHub refuses to load inside a frame, so a plain
    link to GitHub would show an error inside the Space."""
    page = (site / "index.html").read_text()
    external = [tag for tag in re.findall(r"<a\b[^>]*>", page) if 'href="http' in tag]
    assert len(external) == 2  # API documentation and source code
    for tag in external:
        assert 'target="_blank"' in tag and 'rel="noopener"' in tag, tag


def test_browser_page_refuses_an_unexpected_page():
    with pytest.raises(ValueError):
        browser_page("<html><style></style><script></script></html>")


def test_browser_page_accepts_a_reformatted_page():
    # As an editor's HTML formatter (Prettier) writes it: indented, "/>" on void elements.
    page = (
        '<!doctype html>\n<html lang="en">\n  <head>\n    <meta charset="utf-8" />\n'
        "    <style>p {}</style>\n  </head>\n  <body>\n"
        '    <a href="docs">API documentation</a>\n    <script>1;</script>\n  </body>\n</html>\n'
    )
    result = browser_page(page)
    assert '<html lang="en" data-backend="browser">' in result
    assert '    <meta charset="utf-8" />\n    <meta http-equiv="Content-Security-Policy"' in result
    assert 'href="docs"' not in result
