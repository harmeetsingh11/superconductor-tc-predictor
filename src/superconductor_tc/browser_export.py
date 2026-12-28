"""Build the static, in-browser version of the demo (the free Hugging Face static Space).

    uv run python -m superconductor_tc.browser_export --output site/      (or: make site)

The static site is the same page as the API serves, but predictions run in the visitor's
browser (web/browser.js): the three XGBoost models are exported as plain tree tables,
evaluated in JavaScript, and explained with exact TreeSHAP. Nothing is sent to a server.

Output:
    index.html   the demo page, switched to in-browser mode, with a strict CSP <meta> tag
    browser.js   the in-browser predictor (formula parser, features, trees, TreeSHAP)
    model.json   thresholds, interval margins, element tables, tree layout (no weights)
    trees.txt    every tree node of the three models: little-endian typed arrays (4 MB),
                 gzip-compressed and base64-encoded (2.2 MB)

Every file is plain text, because a static host may store binary files elsewhere: Hugging
Face redirects them to its CDN, another origin, which the page's Content-Security-Policy
(connect-src 'self') refuses. Text files are served by the Space itself.

Python stays the single source of truth: element tables, feature names, margins and the
trees all come from this package and the trained models; tests/test_browser.py checks
that the browser gives the API's answers for every training material.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import shutil
from importlib.resources import files
from pathlib import Path

import numpy as np
import xgboost as xgb

from superconductor_tc.artifacts import (
    CLASSIFIER_FILE,
    METADATA_FILE,
    MODELS_DIR,
    QUANTILE_FILE,
    REGRESSOR_FILE,
)
from superconductor_tc.descriptors import _IRON_PARTNERS, FEATURE_COLUMNS
from superconductor_tc.elements import ELEMENTS, ELEMENTS_BEYOND_RN, group, period
from superconductor_tc.formula import MAX_FORMULA_LENGTH
from superconductor_tc.predictor import describe_feature
from superconductor_tc.security import content_security_policy

FORMAT_VERSION = 2  # 2: the trees are stored as gzip + base64 text (trees.txt)
MAX_SCREEN_FORMULAS = 1000
MAX_EXPLAINED = 100
SOURCE_URL = "https://github.com/harmeetsingh11/superconductor-tc-predictor"


class _Buffer:
    """Concatenates typed arrays into one little-endian blob, each 4-byte aligned."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.size = 0

    def add(self, values, dtype: str) -> dict:
        array = np.ascontiguousarray(values, dtype=np.dtype(dtype).newbyteorder("<"))
        entry = {"dtype": np.dtype(dtype).name, "offset": self.size, "length": int(array.size)}
        data = array.tobytes()
        padding = (-len(data)) % 4
        self.parts.append(data + b"\0" * padding)
        self.size += len(data) + padding
        return entry

    def tobytes(self) -> bytes:
        return b"".join(self.parts)


def _export_booster(booster: xgb.Booster, buffer: _Buffer, with_cover: bool) -> dict:
    model = json.loads(booster.save_raw("json"))
    learner = model["learner"]
    gbtree = learner["gradient_booster"]
    if gbtree["name"] != "gbtree":
        raise ValueError(f"only gbtree boosters are supported, not {gbtree['name']!r}")
    trees = gbtree["model"]["trees"]
    base_score = [
        float(v) for v in np.atleast_1d(json.loads(learner["learner_model_param"]["base_score"]))
    ]

    starts, left, right, feature, condition, default_left, cover = [0], [], [], [], [], [], []
    for tree in trees:
        if any(tree["split_type"]):
            raise ValueError("categorical splits are not supported")
        left += tree["left_children"]
        right += tree["right_children"]
        feature += tree["split_indices"]
        condition += tree["split_conditions"]  # threshold, or the leaf value at leaves
        default_left += tree["default_left"]
        cover += tree["sum_hessian"]
        starts.append(starts[-1] + len(tree["left_children"]))
    if max(starts[i + 1] - starts[i] for i in range(len(trees))) >= 2**15:
        raise ValueError("tree too large for 16-bit child indices")

    arrays = {
        "tree_start": buffer.add(starts, "uint32"),
        "condition": buffer.add(condition, "float32"),
        "left": buffer.add(left, "int16"),
        "right": buffer.add(right, "int16"),
        "tree_target": buffer.add(gbtree["model"]["tree_info"], "uint8"),
        "feature": buffer.add(feature, "uint8"),
        "default_left": buffer.add(default_left, "uint8"),
    }
    if with_cover:
        arrays["cover"] = buffer.add(cover, "float32")
    return {
        "objective": learner["objective"]["name"],
        "n_targets": int(learner["learner_model_param"]["num_target"]),
        "base_score": base_score,
        "n_trees": len(trees),
        "arrays": arrays,
    }


def export_browser_model(models_dir: Path, output_dir: Path) -> dict:
    """Write model.json and trees.bin for the in-browser predictor."""
    metadata = json.loads((models_dir / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata["feature_names"] != FEATURE_COLUMNS:
        raise RuntimeError("models were trained with different features; run `make train`")
    if len(FEATURE_COLUMNS) > 255:
        raise RuntimeError("feature indices no longer fit in 8 bits")

    buffer = _Buffer()
    models = {}
    for name, file in (
        ("regressor", REGRESSOR_FILE),
        ("quantile", QUANTILE_FILE),
        ("classifier", CLASSIFIER_FILE),
    ):
        booster = xgb.Booster()
        booster.load_model(models_dir / file)
        models[name] = _export_booster(booster, buffer, with_cover=name == "regressor")

    manifest = {
        "format": FORMAT_VERSION,
        "model_id": metadata["model_id"],
        "decision_threshold": metadata["decision_threshold"],
        "intervals": {
            "coverage": metadata["intervals"]["coverage"],
            "margins": metadata["intervals"]["margins"],
        },
        "elements_seen_in_training": metadata["elements_seen_in_training"],
        "elements": list(ELEMENTS),
        "periods": [period(z) for z in range(1, len(ELEMENTS) + 1)],
        "groups": [group(z) for z in range(1, len(ELEMENTS) + 1)],
        "elements_beyond_rn": sorted(ELEMENTS_BEYOND_RN),
        "iron_partners": list(_IRON_PARTNERS),
        "feature_names": FEATURE_COLUMNS,
        "feature_descriptions": [describe_feature(name) for name in FEATURE_COLUMNS],
        "max_formula_length": MAX_FORMULA_LENGTH,
        "max_screen_formulas": MAX_SCREEN_FORMULAS,
        "max_explained": MAX_EXPLAINED,
        "explanation_top_k": 5,
        "models": models,
        "trees_file": "trees.txt",
        "trees_encoding": "gzip+base64",
        "trees_bytes": buffer.size,  # after decoding
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(buffer.tobytes(), compresslevel=9, mtime=0)  # mtime=0: reproducible
    (output_dir / "trees.txt").write_text(base64.b64encode(packed).decode("ascii") + "\n")
    (output_dir / "model.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def browser_page(page: str) -> str:
    """The API's demo page switched to in-browser mode, with the CSP as a <meta> tag
    (static hosting cannot send headers; frame-ancestors is not allowed in <meta>).

    The patterns accept the ways HTML formatters such as Prettier rewrite a tag
    (spacing, letter case, the optional "/>"), and each must match exactly once.
    """
    csp = content_security_policy(page, script_sources=("'self'",), frame_ancestors=False)
    csp_tag = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    edits = [
        (r'<html\s+lang="en"\s*>', lambda m: '<html lang="en" data-backend="browser">'),
        (r'([ \t]*)<meta\s+charset="utf-8"\s*/?>', lambda m: f"{m[0]}\n{m[1]}{csp_tag}"),
        # On Hugging Face the page runs in a frame that may open new tabs but not leave it,
        # and GitHub refuses to load in a frame, so links to it open in a new tab.
        (
            r'<a\s+href="docs"\s*>',
            lambda m: f'<a href="{SOURCE_URL}#use-the-api" target="_blank" rel="noopener">',
        ),
    ]
    for pattern, replacement in edits:
        page, count = re.subn(pattern, replacement, page, flags=re.IGNORECASE)
        if count != 1:
            raise ValueError(f"expected exactly one match for {pattern!r} in the page, got {count}")
    return page


def build_site(output_dir: Path, models_dir: Path = MODELS_DIR) -> dict:
    """Write the complete static site to output_dir (replacing its contents)."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    web = files("superconductor_tc") / "web"
    manifest = export_browser_model(models_dir, output_dir)
    page = (web / "index.html").read_text(encoding="utf-8")
    (output_dir / "index.html").write_text(browser_page(page), encoding="utf-8")
    script = (web / "browser.js").read_text(encoding="utf-8")
    (output_dir / "browser.js").write_text(script, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the static in-browser demo site.")
    parser.add_argument("--output", type=Path, default=Path("site"))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    manifest = build_site(args.output, args.models_dir)
    total = sum(f.stat().st_size for f in args.output.iterdir())
    print(f"Wrote {args.output}/ ({total / 1e6:.1f} MB) for model {manifest['model_id']}")


if __name__ == "__main__":
    main()
