"""Train the final models and save them for the prediction service.

Usage:
    uv run python train.py                         # configs/train.yaml -> models/
    uv run python train.py --config my.yaml --output /tmp/models

The training procedure itself lives in `superconductor_tc.training`, so it is tested and
shared; this script only handles the command line, logging and the final summary.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from superconductor_tc.artifacts import MODELS_DIR
from superconductor_tc.config import PROJECT_ROOT
from superconductor_tc.training import TrainConfig, save_artifacts, train

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the superconductor Tc models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    parser.add_argument("--output", type=Path, default=MODELS_DIR, help="where to save the models")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    config = TrainConfig.from_yaml(args.config)
    result = train(config)
    paths = save_artifacts(result, args.output)

    meta = result.metadata
    reg = meta["test_metrics"]["regression"]
    clf = meta["test_metrics"]["classification"]
    cov = meta["test_metrics"]["intervals"]
    print("\nSaved:")
    for path in paths:
        print(f"  {path}")
    print(f"\nModel {meta['model_id']}, test set ({meta['data']['test_materials']} materials):")
    print(
        f"  Tc regression  RMSE {reg['rmse']:.2f} K | MAE {reg['mae']:.2f} K | R² {reg['r2']:.3f}"
    )
    print(
        f"  Tc >= 77 K     ROC AUC {clf['roc_auc']:.3f} | PR AUC {clf['pr_auc']:.3f}"
        f" | F1 {clf['f1']:.3f} at threshold {clf['threshold']:.2f}"
    )
    print(
        f"  80% intervals  coverage {cov['coverage']['all']:.3f}"
        f" (before calibration {cov['coverage_before_calibration']['all']:.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
