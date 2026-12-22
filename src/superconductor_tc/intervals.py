"""Prediction intervals with conformalized quantile regression (CQR).

A quantile regressor predicts a lower and an upper quantile of Tc (e.g. the 10th and
90th percentiles, an 80% interval). Trained on the training data, such intervals are
usually too narrow on new materials: on this dataset an "80%" interval contains the
true Tc only about 60% of the time.

Split-conformal calibration fixes this (Romano, Patterson & Candès, "Conformalized
Quantile Regression", NeurIPS 2019): on calibration data the model never saw, measure by
how much the intervals miss, then widen every interval by that margin. If new materials
are exchangeable with the calibration materials, the requested coverage is guaranteed.

Margins are computed per material family ("Mondrian" conformal prediction), so each
family gets the requested coverage, not only the dataset as a whole. Families with too
little calibration data fall back to the global margin.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

GLOBAL = "*"  # key of the margin used for groups without their own calibration


def conformal_margin(lower, upper, y, coverage: float) -> float:
    """Margin to add to both interval ends so that `coverage` of the points are covered.

    The conformity score of a point is how far it falls outside its interval (negative
    if inside). The margin is the finite-sample-corrected `coverage` quantile of those
    scores. It can be negative, which narrows intervals that were too wide.
    """
    lower, upper, y = (np.asarray(a, dtype=float) for a in (lower, upper, y))
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    if len(y) == 0:
        raise ValueError("need at least one calibration point")
    scores = np.sort(np.maximum(lower - y, y - upper))
    # The k-th smallest score, with k = ceil((n + 1) * coverage): the finite-sample-valid
    # quantile. With very few points k can exceed n; the largest score is used then.
    k = int(np.ceil((len(scores) + 1) * coverage))
    return float(scores[min(k, len(scores)) - 1])


def calibrate_margins(
    lower, upper, y, groups, coverage: float, min_group_size: int = 50
) -> dict[str, float]:
    """One conformal margin per group, plus a global margin under the key GLOBAL."""
    lower, upper, y = (np.asarray(a, dtype=float) for a in (lower, upper, y))
    groups = np.asarray(groups).astype(str)
    margins = {GLOBAL: conformal_margin(lower, upper, y, coverage)}
    for group in np.unique(groups):
        mask = groups == group
        if mask.sum() >= min_group_size:
            margins[group] = conformal_margin(lower[mask], upper[mask], y[mask], coverage)
    return margins


def apply_margins(
    lower, upper, groups, margins: Mapping[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Widen each interval by its group's margin. Tc is never negative: ends are clipped at 0."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    margin = np.array([margins.get(str(g), margins[GLOBAL]) for g in np.asarray(groups)])
    low, high = lower - margin, upper + margin
    # A negative margin can make a very narrow interval cross over: collapse it to its middle.
    crossed = low > high
    low[crossed] = high[crossed] = (low[crossed] + high[crossed]) / 2
    return np.maximum(low, 0.0), np.maximum(high, 0.0)
