"""Turn chemical formulas into model features.

The same `FormulaFeaturizer` is used for training and inside the prediction API, so the
features a model sees in production are computed by exactly the code it was trained with.
It is a scikit-learn transformer, so it can sit at the front of a `Pipeline`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from superconductor_tc.elements import ATOMIC_NUMBER, ELEMENTS, group, period
from superconductor_tc.formula import parse_formula

# Per-element lookup arrays, aligned with ELEMENTS.
_Z = np.arange(1, len(ELEMENTS) + 1, dtype=float)
_PERIOD = np.array([period(z) for z in range(1, len(ELEMENTS) + 1)], dtype=float)
_GROUP = np.array([group(z) for z in range(1, len(ELEMENTS) + 1)], dtype=float)

FRACTION_COLUMNS = [f"frac_{symbol}" for symbol in ELEMENTS]
SUMMARY_COLUMNS = [
    "n_elements",  # number of distinct elements
    "z_mean",  # composition-weighted mean atomic number
    "z_std",  # composition-weighted spread of atomic numbers
    "z_min",
    "z_max",
    "period_mean",  # weighted mean periodic-table row
    "group_mean",  # weighted mean periodic-table column
    "group_std",
    "mixing_entropy",  # -sum(x ln x) over element fractions
    "max_fraction",  # share of the most abundant element
    "is_cuprate",  # contains Cu and O
    "is_iron_based",  # contains Fe with As, P, S, Se or Te (and is not a cuprate)
]
FEATURE_COLUMNS = FRACTION_COLUMNS + SUMMARY_COLUMNS

_IRON_PARTNERS = ("As", "P", "S", "Se", "Te")


def material_family(counts: Mapping[str, float]) -> str:
    """Broad superconductor family, used for features and for error analysis."""
    if "Cu" in counts and "O" in counts:
        return "cuprate"
    if "Fe" in counts and any(partner in counts for partner in _IRON_PARTNERS):
        return "iron-based"
    return "other"


def composition_fractions(counts: Mapping[str, float]) -> np.ndarray:
    """Amounts converted to atomic fractions that sum to 1, aligned with ELEMENTS."""
    vector = np.zeros(len(ELEMENTS))
    for symbol, amount in counts.items():
        vector[ATOMIC_NUMBER[symbol] - 1] += amount
    return vector / vector.sum()


def _summary_features(fractions: np.ndarray, family: str) -> list[float]:
    present = fractions > 0
    z_mean = float(fractions @ _Z)
    group_mean = float(fractions @ _GROUP)
    return [
        float(present.sum()),
        z_mean,
        float(np.sqrt(fractions @ (_Z - z_mean) ** 2)),
        float(_Z[present].min()),
        float(_Z[present].max()),
        float(fractions @ _PERIOD),
        group_mean,
        float(np.sqrt(fractions @ (_GROUP - group_mean) ** 2)),
        float(-(fractions[present] * np.log(fractions[present])).sum()),
        float(fractions.max()),
        float(family == "cuprate"),
        float(family == "iron-based"),
    ]


def featurize_one(formula: str) -> np.ndarray:
    """Feature vector for a single formula (raises FormulaError if it is invalid)."""
    counts = parse_formula(formula)
    fractions = composition_fractions(counts)
    return np.concatenate([fractions, _summary_features(fractions, material_family(counts))])


class FormulaFeaturizer(TransformerMixin, BaseEstimator):
    """scikit-learn transformer: chemical formula strings -> numeric feature DataFrame.

    Accepts a list, array or Series of formulas, or a one-column DataFrame.
    Stateless: `fit` learns nothing, so it is safe to use inside cross-validation.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> pd.DataFrame:
        formulas, index = _as_formula_list(X)
        rows = [featurize_one(formula) for formula in formulas]
        matrix = np.vstack(rows) if rows else np.empty((0, len(FEATURE_COLUMNS)))
        return pd.DataFrame(matrix, columns=FEATURE_COLUMNS, index=index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(FEATURE_COLUMNS, dtype=object)


def _as_formula_list(X) -> tuple[list, pd.Index | None]:
    """Normalise the accepted input types to a list, keeping a pandas index if there is one."""
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError("expected a single column of formulas")
        X = X.iloc[:, 0]
    if isinstance(X, str):
        raise TypeError("pass a list of formulas, not a single string")
    if not isinstance(X, Iterable):
        raise TypeError("formulas must be an iterable of strings")
    index = X.index if isinstance(X, pd.Series) else None
    return list(X), index
