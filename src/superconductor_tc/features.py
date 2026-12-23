"""Turn chemical formulas into model features.

The same `FormulaFeaturizer` is used for training and inside the prediction API, so the
features a model sees in production are computed by exactly the code it was trained with.
It is a scikit-learn transformer, so it can sit at the front of a `Pipeline`. The feature
arithmetic itself lives in `superconductor_tc.descriptors` (NumPy only), which the
serverless service uses directly.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from superconductor_tc.descriptors import (
    FEATURE_COLUMNS,
    FRACTION_COLUMNS,
    SUMMARY_COLUMNS,
    composition_fractions,
    featurize_many,
    featurize_one,
    material_family,
)

# Re-exported so existing imports (`from superconductor_tc.features import ...`) keep working.
__all__ = [
    "FEATURE_COLUMNS",
    "FRACTION_COLUMNS",
    "SUMMARY_COLUMNS",
    "FormulaFeaturizer",
    "composition_fractions",
    "featurize_one",
    "material_family",
]


class FormulaFeaturizer(TransformerMixin, BaseEstimator):
    """scikit-learn transformer: chemical formula strings -> numeric feature DataFrame.

    Accepts a list, array or Series of formulas, or a one-column DataFrame.
    Stateless: `fit` learns nothing, so it is safe to use inside cross-validation.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> pd.DataFrame:
        formulas, index = _as_formula_list(X)
        return pd.DataFrame(featurize_many(formulas), columns=FEATURE_COLUMNS, index=index)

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
