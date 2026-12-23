"""Composition descriptors: the numbers a model sees for a chemical formula.

NumPy only (no pandas or scikit-learn), so the lightweight serverless service can compute
exactly the same features as training without installing the training stack.
`superconductor_tc.features` wraps these functions in a scikit-learn transformer.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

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


def featurize_many(formulas: list[str]) -> np.ndarray:
    """Feature matrix (one row per formula, columns = FEATURE_COLUMNS)."""
    if not formulas:
        return np.empty((0, len(FEATURE_COLUMNS)))
    return np.vstack([featurize_one(formula) for formula in formulas])
