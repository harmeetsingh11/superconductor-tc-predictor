"""Composition descriptors: the numbers a model sees for a chemical formula.

NumPy only (no pandas or scikit-learn), so the lightweight serverless service can compute
exactly the same features as training without installing the training stack.
`superconductor_tc.features` wraps these functions in a scikit-learn transformer.

The features are bit-for-bit deterministic: sums use math.fsum (exactly rounded, so the
order of additions does not matter) and the logarithm is computed in plain IEEE
arithmetic (deterministic_log). NumPy's dot product (BLAS) and np.log change their last bit
with the CPU, which could tip a tree split for a material sitting exactly on a threshold.
The browser version (web/browser.js) uses the same algorithms and gets the same bits.
"""

from __future__ import annotations

import math
import struct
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
    return vector / math.fsum(vector)


def _summary_features(fractions: np.ndarray, family: str) -> list[float]:
    present = fractions > 0
    z_mean = math.fsum(fractions * _Z)
    group_mean = math.fsum(fractions * _GROUP)
    z_dev, group_dev = _Z - z_mean, _GROUP - group_mean
    return [
        float(present.sum()),
        z_mean,
        math.sqrt(math.fsum(fractions * (z_dev * z_dev))),
        float(_Z[present].min()),
        float(_Z[present].max()),
        math.fsum(fractions * _PERIOD),
        group_mean,
        math.sqrt(math.fsum(fractions * (group_dev * group_dev))),
        -math.fsum(float(f) * deterministic_log(float(f)) for f in fractions[present]),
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


# fdlibm's natural logarithm (e_log.c), the algorithm behind Math.log in V8 and
# SpiderMonkey, written in plain IEEE double arithmetic: each operation is rounded on its
# own, so the result is identical on every CPU and in web/browser.js (error < 1 ulp).
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_TWO54 = 1.80143985094819840000e16
_LG1, _LG2, _LG3, _LG4, _LG5, _LG6, _LG7 = (
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
)


def _high_low(x: float) -> tuple[int, int]:
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    return bits >> 32, bits & 0xFFFFFFFF


def _from_high_low(high: int, low: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", (high << 32) | low))[0]


def deterministic_log(x: float) -> float:
    """Natural logarithm of a positive finite number, the same bits everywhere."""
    if not (x > 0 and math.isfinite(x)):
        raise ValueError(f"deterministic_log needs a positive finite number, got {x}")
    hx, lx = _high_low(x)
    k = 0
    if hx < 0x00100000:  # subnormal: scale up
        k -= 54
        x *= _TWO54
        hx, lx = _high_low(x)
    k += (hx >> 20) - 1023
    hx &= 0x000FFFFF
    i = (hx + 0x95F64) & 0x100000
    x = _from_high_low(hx | (i ^ 0x3FF00000), lx)  # normalise x or x/2
    k += i >> 20
    f = x - 1.0
    if (0x000FFFFF & (2 + hx)) < 3:  # -2**-20 <= f < 2**-20
        if f == 0.0:
            if k == 0:
                return 0.0
            dk = float(k)
            return dk * _LN2_HI + dk * _LN2_LO
        r = f * f * (0.5 - 0.33333333333333333 * f)
        if k == 0:
            return f - r
        dk = float(k)
        return dk * _LN2_HI - ((r - dk * _LN2_LO) - f)
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147A
    w = z * z
    j = 0x6B851 - hx
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    i |= j
    r = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + r))
        return dk * _LN2_HI - ((hfsq - (s * (hfsq + r) + dk * _LN2_LO)) - f)
    if k == 0:
        return f - s * (f - r)
    return dk * _LN2_HI - ((s * (f - r) - dk * _LN2_LO) - f)
