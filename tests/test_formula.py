import re

import numpy as np
import pytest

from superconductor_tc.elements import ATOMIC_NUMBER, ELEMENTS
from superconductor_tc.formula import FormulaError, parse_formula


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("YBa2Cu3O7", {"Y": 1, "Ba": 2, "Cu": 3, "O": 7}),
        ("Ba0.2La1.8Cu1O4", {"Ba": 0.2, "La": 1.8, "Cu": 1, "O": 4}),
        ("MgB2", {"Mg": 1, "B": 2}),
        ("Nb", {"Nb": 1}),
        (" Y Ba2 Cu3 O7 ", {"Y": 1, "Ba": 2, "Cu": 3, "O": 7}),  # whitespace ignored
        ("Ga1Sr2Ca3Cu4O11.", {"Ga": 1, "Sr": 2, "Ca": 3, "Cu": 4, "O": 11}),  # trailing dot
        ("Tl1Sr2Sr0.5Y0.5Cu2O7", {"Tl": 1, "Sr": 2.5, "Y": 0.5, "Cu": 2, "O": 7}),  # repeats
        ("(Ba0.6K0.4)Fe2As2", {"Ba": 0.6, "K": 0.4, "Fe": 2, "As": 2}),
        ("Ca2(Cu(O2)2)3", {"Ca": 2, "Cu": 3, "O": 12}),  # nested groups
        ("CO", {"C": 1, "O": 1}),  # carbon + oxygen, not cobalt
        ("Co", {"Co": 1}),
    ],
)
def test_valid_formulas(formula, expected):
    assert parse_formula(formula) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("formula", "message"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("Xx2", "unknown element symbol 'Xx'"),
        ("U1Pt3", "heavier than radon"),
        ("Cu-O", "unexpected character '-'"),
        ("ybco", "unexpected character 'y'"),
        ("(BaK", "missing ')'"),
        ("BaK)", "unexpected ')'"),
        ("()2", "empty parentheses"),
        ("Cu0O", "must be positive"),
        ("Cu" * 101, "longer than"),
    ],
)
def test_invalid_formulas(formula, message):
    with pytest.raises(FormulaError, match=re.escape(message)):
        parse_formula(formula)


def test_non_string_input():
    with pytest.raises(FormulaError, match="must be a string"):
        parse_formula(None)


def test_every_dataset_formula_matches_its_element_columns(unique_m):
    """Parsing each 'material' string reproduces the dataset's 86 element-count columns.

    This is what lets the API work from a formula alone: the parser recovers exactly
    the composition the model was trained on, for all 21,263 rows.
    """
    parsed = np.zeros((len(unique_m), len(ELEMENTS)))
    for row, formula in enumerate(unique_m["material"]):
        for symbol, amount in parse_formula(formula).items():
            parsed[row, ATOMIC_NUMBER[symbol] - 1] = amount
    expected = unique_m[list(ELEMENTS)].to_numpy(dtype=float)
    np.testing.assert_allclose(parsed, expected, atol=1e-9)
