"""Parse chemical formula strings into element amounts.

Supported syntax (whitespace is ignored):
    YBa2Cu3O7            element symbols with optional amounts (default 1)
    Ba0.2La1.8Cu1O4      decimal amounts
    (Ba0.6K0.4)Fe2As2    parentheses with an optional multiplier, nested as needed

If an element appears more than once (e.g. "Tl1Sr2Sr0.5Y0.5Cu2O7"), its amounts are summed.
"""

from __future__ import annotations

import math
import re

from superconductor_tc.elements import ATOMIC_NUMBER, ELEMENTS_BEYOND_RN

MAX_FORMULA_LENGTH = 200
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+")  # ASCII digits only, not any Unicode digit
_SYMBOL = re.compile(r"[A-Z][a-z]?")


class FormulaError(ValueError):
    """Raised when a formula string cannot be parsed or is outside the model's scope."""


def parse_formula(text: str) -> dict[str, float]:
    """Return {element symbol: total amount} for a chemical formula.

    >>> parse_formula("YBa2Cu3O7")
    {'Y': 1.0, 'Ba': 2.0, 'Cu': 3.0, 'O': 7.0}
    """
    if not isinstance(text, str):
        raise FormulaError(f"formula must be a string, got {type(text).__name__}")
    formula = "".join(text.split())
    if not formula:
        raise FormulaError("formula is empty")
    if len(formula) > MAX_FORMULA_LENGTH:
        raise FormulaError(f"formula is longer than {MAX_FORMULA_LENGTH} characters")

    counts, end = _parse_sequence(formula, 0)
    if end != len(formula):
        raise FormulaError(f"unexpected ')' at position {end + 1} in '{formula}'")
    if not counts:
        raise FormulaError(f"no elements found in '{formula}'")
    return counts


def _parse_sequence(formula: str, pos: int) -> tuple[dict[str, float], int]:
    """Parse elements and parenthesised groups until ')' or the end of the string."""
    counts: dict[str, float] = {}
    while pos < len(formula) and formula[pos] != ")":
        char = formula[pos]
        if char == "(":
            inner, pos = _parse_sequence(formula, pos + 1)
            if pos >= len(formula):
                raise FormulaError(f"missing ')' in '{formula}'")
            if not inner:
                raise FormulaError(f"empty parentheses in '{formula}'")
            multiplier, pos = _parse_amount(formula, pos + 1)
            for symbol, amount in inner.items():
                counts[symbol] = counts.get(symbol, 0.0) + amount * multiplier
            continue

        match = _SYMBOL.match(formula, pos)
        if match is None:
            raise FormulaError(f"unexpected character '{char}' at position {pos + 1}")
        symbol = match.group()
        _check_symbol(symbol)
        amount, pos = _parse_amount(formula, match.end())
        counts[symbol] = counts.get(symbol, 0.0) + amount
    return counts, pos


def _parse_amount(formula: str, pos: int) -> tuple[float, int]:
    """Read an optional number at pos. A missing number means 1."""
    match = _NUMBER.match(formula, pos)
    if match is None:
        return 1.0, pos
    amount = float(match.group())
    if amount <= 0 or not math.isfinite(amount):
        raise FormulaError(f"amounts must be positive, got '{match.group()}'")
    return amount, match.end()


def _check_symbol(symbol: str) -> None:
    if symbol in ATOMIC_NUMBER:
        return
    if symbol in ELEMENTS_BEYOND_RN:
        raise FormulaError(
            f"element '{symbol}' is heavier than radon; the model only supports H to Rn"
        )
    raise FormulaError(f"unknown element symbol '{symbol}'")
