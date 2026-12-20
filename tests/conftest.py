"""Shared test fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from superconductor_tc.config import RAW_DIR


@pytest.fixture(scope="session")
def unique_m() -> pd.DataFrame:
    """The real training table (formula, element counts, Tc). Loaded once per test run."""
    path = RAW_DIR / "unique_m.csv"
    if not path.exists():
        pytest.skip(f"dataset not found at {path}; run `make data`")
    return pd.read_csv(path)
