"""Load and clean the training data.

Both the notebook and `train.py` call `load_clean_dataset()`, so every model is trained
on exactly the same cleaned table. Each cleaning rule is justified in the notebook.

Cleaning steps:
1. Drop records known to be wrong (see EXCLUDED_MATERIALS): a typo, retracted
   (fraudulent) results, and cuprates whose copper was lost during data entry.
2. Merge rows that describe the same composition. The raw data has 15,542 distinct
   formula strings but only 15,164 distinct compositions: the same material is
   sometimes written differently (e.g. "V3Si0.9Al0.1" and "V0.75Si0.225Al0.025").
   Each composition becomes one row whose target is the median of its reported Tc
   values. Every row is then a unique material, so a plain random split can never put
   the same material in both the training and the test set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from superconductor_tc.config import LIQUID_NITROGEN_K, RAW_DIR
from superconductor_tc.elements import ELEMENTS
from superconductor_tc.features import composition_fractions, material_family
from superconductor_tc.formula import parse_formula

# Raw records removed before training, with the reason for each. Every entry was found
# during EDA (see notebook.ipynb, section 3.3) and checked by hand.
_TYPOS = {
    "Pr185Ce0.15Cu1O4": "typo: Pr185 instead of Pr1.85 (the cuprate Pr1.85Ce0.15CuO4)",
}
_RETRACTED = {
    "C60": "pure C60 field-effect results (Schon et al.), retracted for misconduct",
    "H1Br3C61": "C60/CHBr3 'at 117 K' (Schon et al., Science 2001), retracted",
    "H1Cl3C61": "C60/CHCl3 (Schon et al., Science 2001), retracted",
}
# High-Tc cuprates whose copper was lost when the record was entered: 'Ba2Cu3' became
# 'Ba23', 'Cu' became 'Ca', or 'Cu3' disappeared. Without copper these formulas describe
# compounds that are not the measured superconductor.
_MISSING_COPPER = {
    "Y1Ba23O": "YBa2Cu3O with 'Cu' dropped (Ba2 + Cu3 -> 'Ba23')",
    "Y0.8Pr0.2Ba23O7.6": "(Y,Pr)Ba2Cu3O7.6 with 'Cu' dropped",
    "Nd1Ba1.9La0.1O6.86": "Nd(Ba,La)2Cu3O7 with 'Cu3' missing",
    "Nd1Ba1.8La0.2O6.81": "Nd(Ba,La)2Cu3O7 with 'Cu3' missing",
    "Nd1Ba1.7La0.3O6.77": "Nd(Ba,La)2Cu3O7 with 'Cu3' missing",
    "Nd1Ba1.65La0.35O6.69": "Nd(Ba,La)2Cu3O7 with 'Cu3' missing",
    "Nd1Ba1.6La0.4O6.68": "Nd(Ba,La)2Cu3O7 with 'Cu3' missing",
    "Nd1.3Ba1.3Sr0.4O6.828": "Nd(Ba,Sr)2Cu3O7 with 'Cu3' missing",
    "Y1Ba2Ca2.85Fe0.15S0.15O": "YBa2(Cu,Fe)3O with 'Cu' recorded as 'Ca'",
    "Y1Ba2Ca2.55Fe0.3S0.3O": "YBa2(Cu,Fe)3O with 'Cu' recorded as 'Ca'",
    "Y1Ba2Ca2.55Fe0.45S0.45O": "YBa2(Cu,Fe)3O with 'Cu' recorded as 'Ca'",
    "Hg0.8Mo0.2Sr2Y0.35Ca0.65Ca2O6": "(Hg,Mo)Sr2(Y,Ca)Cu2O6 with 'Cu2' recorded as 'Ca2'",
    "Hg0.8Mo0.2Sr2Y0.6Ca0.4Ca2O6": "(Hg,Mo)Sr2(Y,Ca)Cu2O6 with 'Cu2' recorded as 'Ca2'",
    "Hg0.8Mo0.2Sr2Y0.5Ca0.5Ca2O6": "(Hg,Mo)Sr2(Y,Ca)Cu2O6 with 'Cu2' recorded as 'Ca2'",
    "Bi2Sr2Ca2O": "Bi-2223 (Bi2Sr2Ca2Cu3O10) with 'Cu3' missing",
    "Bi1.6Pb0.4Sr2Ca3.6O": "(Bi,Pb)-2223 with copper missing",
    "Bi1.95Sr1.45La0.6Ca1O6": "La-doped Bi-2201 (Bi2Sr2-xLaxCuO6) with 'Cu1' recorded as 'Ca1'",
}
EXCLUSION_GROUPS: dict[str, dict[str, str]] = {
    "typo": _TYPOS,
    "retracted": _RETRACTED,
    "missing copper": _MISSING_COPPER,
}
EXCLUDED_MATERIALS: dict[str, str] = {**_TYPOS, **_RETRACTED, **_MISSING_COPPER}

# Decimal places used when comparing compositions (atomic fractions).
COMPOSITION_DECIMALS = 6


def composition_key(formula: str) -> str:
    """Canonical text for a composition: elements in atomic-number order with fractions.

    Formulas describing the same composition get the same key, whatever their scale
    or element order: "MgB2", "Mg2B4" and "B2Mg1" all become "B0.666667 Mg0.333333".
    """
    fractions = composition_fractions(parse_formula(formula))
    return " ".join(
        f"{ELEMENTS[i]}{fractions[i]:.{COMPOSITION_DECIMALS}f}" for i in np.flatnonzero(fractions)
    )


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """The raw UCI table: one row per reported measurement (formula string + Tc)."""
    path = path or RAW_DIR / "unique_m.csv"
    return pd.read_csv(path, usecols=["material", "critical_temp"])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules. Returns one row per unique composition.

    Columns:
        material         most frequently reported formula string (ties: first reported)
        composition      canonical composition key (see `composition_key`)
        tc               median reported critical temperature, in kelvin
        n_reports        how many raw rows were merged into this one
        tc_spread        max - min of the reported Tc values (0 if reported once)
        family           cuprate / iron-based / other
        above_77k        1 if tc >= 77 K (liquid-nitrogen cooling is enough), else 0
    """
    kept = raw.loc[~raw["material"].isin(EXCLUDED_MATERIALS)].copy()
    kept["composition"] = kept["material"].map(composition_key)

    grouped = kept.groupby("composition", sort=False)
    table = pd.DataFrame(
        {
            "material": grouped["material"].agg(_most_reported_spelling),
            "tc": grouped["critical_temp"].median(),
            "n_reports": grouped.size(),
            "tc_spread": grouped["critical_temp"].agg(lambda s: s.max() - s.min()),
        }
    ).reset_index()

    table["family"] = table["material"].map(lambda f: material_family(parse_formula(f)))
    table["above_77k"] = (table["tc"] >= LIQUID_NITROGEN_K).astype(int)
    columns = ["material", "composition", "tc", "n_reports", "tc_spread", "family", "above_77k"]
    return table[columns]


def _most_reported_spelling(spellings: pd.Series) -> str:
    """Most frequent formula string; ties go to the one reported first (deterministic)."""
    return spellings.value_counts(sort=False).idxmax()


def load_clean_dataset(path: Path | None = None) -> pd.DataFrame:
    """Raw data with all cleaning rules applied. This is what models are trained on."""
    return clean(load_raw(path))
