import pandas as pd
import pytest

from superconductor_tc.dataset import (
    EXCLUDED_MATERIALS,
    EXCLUSION_GROUPS,
    clean,
    composition_key,
    load_clean_dataset,
    load_raw,
)


def test_composition_key_ignores_scale_and_order():
    assert composition_key("MgB2") == composition_key("Mg2B4") == composition_key("B2Mg1")
    assert composition_key("MgB2") == "B0.666667 Mg0.333333"


def test_composition_key_distinguishes_compositions():
    assert composition_key("MgB2") != composition_key("MgB3")


def test_scaled_formulas_from_the_dataset_share_a_key():
    """A real case from the raw data: the same material written at two scales."""
    assert composition_key("V3Si0.9Al0.1") == composition_key("V0.75Si0.225Al0.025")


@pytest.fixture
def toy_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "material": ["MgB2", "Mg2B4", "B2Mg1", "Y1Ba2Cu3O7", "Pr185Ce0.15Cu1O4", "C60"],
            "critical_temp": [39.0, 38.0, 30.0, 92.0, 20.0, 52.0],
        }
    )


def test_clean_merges_same_composition_with_median(toy_raw):
    table = clean(toy_raw).set_index("composition")
    mgb2 = table.loc[composition_key("MgB2")]
    assert mgb2["tc"] == 38.0  # median of 39, 38, 30
    assert mgb2["n_reports"] == 3
    assert mgb2["tc_spread"] == 9.0


def test_clean_drops_excluded_records(toy_raw):
    table = clean(toy_raw)
    assert not table["material"].isin(EXCLUDED_MATERIALS).any()
    assert len(table) == 2  # MgB2 (merged) and YBCO


def test_clean_adds_family_and_label(toy_raw):
    table = clean(toy_raw).set_index("material")
    assert table.loc["Y1Ba2Cu3O7", "family"] == "cuprate"
    assert table.loc["Y1Ba2Cu3O7", "above_77k"] == 1
    assert table.loc["MgB2", "above_77k"] == 0


def test_clean_keeps_the_most_reported_spelling():
    raw = pd.DataFrame({"material": ["B2Mg1", "MgB2", "MgB2"], "critical_temp": [39, 39, 39]})
    assert clean(raw)["material"].tolist() == ["MgB2"]


def test_every_excluded_material_exists_in_the_raw_data():
    """Catches typos in the exclusion list itself: each entry must match a raw record."""
    raw_materials = set(load_raw()["material"])
    assert set(EXCLUDED_MATERIALS) <= raw_materials


def test_exclusion_groups_cover_the_exclusion_list():
    grouped = {name for group in EXCLUSION_GROUPS.values() for name in group}
    assert grouped == set(EXCLUDED_MATERIALS)


def test_real_dataset_after_cleaning():
    """Regression test on the committed data (its checksum is fixed in data/)."""
    table = load_clean_dataset()
    assert len(table) == 15144
    assert table["composition"].is_unique
    assert int(table["above_77k"].sum()) == 2662
    assert table["tc"].between(0, 200).all()
    assert table["n_reports"].sum() == 21263 - 23  # every kept raw row is accounted for
