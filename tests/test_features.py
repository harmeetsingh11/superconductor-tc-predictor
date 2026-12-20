import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from superconductor_tc.elements import ELEMENTS
from superconductor_tc.features import (
    FEATURE_COLUMNS,
    FRACTION_COLUMNS,
    FormulaFeaturizer,
    composition_fractions,
    material_family,
)
from superconductor_tc.formula import FormulaError, parse_formula


@pytest.fixture
def featurizer() -> FormulaFeaturizer:
    return FormulaFeaturizer()


def test_output_shape_and_columns(featurizer):
    out = featurizer.fit_transform(["YBa2Cu3O7", "MgB2", "Nb"])
    assert list(out.columns) == FEATURE_COLUMNS
    assert out.shape == (3, len(ELEMENTS) + 12)
    assert list(featurizer.get_feature_names_out()) == FEATURE_COLUMNS


def test_fractions_sum_to_one(featurizer):
    out = featurizer.transform(["YBa2Cu3O7", "Ba0.2La1.8Cu1O4", "(Ba0.6K0.4)Fe2As2"])
    np.testing.assert_allclose(out[FRACTION_COLUMNS].sum(axis=1), 1.0)


def test_fraction_values(featurizer):
    out = featurizer.transform(["MgB2"]).iloc[0]
    assert out["frac_Mg"] == pytest.approx(1 / 3)
    assert out["frac_B"] == pytest.approx(2 / 3)
    assert out["n_elements"] == 2


def test_formula_scale_does_not_change_features(featurizer):
    """Features depend on composition, not on how the formula unit is written."""
    out = featurizer.transform(["MgB2", "Mg2B4", "Mg0.5B1"])
    assert np.allclose(out.iloc[0], out.iloc[1])
    assert np.allclose(out.iloc[0], out.iloc[2])


def test_single_element_summary(featurizer):
    out = featurizer.transform(["Nb"]).iloc[0]
    assert out["z_mean"] == 41
    assert out["z_std"] == 0
    assert out["mixing_entropy"] == 0
    assert out["max_fraction"] == 1


@pytest.mark.parametrize(
    ("formula", "family"),
    [
        ("YBa2Cu3O7", "cuprate"),
        ("Ba0.2La1.8Cu1O4", "cuprate"),
        ("(Ba0.6K0.4)Fe2As2", "iron-based"),
        ("Fe1Se1", "iron-based"),
        ("MgB2", "other"),
        ("Fe1", "other"),
    ],
)
def test_material_family(formula, family):
    assert material_family(parse_formula(formula)) == family


def test_family_flags_match_family(featurizer):
    out = featurizer.transform(["YBa2Cu3O7", "Fe1Se1", "MgB2"])
    assert out["is_cuprate"].tolist() == [1, 0, 0]
    assert out["is_iron_based"].tolist() == [0, 1, 0]


def test_accepts_series_and_dataframe(featurizer):
    series = pd.Series(["MgB2", "Nb"], index=[10, 20], name="material")
    assert list(featurizer.transform(series).index) == [10, 20]
    assert featurizer.transform(series.to_frame()).shape[0] == 2


def test_rejects_bad_input(featurizer):
    with pytest.raises(TypeError):
        featurizer.transform("MgB2")  # a single string, not a list
    with pytest.raises(FormulaError):
        featurizer.transform(["MgB2", "Xx"])


def test_empty_input(featurizer):
    assert featurizer.transform([]).shape == (0, len(FEATURE_COLUMNS))


def test_works_inside_a_sklearn_pipeline():
    pipeline = make_pipeline(FormulaFeaturizer(), Ridge())
    pipeline.fit(["MgB2", "Nb", "YBa2Cu3O7"], [39.0, 9.2, 92.0])
    assert pipeline.predict(["MgB2"]).shape == (1,)


def test_dataset_fractions_match_element_columns(unique_m):
    """Fractions from the parser equal the dataset's element counts, normalised per row."""
    sample = unique_m.sample(500, random_state=0)
    counts = sample[list(ELEMENTS)].to_numpy(dtype=float)
    expected = counts / counts.sum(axis=1, keepdims=True)
    got = np.vstack([composition_fractions(parse_formula(f)) for f in sample["material"]])
    np.testing.assert_allclose(got, expected, atol=1e-12)
