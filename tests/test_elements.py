import pytest

from superconductor_tc.elements import ATOMIC_NUMBER, ELEMENTS, ELEMENTS_BEYOND_RN, group, period


def test_elements_match_dataset_columns(unique_m):
    """The model's element list must be exactly the dataset's element columns, in order."""
    assert tuple(unique_m.columns[:-2]) == ELEMENTS


def test_atomic_numbers():
    assert len(ELEMENTS) == 86
    assert ATOMIC_NUMBER["H"] == 1
    assert ATOMIC_NUMBER["Cu"] == 29
    assert ATOMIC_NUMBER["Rn"] == 86
    assert not ELEMENTS_BEYOND_RN & set(ELEMENTS)


@pytest.mark.parametrize(
    ("symbol", "expected_group", "expected_period"),
    [
        ("H", 1, 1),
        ("He", 18, 1),
        ("B", 13, 2),
        ("O", 16, 2),
        ("Al", 13, 3),
        ("Sc", 3, 4),
        ("Cu", 11, 4),
        ("Y", 3, 5),
        ("Ba", 2, 6),
        ("La", 3, 6),
        ("Lu", 3, 6),
        ("Hf", 4, 6),
        ("Bi", 15, 6),
        ("Rn", 18, 6),
    ],
)
def test_group_and_period(symbol, expected_group, expected_period):
    z = ATOMIC_NUMBER[symbol]
    assert group(z) == expected_group
    assert period(z) == expected_period


@pytest.mark.parametrize("z", [0, 87])
def test_out_of_range_atomic_number(z):
    with pytest.raises(ValueError):
        group(z)
    with pytest.raises(ValueError):
        period(z)
