import numpy as np
import pytest

from superconductor_tc.intervals import GLOBAL, apply_margins, calibrate_margins, conformal_margin


def too_narrow_intervals(rng, n, noise_scale):
    """True values y ~ N(0, noise_scale) with intervals that cover only about 40% of them."""
    y = rng.normal(0, noise_scale, n)
    half_width = 0.5 * noise_scale  # a real 80% interval would need about 1.28 * scale
    return -half_width * np.ones(n), half_width * np.ones(n), y


def coverage(low, high, y):
    return np.mean((y >= low) & (y <= high))


def test_margin_is_zero_for_a_perfectly_sized_interval():
    y = np.arange(10, dtype=float)
    # Every point sits exactly on an interval end: scores are all 0.
    assert conformal_margin(y, y, y, coverage=0.8) == 0.0


def test_margin_matches_a_hand_computed_example():
    lower, upper = np.zeros(4), np.zeros(4)
    y = np.array([1.0, 2.0, 3.0, 4.0])  # scores = 1, 2, 3, 4
    # k = ceil((4 + 1) * 0.5) = 3 -> the 3rd smallest score
    assert conformal_margin(lower, upper, y, coverage=0.5) == 3.0


def test_calibration_restores_the_requested_coverage():
    rng = np.random.default_rng(0)
    cal_low, cal_high, cal_y = too_narrow_intervals(rng, 2000, noise_scale=10)
    test_low, test_high, test_y = too_narrow_intervals(rng, 20000, noise_scale=10)
    assert coverage(test_low, test_high, test_y) < 0.5  # badly under-covering before

    margin = conformal_margin(cal_low, cal_high, cal_y, coverage=0.8)
    assert coverage(test_low - margin, test_high + margin, test_y) == pytest.approx(0.8, abs=0.02)


def test_per_group_calibration_gives_each_group_its_coverage():
    rng = np.random.default_rng(1)
    parts = {"quiet": 1.0, "noisy": 20.0}
    cal, test = [], []
    for name, scale in parts.items():
        cal.append((name, *too_narrow_intervals(rng, 1500, scale)))
        test.append((name, *too_narrow_intervals(rng, 15000, scale)))

    groups = np.concatenate([[name] * len(part_y) for name, _, _, part_y in cal])
    lower, upper, y = (np.concatenate([c[i] for c in cal]) for i in (1, 2, 3))
    margins = calibrate_margins(lower, upper, y, groups, coverage=0.8)
    assert margins["noisy"] > margins["quiet"]

    for name, t_low, t_high, t_y in test:
        margin = margins[name]
        assert coverage(t_low - margin, t_high + margin, t_y) == pytest.approx(0.8, abs=0.02)


def test_small_groups_fall_back_to_the_global_margin():
    y = np.arange(100, dtype=float)
    groups = ["big"] * 95 + ["tiny"] * 5
    margins = calibrate_margins(np.zeros(100), np.zeros(100), y, groups, 0.8, min_group_size=50)
    assert "big" in margins and "tiny" not in margins
    low, high = apply_margins([10.0], [20.0], ["tiny"], margins)
    assert high[0] == 20.0 + margins[GLOBAL]


def test_lower_bound_is_never_negative_and_crossed_intervals_collapse():
    low, high = apply_margins([1.0, 50.0], [3.0, 52.0], ["g", "g"], {GLOBAL: -1.5})
    assert low[0] == high[0] == 2.0  # 1+1.5=2.5 > 3-1.5=1.5 -> collapsed to the middle
    low, high = apply_margins([1.0], [3.0], ["g"], {GLOBAL: 5.0})
    assert low[0] == 0.0 and high[0] == 8.0


@pytest.mark.parametrize("bad", [0, 1, 1.5])
def test_invalid_coverage(bad):
    with pytest.raises(ValueError):
        conformal_margin([0], [1], [0.5], coverage=bad)
