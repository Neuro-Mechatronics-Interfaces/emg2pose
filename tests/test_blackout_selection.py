import numpy as np
import pytest

from emg2hand.blackout_selection import (
    DigitSelector,
    prediction_features,
    training_gain,
)


def example():
    rng = np.random.default_rng(20)
    a = rng.normal(0.05, 0.01, (50, 21, 3))
    b = a + 0.004
    lengths = np.ones((5, 3)) * 0.02
    return a, b, lengths


def test_digit_decisions_preserve_missing_joints_and_apply_to_whole_window():
    a, b, lengths = example()
    b[8, 4] = np.nan
    a[7, 8] = np.nan
    x = prediction_features(a, b, lengths, 1.0)
    assert np.isnan(x[:2]).all() and np.isfinite(x[2:]).all()
    model = DigitSelector.fit(np.tile(x, (30, 1)), np.ones(150))
    result, chosen, _ = model.apply(a, b, lengths, 1.0)
    np.testing.assert_array_equal(chosen, [False, False, True, True, True])
    np.testing.assert_array_equal(result[:, :9], a[:, :9])
    np.testing.assert_allclose(result[:, 9:], (a[:, 9:] + b[:, 9:]) / 2)
    np.testing.assert_array_equal(np.isfinite(result), np.isfinite(a))
    short, used, _ = model.apply(a, b, lengths, 0.3)
    assert not used.any()
    np.testing.assert_array_equal(short, a)


def test_selector_targets_and_fallback():
    a, b, lengths = example()
    truth = a.copy()
    truth[:31, 4] = np.nan
    gains = training_gain(a, b, truth)
    assert np.isnan(gains[0])
    np.testing.assert_allclose(gains[1:], -2 * np.sqrt(3))
    x = prediction_features(a, b, lengths, 0.48)
    with pytest.raises(ValueError, match="Insufficient"):
        DigitSelector.fit(x, gains)
    model = DigitSelector.fit(np.tile(x, (20, 1)), np.tile(gains, 20))
    result, chosen, _ = model.apply(a, b, lengths, 1)
    assert not chosen.any()
    np.testing.assert_array_equal(a, result)
    with pytest.raises(ValueError):
        prediction_features(a, b, -lengths, 1)
