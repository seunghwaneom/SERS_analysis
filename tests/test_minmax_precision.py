import numpy as np
import pytest

from sers_core.preprocess import level_full_range_endpoints, min_max_normalize


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_linear_endpoint_residual_is_not_amplified(scale):
    x = np.linspace(2180.0, 2280.0, 301)
    y = np.linspace(1.0, 2.0, 301) * scale
    original_x, original_y = x.copy(), y.copy()
    leveled, _ = level_full_range_endpoints(x, y)
    original_leveled = leveled.copy()
    normalized = min_max_normalize(leveled)
    np.testing.assert_array_equal(normalized, np.zeros_like(y))
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(leveled, original_leveled)
    assert not np.shares_memory(normalized, leveled)


@pytest.mark.parametrize("scale", [1e-300, 1e-20, 1.0, 1e200])
@pytest.mark.parametrize("baseline", [0.0, -3.0, 3.0])
def test_small_nonconstant_spectra_are_scale_equivalent(scale, baseline):
    shape = np.array([0.0, 0.25, 1.0, 0.5, 0.0])
    y = (baseline + shape) * scale
    original = y.copy()
    with np.errstate(all="raise"):
        actual = min_max_normalize(y)
    np.testing.assert_allclose(actual, shape, rtol=2e-15, atol=2e-15)
    np.testing.assert_array_equal(y, original)


@pytest.mark.parametrize("baseline", [-1.5, 1.5])
def test_resolvable_changes_near_baseline_survive(baseline):
    step = 64 * np.spacing(abs(baseline))
    y = baseline + step * np.array([0.0, 0.5, 1.0, 0.0])
    np.testing.assert_array_equal(min_max_normalize(y), [0.0, 0.5, 1.0, 0.0])


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_clear_weak_feature_survives_leveling_and_normalization(scale):
    x = np.linspace(2180.0, 2280.0, 301)
    feature = np.maximum(1.0 - abs(x - 2230.0) / 5.0, 0.0)
    y = (np.linspace(1.0, 2.0, x.size) + 1e-10 * feature) * scale
    leveled, _ = level_full_range_endpoints(x, y)
    actual = min_max_normalize(leveled)
    assert np.argmax(actual) == 150
    assert actual[150] == 1.0
    np.testing.assert_allclose(actual, feature, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize("values", [[], [0.0], [0.0, 0.0], [-2.0, -2.0], [1e-300, 1e-300]])
def test_empty_and_constant_spectra_return_independent_zeros(values):
    y = np.asarray(values)
    with np.errstate(all="raise"):
        actual = min_max_normalize(y)
    np.testing.assert_array_equal(actual, np.zeros_like(y))
    assert not np.shares_memory(actual, y)


def test_subnormal_zero_baseline_signal_survives():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    y = np.array([0.0, smallest, 2 * smallest])
    with np.errstate(all="raise"):
        actual = min_max_normalize(y)
    np.testing.assert_array_equal(actual, [0.0, 0.5, 1.0])
