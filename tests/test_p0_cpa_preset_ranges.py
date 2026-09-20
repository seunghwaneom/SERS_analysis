"""P0 AC-5: CPA preset uses native raw counts and joint background, routes CN
through staged review, and keeps display / search / fit ROIs distinct.

Covers:
- CC initial fit ROI defaults to 1930–2100 cm⁻¹ (CPABandSettings default)
- CC fit ROI is always contained inside the 1900–2120 cm⁻¹ review range
- CN search range proposal is 2190–2260 cm⁻¹ (staged, not direct computation)
- Display range 1700–2400 cm⁻¹ is separate from both fit and search ranges
- All three ROI types are mutually distinct
- Display-only changes do NOT alter the quantitative fingerprint (no refit)
- CC settings change (bounds_cm1) alters the quantitative fingerprint
- CN search range change alters the quantitative fingerprint
- is_display_only_change detects pure display modifications correctly
- CC _fit_model operates on native raw counts with joint background estimation
  (fitted_y == baseline + components; raw_y == windowed native intensities)
- CPABandSettings rejects bounds outside the 1900–2120 review range
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sers_core.cpa_band import CPABandSettings, _fit_model
from sers_core.cpa_preset import (
    CPA_P0_CC_FIT_RANGE_CM1,
    CPA_P0_CC_REVIEW_RANGE_CM1,
    CPA_P0_CN_SEARCH_RANGE_CM1,
    CPA_P0_DISPLAY_RANGE_CM1,
    P0CPAPreset,
)
from sers_core.types import ModelChoice


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _p0_native_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """Uniform 1200-point axis spanning 1700–2420 cm⁻¹ with a synthetic CC
    Lorentzian peak at ~1998 cm⁻¹ on a sloping background.

    A plain linspace is used so the axis is strictly increasing and free of
    floating-point non-uniformity that could trip the window-coverage check.
    This fixture covers the full display range (1700–2400) and provides ≥60
    points in the CC fit window (1930–2100).
    """
    x = np.linspace(1700.0, 2420.0, 1200)
    background = 800.0 + 0.2 * (x - 1700.0)
    peak = 2000.0 / (1.0 + ((x - 1998.0) / 10.0) ** 2)
    return x, background + peak


# ---------------------------------------------------------------------------
# Constants: canonical range values
# ---------------------------------------------------------------------------


def test_cc_initial_fit_roi_default_is_1930_2100() -> None:
    """CC fit range constant matches CPABandSettings default bounds_cm1."""
    assert CPA_P0_CC_FIT_RANGE_CM1 == (1930.0, 2100.0)
    settings = CPABandSettings()
    assert settings.bounds_cm1 == (1930.0, 2100.0), (
        "CPABandSettings default must match the P0 CC fit ROI constant"
    )


def test_cc_review_range_is_1900_2120() -> None:
    """CC review range (limits within which the fit ROI is examined) is 1900–2120."""
    assert CPA_P0_CC_REVIEW_RANGE_CM1 == (1900.0, 2120.0)
    lo, hi = CPA_P0_CC_REVIEW_RANGE_CM1
    fit_lo, fit_hi = CPA_P0_CC_FIT_RANGE_CM1
    assert lo <= fit_lo and fit_hi <= hi, (
        "CC fit ROI must be contained inside the review range"
    )


def test_cn_search_range_is_2190_2260() -> None:
    """CN staged proposal search range is 2190–2260 cm⁻¹."""
    assert CPA_P0_CN_SEARCH_RANGE_CM1 == (2190.0, 2260.0)


def test_display_range_is_1700_2400() -> None:
    """Observation / display range is 1700–2400 cm⁻¹."""
    assert CPA_P0_DISPLAY_RANGE_CM1 == (1700.0, 2400.0)


# ---------------------------------------------------------------------------
# P0CPAPreset defaults
# ---------------------------------------------------------------------------


def test_preset_defaults_match_canonical_constants() -> None:
    """P0CPAPreset field defaults must equal the canonical P0 range constants."""
    preset = P0CPAPreset()
    assert preset.display_range_cm1 == CPA_P0_DISPLAY_RANGE_CM1
    assert preset.cc_fit_range_cm1 == CPA_P0_CC_FIT_RANGE_CM1
    assert preset.cn_search_range_cm1 == CPA_P0_CN_SEARCH_RANGE_CM1


# ---------------------------------------------------------------------------
# ROI distinctness
# ---------------------------------------------------------------------------


def test_display_fit_search_ranges_are_mutually_distinct() -> None:
    """Display, CC fit, and CN search ranges must all be different from each other."""
    preset = P0CPAPreset()
    assert preset.display_range_cm1 != preset.cc_fit_range_cm1
    assert preset.display_range_cm1 != preset.cn_search_range_cm1
    assert preset.cc_fit_range_cm1 != preset.cn_search_range_cm1


def test_display_range_contains_cc_fit_range() -> None:
    """Display window must contain (but not equal) the CC fit range."""
    preset = P0CPAPreset()
    d_lo, d_hi = preset.display_range_cm1
    cc_lo, cc_hi = preset.cc_fit_range_cm1
    assert d_lo < cc_lo and cc_hi < d_hi, (
        "Display range must be strictly wider than the CC fit range"
    )


def test_cn_search_range_is_inside_display_range() -> None:
    """CN search range must fall within the display window."""
    preset = P0CPAPreset()
    d_lo, d_hi = preset.display_range_cm1
    cn_lo, cn_hi = preset.cn_search_range_cm1
    assert d_lo < cn_lo and cn_hi < d_hi


def test_cn_search_range_does_not_overlap_cc_fit_range() -> None:
    """CC fit range and CN search range must be disjoint."""
    preset = P0CPAPreset()
    cc_lo, cc_hi = preset.cc_fit_range_cm1
    cn_lo, cn_hi = preset.cn_search_range_cm1
    # CN is above CC
    assert cn_lo > cc_hi, (
        "CN search range must not overlap the CC fit range; CN is above CC"
    )


# ---------------------------------------------------------------------------
# CN is always staged
# ---------------------------------------------------------------------------


def test_cn_is_always_staged() -> None:
    """CN band computation is always routed through staged review, never direct."""
    preset = P0CPAPreset()
    assert preset.cn_staged is True


def test_cn_staged_is_true_regardless_of_search_range() -> None:
    """cn_staged remains True even when the CN search range is customised."""
    custom = replace(P0CPAPreset(), cn_search_range_cm1=(2200.0, 2270.0))
    assert custom.cn_staged is True


# ---------------------------------------------------------------------------
# cc_settings property
# ---------------------------------------------------------------------------


def test_preset_cc_settings_uses_cc_fit_range() -> None:
    """P0CPAPreset.cc_settings must use the preset's cc_fit_range_cm1."""
    preset = P0CPAPreset()
    assert preset.cc_settings.bounds_cm1 == preset.cc_fit_range_cm1


def test_preset_cc_settings_updated_when_fit_range_changes() -> None:
    """cc_settings.bounds_cm1 must reflect a modified cc_fit_range_cm1."""
    custom = replace(P0CPAPreset(), cc_fit_range_cm1=(1935.0, 2095.0))
    assert custom.cc_settings.bounds_cm1 == (1935.0, 2095.0)


# ---------------------------------------------------------------------------
# Quantitative fingerprint: display-only changes leave it unchanged
# ---------------------------------------------------------------------------


def test_display_only_change_does_not_alter_quantitative_fingerprint() -> None:
    """Changing only display_range_cm1 must leave the quantitative fingerprint unchanged."""
    preset = P0CPAPreset()
    wider_display = replace(preset, display_range_cm1=(1600.0, 2500.0))
    narrower_display = replace(preset, display_range_cm1=(1750.0, 2350.0))
    assert preset.quantitative_fingerprint() == wider_display.quantitative_fingerprint()
    assert preset.quantitative_fingerprint() == narrower_display.quantitative_fingerprint()


def test_cc_fit_range_change_alters_quantitative_fingerprint() -> None:
    """Changing cc_fit_range_cm1 must produce a different fingerprint (results invalidated)."""
    preset = P0CPAPreset()
    wider_cc = replace(preset, cc_fit_range_cm1=(1940.0, 2090.0))
    assert preset.quantitative_fingerprint() != wider_cc.quantitative_fingerprint()


def test_cn_search_range_change_alters_quantitative_fingerprint() -> None:
    """Changing cn_search_range_cm1 must produce a different fingerprint."""
    preset = P0CPAPreset()
    shifted_cn = replace(preset, cn_search_range_cm1=(2200.0, 2270.0))
    assert preset.quantitative_fingerprint() != shifted_cn.quantitative_fingerprint()


def test_any_existing_cpa_engine_setting_changes_quantitative_fingerprint() -> None:
    preset = P0CPAPreset()
    changed = P0CPAPreset(
        cc_fit_range_cm1=preset.cc_fit_range_cm1,
        settings=replace(preset.cc_settings, starts=preset.cc_settings.starts + 1),
    )
    assert preset.quantitative_fingerprint() != changed.quantitative_fingerprint()


def test_fingerprint_is_stable_across_calls() -> None:
    """quantitative_fingerprint() must return the same value on repeated calls."""
    preset = P0CPAPreset()
    assert preset.quantitative_fingerprint() == preset.quantitative_fingerprint()


# ---------------------------------------------------------------------------
# is_display_only_change
# ---------------------------------------------------------------------------


def test_is_display_only_change_detects_pure_display_modification() -> None:
    """is_display_only_change returns True iff only display_range_cm1 differs."""
    preset = P0CPAPreset()
    display_only = replace(preset, display_range_cm1=(1650.0, 2450.0))
    quantitative = replace(preset, cc_fit_range_cm1=(1940.0, 2090.0))
    both = replace(
        preset,
        display_range_cm1=(1650.0, 2450.0),
        cc_fit_range_cm1=(1940.0, 2090.0),
    )

    assert preset.is_display_only_change(display_only), (
        "A pure display-range change must be detected as display-only"
    )
    assert not preset.is_display_only_change(quantitative), (
        "A quantitative CC change must not be classified as display-only"
    )
    assert not preset.is_display_only_change(both), (
        "A change to both display and quantitative ranges must not be display-only"
    )
    assert not preset.is_display_only_change(preset), (
        "Identical presets do not represent a display-only change"
    )


def test_is_display_only_change_rejects_cn_range_change() -> None:
    """Changing cn_search_range_cm1 must not be classified as a display-only change."""
    preset = P0CPAPreset()
    cn_changed = replace(preset, cn_search_range_cm1=(2200.0, 2270.0))
    assert not preset.is_display_only_change(cn_changed)


# ---------------------------------------------------------------------------
# CC joint background and native raw counts
# ---------------------------------------------------------------------------


def test_cc_fit_uses_joint_background_estimation() -> None:
    """CC _fit_model estimates background jointly with peaks (fitted = baseline + components).

    This verifies the Seed constraint: 'native raw counts with joint background
    estimation' — the background is solved simultaneously with the peak parameters,
    not subtracted before fitting.
    """
    x, y = _p0_native_spectrum()
    settings = CPABandSettings(bounds_cm1=CPA_P0_CC_FIT_RANGE_CM1, starts=4)
    result = _fit_model(x, y, ModelChoice("pseudo_voigt", 1), settings)

    # Joint background: fitted must equal baseline + sum-of-components exactly
    np.testing.assert_allclose(
        result.fitted_y,
        result.baseline + result.components.sum(axis=0),
        rtol=1e-10,
        err_msg=(
            "CC fit must satisfy fitted_y = baseline + components (joint background "
            "estimation); a pre-subtraction step would violate this identity"
        ),
    )


def test_cc_fit_raw_y_contains_native_windowed_counts() -> None:
    """CC _fit_model receives the unmodified windowed intensities (native raw counts)."""
    x, y = _p0_native_spectrum()
    settings = CPABandSettings(bounds_cm1=CPA_P0_CC_FIT_RANGE_CM1, starts=4)
    result = _fit_model(x, y, ModelChoice("pseudo_voigt", 1), settings)

    mask = (x >= CPA_P0_CC_FIT_RANGE_CM1[0]) & (x <= CPA_P0_CC_FIT_RANGE_CM1[1])
    np.testing.assert_array_equal(
        result.raw_y,
        y[mask],
        err_msg=(
            "raw_y must equal the native windowed counts; "
            "any normalisation or pre-subtraction before fitting is forbidden"
        ),
    )


def test_cc_native_raw_counts_are_not_normalised() -> None:
    """CC fit raw_y magnitudes must reflect raw count scales (not [0, 1]-normalised)."""
    x, y = _p0_native_spectrum()
    settings = CPABandSettings(bounds_cm1=CPA_P0_CC_FIT_RANGE_CM1, starts=4)
    result = _fit_model(x, y, ModelChoice("pseudo_voigt", 1), settings)

    assert np.max(result.raw_y) > 100.0, (
        "CC fit raw_y has unrealistically small values; data may have been normalised"
    )
    assert np.max(np.abs(result.baseline)) > 100.0, (
        "CC fit baseline must reflect raw count magnitudes, not normalised values"
    )


# ---------------------------------------------------------------------------
# CPABandSettings review-range validation (reuses existing __post_init__ guard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bounds", "should_raise"),
    [
        ((1930.0, 2100.0), False),  # default — valid
        ((1900.0, 2120.0), False),  # widest valid bounds
        ((1920.0, 2060.0), False),  # narrower but inside review range
        ((1899.0, 2100.0), True),   # lo below 1900
        ((1930.0, 2121.0), True),   # hi above 2120
        ((1950.0, 2100.0), True),   # lo = 1950 fails: lo < 1950 required
        ((1930.0, 2050.0), True),   # hi = 2050 fails: hi > 2050 required
    ],
)
def test_cc_settings_bounds_enforced_within_review_range(
    bounds: tuple[float, float], should_raise: bool
) -> None:
    """CPABandSettings rejects bounds outside the 1900–2120 review window."""
    if should_raise:
        with pytest.raises(ValueError):
            CPABandSettings(bounds_cm1=bounds)
    else:
        s = CPABandSettings(bounds_cm1=bounds)
        assert s.bounds_cm1 == bounds
