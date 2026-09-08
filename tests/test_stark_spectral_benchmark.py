from dataclasses import replace

import numpy as np
import pytest

from sers_core.models import pseudo_voigt
from sers_core.stark_spectral_benchmark import (
    NativeSpectrum, SpectralVariant, fit_spectral_variant, fit_spectral_variants,
    compare_information_criteria,
)


def spectra():
    out = []
    for i, u in enumerate((-0.5, 0.0, 0.5)):
        x = np.linspace(950, 1050, 101) + 0.02 * np.sin(np.arange(101) + i)
        y = 3 + 0.01 * (x - 1000) + pseudo_voigt(x, 20, 1000 + 2 * u, 5, 0.3)
        out.append(NativeSpectrum(str(i), u, x, y))
    return tuple(out)


def variant(**kwargs):
    return SpectralVariant('shared', ('band',), (1000.0,), ((985.0, 1015.0),),
        roi_bounds_cm1=(955, 1045), initial_sigma_cm1=5, sigma_bounds_cm1=(1, 15), **kwargs)


def test_native_order_input_preservation_and_full_covariance():
    records = spectra()
    before = tuple((r.x.copy(), r.y.copy()) for r in records)
    result = fit_spectral_variant(records, variant())
    assert result.fit_success, result.failure_reasons
    np.testing.assert_allclose(result.centers_cm1[:, 0], [999, 1000, 1001], atol=1e-5)
    assert result.center_covariance.shape == (3, 3)
    assert result.center_order == (('0', 'band'), ('1', 'band'), ('2', 'band'))
    for r, (x, y), row in zip(records, before, result.records):
        np.testing.assert_array_equal(r.x, x)
        np.testing.assert_array_equal(r.y, y)
        np.testing.assert_array_equal(row.x, x[(x >= 955) & (x <= 1045)])
    assert result.likelihood_status == 'comparable_normalized_maximum_likelihood'


def test_robust_loss_never_claims_gaussian_information_criterion_or_covariance():
    result = fit_spectral_variant(spectra(), variant(loss='soft_l1'))
    assert result.aic is None
    assert result.center_covariance is None
    assert 'robust_loss_covariance_not_calibrated' in result.covariance_unavailable_reasons


def test_information_criteria_require_same_raw_mask():
    first = fit_spectral_variant(spectra(), variant())
    second = fit_spectral_variant(spectra(), replace(variant(), variant_id='narrow', roi_bounds_cm1=(960, 1040)))
    with pytest.raises(ValueError, match='observations'):
        compare_information_criteria((first, second))


def test_failed_variant_kept_and_boundary_is_ineligible():
    bad = replace(variant(), center_bounds_cm1=((1003, 1004),), center_seeds_cm1=(1003.5,))
    result = fit_spectral_variants(spectra(), (bad,))[0]
    assert not result.fit_success
    assert 'parameter_boundary' in result.failure_reasons
    assert result.center_covariance is None


def test_irregular_grids_and_mixed_lengths_do_not_interpolate():
    records = spectra()
    last = records[-1]
    records = (*records[:-1], NativeSpectrum(last.record_id, last.potential_v, last.x[::2], last.y[::2]))
    result = fit_spectral_variant(records, variant(shape_scope='record_free'))
    assert result.fit_success, result.failure_reasons
    assert len(result.records[-1].x) < len(result.records[0].x)
    np.testing.assert_allclose(result.centers_cm1[:, 0], [999, 1000, 1001], atol=1e-4)


def test_duplicate_ids_and_unsorted_native_grid_rejected():
    with pytest.raises(ValueError, match='increasing'):
        NativeSpectrum('x', 0, np.array([1, 3, 2]), np.ones(3))
    with pytest.raises(ValueError, match='unique'):
        fit_spectral_variant((spectra()[0], spectra()[0]), variant())


def test_variant_input_failure_is_retained_without_aborting_other_variants():
    configs = (replace(variant(), variant_id='bad_noise', noise_model='gaussian_known'), variant())
    results = fit_spectral_variants(spectra(), configs)
    assert len(results) == 2
    assert not results[0].fit_success
    assert results[0].failure_reasons[0].startswith('variant_failed:ValueError:')
    assert results[1].fit_success


def test_noise_and_baseline_conditioning_changes_input_identity():
    records = spectra()
    known_one = tuple(replace(r, noise_std=1.0) for r in records)
    known_two = tuple(replace(r, noise_std=2.0) for r in records)
    config = variant(noise_model='gaussian_known')
    a, b = (fit_spectral_variant(rows, config) for rows in (known_one, known_two))
    assert a.input_id != b.input_id
    assert a.observation_id == b.observation_id
    assert len(compare_information_criteria((a, b))) == 2
    assert a.noise_parameter_count == 0
    provided = fit_spectral_variant(tuple(replace(r, baseline=np.ones_like(r.x)) for r in records), variant())
    ordinary = fit_spectral_variant(records, variant())
    assert provided.input_id != ordinary.input_id
    assert provided.aic is None


def test_controlled_overlap_shared_shape_false_slope_and_free_recovery():
    x = np.linspace(980, 1030, 126)
    u = np.array([-.4, 0, .4])
    rows = tuple(NativeSpectrum(str(i), v, x, 2 + pseudo_voigt(x, 20, 1000, 2.5*(1+.5*v), 0)
        + pseudo_voigt(x, 14, 1007, 2.5*(1+.5*v), 0)) for i, v in enumerate(u))
    config = SpectralVariant('controlled', ('a','b'), (1000,1007), ((996,1003.5),(1003.5,1011)),
        initial_sigma_cm1=2.5, sigma_bounds_cm1=(.3,6), fixed_eta=0, baseline_degree=0)
    shared = fit_spectral_variant(rows, config)
    linear = fit_spectral_variant(rows, replace(config, shape_scope='voltage_linear'))
    free = fit_spectral_variant(rows, replace(config, shape_scope='record_free'))
    assert shared.fit_success and linear.fit_success and free.fit_success
    assert abs(np.polyfit(u, shared.centers_cm1[:,1], 1)[0]) > .1
    np.testing.assert_allclose(linear.centers_cm1, np.tile([1000,1007], (3,1)), atol=1e-6)
    np.testing.assert_allclose(free.centers_cm1, np.tile([1000,1007], (3,1)), atol=1e-6)


def test_gaussian_iid_uniform_intensity_scaling_preserves_centers_and_covariance():
    records = tuple(replace(r, y=r.y + .02*np.sin(np.arange(len(r.y))*1.7)) for r in spectra())
    ordinary = fit_spectral_variant(records, variant())
    scaled = fit_spectral_variant(tuple(replace(r, y=r.y*1e-8) for r in records), variant())
    assert ordinary.fit_success, ordinary.failure_reasons
    assert scaled.fit_success, scaled.failure_reasons
    np.testing.assert_allclose(scaled.centers_cm1, ordinary.centers_cm1, atol=1e-7, rtol=0)
    np.testing.assert_allclose(scaled.center_covariance, ordinary.center_covariance, atol=1e-12, rtol=1e-4)
