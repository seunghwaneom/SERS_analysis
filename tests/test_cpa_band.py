from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from sers_core import cpa_band
from sers_core.cpa_band import (
    CPABandResult,
    CPABandSettings,
    _fit_model,
    compare_cpa_band,
    run_cpa_band_analysis,
)
from sers_core.models import _pseudo_voigt_value_and_jacobian
from sers_core.types import ModelChoice, ResidualDiagnostics, SpectralRecord


def native_record(noise_sigma=5.0):
    x = np.arange(1910.0, 2120.0, 0.65)
    p = np.array([[800., 1978., 12., .3], [1800., 2011., 10., .4], [500., 2040., 8., .2]])
    peaks, _ = _pseudo_voigt_value_and_jacobian(x[None, :], p[:, None, :], family="pseudo_voigt")
    baseline = 650 + 110 * (x - 2010) / 100
    y = baseline + peaks.sum(axis=0) + np.random.default_rng(12).normal(0, noise_sigma, x.size)
    return SpectralRecord("Au/CPA/SPOTA1/spectrum.asc", None, 0., 0, "SPOTA1", "A", x, y,
                          {"sam_compound": "CPA SAM", "metal_group_path": "Au"})


def test_simultaneous_peak_background_fit_recovers_overlapping_components():
    record = native_record()
    result = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 3),
                        CPABandSettings(starts=4))
    assert result.success
    np.testing.assert_allclose(result.centers_cm1, [1978., 2011., 2040.], atol=.25)
    np.testing.assert_allclose(result.baseline_coefficients, [650., 110.], atol=10)
    assert 3 < result.rmse_counts < 7
    assert result.n_parameters == 15
    np.testing.assert_allclose(result.fitted_y, result.baseline + result.components.sum(axis=0))
    assert all(v is not None and 0 < v < .5 for v in result.center_standard_errors_cm1)
    assert all(value is not None and value > 0 for value in result.fwhm_standard_errors_cm1)
    assert all(value is not None and value > 0 for value in result.component_area_standard_errors)


@pytest.mark.parametrize(
    "bounds,degree,sensitivity",
    [(None, 1, False), ((1940.0, 2090.0), 1, True), (None, 2, True)],
)
def test_bounded_rounds_rescue_exhausted_fits_without_counting_continuations_as_starts(
    bounds, degree, sensitivity
):
    # At very low noise, the raw-difference noise estimate also sees the band
    # slope, so even the true fit fails the unchanged residual_std gate.
    record = native_record(noise_sigma=20.0)
    choice = ModelChoice("pseudo_voigt", 3)
    settings = CPABandSettings(starts=2, max_nfev=2, max_optimization_rounds=1)
    single = _fit_model(
        record.wavenumbers, record.intensities, choice, settings,
        bounds=bounds, degree=degree, sensitivity=sensitivity,
    )
    assert not single.success
    assert "optimizer_not_converged" in single.flags
    assert single.optimization_rounds == 1
    assert single.optimization_termination == "round_limit"

    retried = _fit_model(
        record.wavenumbers, record.intensities, choice,
        replace(settings, max_optimization_rounds=10),
        bounds=bounds, degree=degree, sensitivity=sensitivity,
    )
    assert retried.eligible
    assert retried.optimization_termination == "eligible"
    assert 1 < retried.optimization_rounds <= 10
    assert 2 <= retried.near_best_starts <= retried.successful_starts <= (
        settings.starts * retried.optimization_rounds
    )
    np.testing.assert_allclose(retried.centers_cm1, [1978., 2011., 2040.], atol=.5)
    assert retried.rmse_counts < single.rmse_counts


def test_bounded_rounds_stop_without_making_an_unsupported_model_eligible():
    record = native_record()
    settings = CPABandSettings(starts=2, max_nfev=100, max_optimization_rounds=3)
    result = _fit_model(
        record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 1), settings,
    )
    assert result.success
    assert not result.eligible
    assert "residual_std" in result.flags
    assert "residual_lag1_autocorrelation" in result.flags
    assert result.optimization_rounds == settings.max_optimization_rounds
    assert result.optimization_termination == "round_limit"


def test_model_comparison_keeps_native_input_and_requires_sensitivity():
    record = native_record()
    original_x, original_y = record.wavenumbers.copy(), record.intensities.copy()
    result = compare_cpa_band(record, CPABandSettings(starts=2, asymmetric_starts=2,
                                                     check_sensitivity=False, max_nfev=300))
    assert result.status != "preferred"
    assert result.preferred_model is None
    assert [(f.choice.family, f.choice.component_count) for f in result.fits] == [
        ("pseudo_voigt", 1),
        ("asymmetric_pseudo_voigt", 1),
        ("pseudo_voigt", 2),
        ("asymmetric_pseudo_voigt", 2),
        ("pseudo_voigt", 3),
    ]
    assert {f.n_parameters for f in result.fits} == {7, 8, 11, 13, 15}
    assert len({f.n_points for f in result.fits}) == 1
    assert len(result.input_sha256) == 64
    np.testing.assert_array_equal(original_x, record.wavenumbers)
    np.testing.assert_array_equal(original_y, record.intensities)


@pytest.mark.parametrize("change", ["compound", "window", "nonfinite", "descending", "voltage"])
def test_rejects_unsuitable_native_input(change):
    record = native_record()
    if change == "compound":
        record = replace(record, filepath="Au/OTHER/SPOTA1/spectrum.asc", metadata={})
    elif change == "window":
        record = replace(record, wavenumbers=record.wavenumbers[80:], intensities=record.intensities[80:])
    elif change == "nonfinite":
        record.intensities[10] = np.nan
    elif change == "descending":
        record = replace(record, wavenumbers=record.wavenumbers[::-1], intensities=record.intensities[::-1])
    else:
        record = replace(record, voltage=np.nan)
    with pytest.raises(ValueError):
        compare_cpa_band(record)


def test_cancel_reaches_optimizer_without_changing_input():
    record = native_record()
    original = record.intensities.copy()
    calls = 0

    def cancel_check():
        nonlocal calls
        calls += 1
        if calls == 7:
            raise CancelledError

    with pytest.raises(CancelledError):
        compare_cpa_band(record, cancel_check=cancel_check)
    assert calls == 7
    np.testing.assert_array_equal(original, record.intensities)


def test_complete_cohort_is_validated_before_fitting_or_output(tmp_path, monkeypatch):
    record = native_record()
    invalid = replace(record, filepath="Au/OTHER/spectrum.asc", metadata={})

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Invalid cohort reached fitting")

    monkeypatch.setattr("sers_core.cpa_band.compare_cpa_band", unexpected_fit)
    with pytest.raises(ValueError):
        run_cpa_band_analysis([record, invalid], tmp_path / "result")
    assert not (tmp_path / "result").exists()
    with pytest.raises(ValueError, match="unique"):
        run_cpa_band_analysis([record, record], tmp_path / "result")


def test_better_scoring_unstable_model_prevents_automatic_preference(monkeypatch):
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 3),
                          CPABandSettings(starts=2))

    def controlled_fit(raw_x, raw_y, choice, settings, **kwargs):
        unstable = choice == ModelChoice("asymmetric_pseudo_voigt", 2)
        stable = choice == ModelChoice("pseudo_voigt", 3)
        score = 100. if unstable else (120. if stable else 200.)
        return replace(template, choice=choice, aicc=score, bic=score,
                       flags=("multiple_start_instability",) if unstable else (), success=True)

    monkeypatch.setattr("sers_core.cpa_band._fit_model", controlled_fit)
    result = compare_cpa_band(record)
    assert result.status == "review_required"
    assert result.preferred_model is None


def test_component_count_is_not_selected_when_extra_component_support_is_marginal(monkeypatch):
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 3),
                          CPABandSettings(starts=2))
    scores = {
        ("pseudo_voigt", 1): 120.0,
        ("asymmetric_pseudo_voigt", 1): 121.0,
        ("pseudo_voigt", 2): 100.0,
        ("asymmetric_pseudo_voigt", 2): 100.5,
        ("pseudo_voigt", 3): 99.2,
    }

    def controlled_fit(raw_x, raw_y, choice, settings, **kwargs):
        score = scores[(choice.family, choice.component_count)]
        return replace(template, choice=choice, aicc=score, bic=score, flags=(), success=True)

    monkeypatch.setattr("sers_core.cpa_band._fit_model", controlled_fit)
    result = compare_cpa_band(record)

    assert result.status == "ambiguous"
    assert result.preferred_component_count is None
    assert result.preferred_model is None


def test_clear_stable_improvement_supports_two_components(monkeypatch):
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
                          CPABandSettings(starts=2))
    scores = {
        ("pseudo_voigt", 1): 125.0,
        ("asymmetric_pseudo_voigt", 1): 124.0,
        ("pseudo_voigt", 2): 80.0,
        ("asymmetric_pseudo_voigt", 2): 86.0,
        ("pseudo_voigt", 3): 112.0,
    }

    def controlled_fit(raw_x, raw_y, choice, settings, **kwargs):
        score = scores[(choice.family, choice.component_count)]
        return replace(template, choice=choice, aicc=score, bic=score, flags=(), success=True)

    monkeypatch.setattr("sers_core.cpa_band._fit_model", controlled_fit)
    result = compare_cpa_band(record)

    assert result.status == "preferred"
    assert result.preferred_component_count == 2
    assert result.preferred_model == "pseudo_voigt/2"


def _tracking_result(voltage, template, centers, heights, *, flags=()):
    fit = replace(
        template,
        choice=ModelChoice("pseudo_voigt", 2),
        centers_cm1=tuple(centers),
        heights_counts=tuple(heights),
        flags=tuple(flags),
        center_standard_errors_cm1=(0.2, 0.2),
        center_start_spans_cm1=(0.1, 0.1),
    )
    sensitivity = replace(fit, centers_cm1=tuple(value + 0.1 for value in centers))
    return CPABandResult(
        filepath=f"Au/CPA/SPOTA1/{voltage:+.1f}V.asc",
        metal="Au",
        spot="SPOTA1",
        voltage=voltage,
        settings=CPABandSettings(starts=2, asymmetric_starts=2),
        input_sha256="a" * 64,
        fits=(fit,),
        sensitivity_fits=(sensitivity,),
        center_drifts_cm1={fit.key: (0.1, 0.1)},
        status="preferred",
        preferred_model=fit.key,
        notes=(),
        preferred_component_count=2,
    )


def test_post_fit_identity_tracks_centers_not_redistributed_intensity():
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
                          CPABandSettings(starts=2))
    results = [
        _tracking_result(-0.2, template, (1983.0, 2029.0), (1500.0, 150.0)),
        _tracking_result(0.0, template, (1984.0, 2028.0), (800.0, 800.0)),
        _tracking_result(0.2, template, (1985.0, 2027.0), (150.0, 1500.0)),
    ]

    cpa_band._assign_component_identities(results)

    assert [result.fits[0].component_labels for result in results] == [
        ("branch-1", "branch-2"),
        ("branch-1", "branch-2"),
        ("branch-1", "branch-2"),
    ]
    assert all(result.fits[0].component_identity_status == "tracked_post_fit" for result in results)


@pytest.mark.parametrize(
    ("half_separation_cm1", "expected_status", "expected_labels"),
    [
        (1.0, "ambiguous_post_fit", ()),
        (1.1, "tracked_post_fit", ("branch-1", "branch-2")),
    ],
)
def test_post_fit_identity_assignment_threshold(
    half_separation_cm1, expected_status, expected_labels
):
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
                          CPABandSettings(starts=2))
    reference = _tracking_result(-0.1, template, (1980.0, 2020.0), (700.0, 900.0))
    candidate = _tracking_result(
        0.1,
        template,
        (2000.0 - half_separation_cm1, 2000.0 + half_separation_cm1),
        (900.0, 700.0),
    )

    cpa_band._assign_component_identities([reference, candidate])

    assert candidate.fits[0].component_identity_status == expected_status
    assert candidate.fits[0].component_labels == expected_labels


def test_post_fit_identity_withholds_labels_for_unsupported_decomposition():
    record = native_record()
    template = _fit_model(record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
                          CPABandSettings(starts=2))
    supported = _tracking_result(-0.1, template, (1984.0, 2028.0), (900.0, 700.0))
    unsupported = _tracking_result(
        0.1,
        template,
        (2000.0, 2003.0),
        (900.0, 700.0),
        flags=("components_not_separated",),
    )

    cpa_band._assign_component_identities([supported, unsupported])

    assert supported.fits[0].component_identity_status == "tracked_post_fit"
    assert unsupported.fits[0].component_identity_status == "not_identifiable"
    assert unsupported.fits[0].component_labels == ()


def test_residual_scatter_alone_prevents_model_preference(monkeypatch):
    record = native_record()
    monkeypatch.setattr("sers_core.cpa_band.standardized_residual_diagnostics",
                        lambda *args: ResidualDiagnostics(0., 2.1, 0., 5., 0, ("residual_std",)))
    result = compare_cpa_band(record, CPABandSettings(starts=2, asymmetric_starts=2))
    assert all("residual_std" in fit.flags and not fit.eligible for fit in result.fits)
    assert result.status == "review_required"
    assert result.preferred_model is None


def test_ocv_progress_preserves_unapplied_voltage_identity(tmp_path, monkeypatch):
    record = native_record()
    record = replace(record, metadata={**record.metadata, "is_voltage_applied": False})
    progress = []
    sentinel = object()
    monkeypatch.setattr("sers_core.cpa_band.compare_cpa_band", lambda *args, **kwargs: sentinel)

    def save_report(results, directory, **kwargs):
        assert results == [sentinel]
        return directory / "index.html"

    monkeypatch.setattr("sers_core.cpa_band_reporting.save_cpa_band_report", save_report)
    monkeypatch.setattr("sers_core.cpa_band._assign_component_identities", lambda results: None)
    run_cpa_band_analysis([record], tmp_path, progress_callback=progress.append)
    assert progress == ["CPA 2000 cm⁻¹: 1/1 · SPOTA1 · OCV"]


def test_generic_band_compares_selected_pool_beyond_three_without_cpa_identity(monkeypatch):
    record = native_record()
    record = replace(record, filepath="Ag/unrelated/SPOTA1/sample.asc", metadata={})
    template = _fit_model(
        record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 3),
        CPABandSettings(starts=2),
    )

    def controlled_fit(raw_x, raw_y, choice, settings, **kwargs):
        count = choice.component_count
        score = 100.0 + 20.0 * abs(count - 4) + (5.0 if choice.family == "pseudo_voigt" else 0.0)
        return replace(
            template, choice=choice, centers_cm1=tuple(np.linspace(1960, 2040, count)),
            baseline_degree=kwargs.get("degree", 1),
            aicc=score, bic=score, flags=(), success=True,
        )

    monkeypatch.setattr(cpa_band, "_fit_model", controlled_fit)
    result = cpa_band.compare_voltage_independent_band(record, CPABandSettings(), 4)
    assert result.preferred_model == "asymmetric_pseudo_voigt/4"
    assert result.preferred_component_count == 4
    assert {fit.key for fit in result.fits} == {
        f"{family}/{count}" for count in range(1, 5)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    }
    assert all(
        {fit.baseline_degree for fit in result.sensitivity_fits if fit.key == primary.key} == {1, 2}
        for primary in result.fits
    )
    with pytest.raises(ValueError, match="CPA dataset"):
        compare_cpa_band(record)


def test_assignment_matches_exhaustive_runner_up_for_small_case_and_handles_large_pool():
    from itertools import permutations

    previous = np.array([1981.0, 2001.0, 2027.0, 2040.0])
    current = np.array([2026.0, 1983.0, 2041.0, 2000.0])
    reference = sorted(
        (float(np.sqrt(np.mean((previous - current[list(order)]) ** 2))), order)
        for order in permutations(range(4))
    )
    assignment, best, runner_up = cpa_band._component_assignment(previous, current)
    assert tuple(assignment) == reference[0][1]
    assert best == pytest.approx(reference[0][0])
    assert runner_up == pytest.approx(reference[1][0])
    previous = np.arange(16, dtype=float) * 8.0
    assignment, best, runner_up = cpa_band._component_assignment(previous, previous[::-1] + .25)
    np.testing.assert_array_equal(assignment, np.arange(16)[::-1])
    assert best == pytest.approx(.25)
    assert runner_up > best


@pytest.mark.parametrize("gap", ["count", "ambiguous", "missing_model", "replicate", "missing_record"])
def test_component_branches_never_join_across_count_or_missing_evidence(gap):
    record = native_record()
    template = _fit_model(
        record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
        CPABandSettings(starts=2),
    )
    first = _tracking_result(-.2, template, (1983., 2029.), (100., 100.))
    middle = _tracking_result(0., template, (1984., 2028.), (100., 100.))
    last = _tracking_result(.2, template, (1985., 2027.), (100., 100.))
    results = [first, middle, last]
    sources = [
        replace(record, filepath=item.filepath, voltage=item.voltage)
        for item in results
    ]
    if gap == "count":
        middle.preferred_component_count = 3
    elif gap == "ambiguous":
        middle.preferred_component_count = None
        middle.status = "ambiguous"
    elif gap == "missing_model":
        middle.fits = ()
    elif gap == "replicate":
        replicate = replace(middle, filepath=middle.filepath + ".replicate", fits=(replace(middle.fits[0]),))
        results.append(replicate)
        sources.append(replace(record, filepath=replicate.filepath, voltage=replicate.voltage))
    else:
        results.remove(middle)
    cpa_band._assign_component_identities(results, source_records=sources)
    assert first.fits[0].component_labels == ("branch-1", "branch-2")
    assert last.fits[0].component_labels == ("segment-2-branch-1", "segment-2-branch-2")
    if middle.fits:
        assert middle.fits[0].component_labels == ()


def test_unknown_voltage_spectra_remain_untracked_instead_of_ordering_nan():
    record = native_record()
    template = _fit_model(
        record.wavenumbers, record.intensities, ModelChoice("pseudo_voigt", 2),
        CPABandSettings(starts=2),
    )
    known = _tracking_result(0., template, (1983., 2029.), (100., 100.))
    unknown = _tracking_result(float("nan"), template, (1984., 2028.), (100., 100.))
    cpa_band._assign_component_identities([known, unknown])
    assert all(item.fits[0].component_labels == () for item in (known, unknown))
    assert all(item.fits[0].component_identity_status == "missing_voltage" for item in (known, unknown))


@pytest.mark.parametrize("points", [59, 60])
def test_generic_native_band_point_boundary_preserves_nonconverged_unknown_voltage(points):
    record = native_record()
    settings = CPABandSettings(
        starts=2, asymmetric_starts=2, max_nfev=2,
        max_optimization_rounds=1, check_sensitivity=False,
    )
    x = np.linspace(*settings.bounds_cm1, points)
    record = replace(
        record, filepath="generic/source.asc", metadata={}, voltage=float("nan"),
        wavenumbers=x, intensities=np.interp(x, record.wavenumbers, record.intensities),
    )
    if points == 59:
        with pytest.raises(ValueError, match="60"):
            cpa_band.compare_voltage_independent_band(record, settings, 1)
    else:
        result = cpa_band.compare_voltage_independent_band(record, settings, 1)
        assert np.isnan(result.voltage)
        assert result.status == "failed"
        assert all(not fit.success and "optimizer_not_converged" in fit.flags for fit in result.fits)
        np.testing.assert_array_equal(result.fits[0].raw_y, record.intensities)
