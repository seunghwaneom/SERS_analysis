from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from sers_core import cpa_band, pipeline
from sers_core.candidate_discovery import record_content_digests
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    validate_acquisition_profile,
)
from sers_core.fitters import build_region_assessment_scope
from sers_core.types import (
    BaselineSpec,
    CandidateSet,
    ComponentRecommendation,
    ModelAssessment,
    PeakCandidate,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


def _case(*, bounds=(1930.0, 2100.0), pool=4, count=3, short_record=False):
    base = built_in_acquisition_profile()
    profile = validate_acquisition_profile(replace(
        base,
        region_search=replace(base.region_search, search_range_cm1=(1900.0, 2350.0)),
        discovery=replace(
            base.discovery,
            baseline=BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=25.0,
                provider="project_endpoint", provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
            challengers=replace(base.discovery.challengers, enabled=False, methods=()),
        ),
    ))
    config = AnalysisConfig(
        base_dir="C:/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        spectrum_normalization="none", despike_enabled=False, verbose=False,
    )
    records = []
    center = sum(bounds) / 2
    for index in range(count):
        x = np.linspace(bounds[0] - 25, bounds[1] + 25, 251)
        if short_record and index == count - 1:
            x = np.linspace(*bounds, 59)
        y = 600 + .2 * (x - center) + 100 * np.exp(-.5 * ((x - center - index * .02) / 14) ** 2)
        y += np.random.default_rng(index).normal(0, 2.0, x.size)
        records.append(SpectralRecord(
            f"C:/synthetic/Ag/generic/SPOTA1/{index}.asc", None, index * .1,
            index, "SPOTA1", "A", x, y, {"metal_group_path": "Ag"},
        ))
    candidates = tuple(
        PeakCandidate(f"peak-{index}", float(value), 100.0, 20.0, count, count, 1.0, ())
        for index, value in enumerate(np.linspace(center - 30, center + 30, pool))
    )
    region = SelectedRegion("band", bounds, tuple(item.candidate_id for item in candidates), "manual", "selected band")
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=profile,
        candidates=CandidateSet(
            (1900.0, 2350.0), candidates, profile.discovery,
            tuple(item.filepath for item in records), record_digests=record_content_digests(records),
        ),
        selected_regions=(region,),
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    )
    return records, config, selected


def _assessor(inputs, region, profile, **kwargs):
    digest = build_region_assessment_scope(
        region, inputs, profile, kwargs["records_by_id"],
        random_seed=kwargs["random_seed"], fit_attempts=kwargs["fit_attempts"],
        fit_tolerance=kwargs["fit_tolerance"], fit_maxfev=kwargs["fit_maxfev"],
    )[2]
    return ComponentRecommendation(
        region.region_id, "no_eligible_model", None,
        tuple(ModelAssessment(
            choice, len(inputs.record_ids), 100, 10, None, None, None, None, None,
            False, ("component_width_outside_limits", "possible_saturation"), (),
            fit_status="fit_failed",
        ) for choice in cpa_band.voltage_independent_models(len(region.candidate_ids))),
        "Global decomposition rejected.", assessment_input_sha256=digest,
    )


def _failed_fit(raw_x, raw_y, choice, settings, *, bounds=None, degree=1, **kwargs):
    bounds = bounds or settings.bounds_cm1
    mask = (raw_x >= bounds[0]) & (raw_x <= bounds[1])
    x, y = raw_x[mask], raw_y[mask]
    count = choice.component_count
    block = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
    return cpa_band.BandModelFit(
        choice=choice, bounds_cm1=bounds, baseline_degree=degree, success=False,
        flags=("optimizer_not_converged",), n_points=x.size,
        n_parameters=count * block + degree + 2, successful_starts=0, near_best_starts=0,
        rmse_counts=float(np.std(y)), aicc=100.0, bic=100.0, residual_lag1=None,
        noise_sigma_counts=2.0, jacobian_condition=float("inf"),
        centers_cm1=tuple(np.linspace(1960, 2040, count)), fwhm_cm1=(20.0,) * count,
        heights_counts=(1.0,) * count, center_standard_errors_cm1=(None,) * count,
        center_start_spans_cm1=(float("inf"),) * count, component_areas=(1.0,) * count,
        band_area=float(count), band_centroid_cm1=2000.0,
        parameters=np.zeros((count, block)), baseline_coefficients=np.zeros(degree + 1),
        x=x, raw_y=y, baseline=np.zeros_like(y), components=np.zeros((count, x.size)),
        fitted_y=np.zeros_like(y), optimization_rounds=3, optimization_termination="round_limit",
    )


@pytest.fixture
def controlled_fits(monkeypatch):
    monkeypatch.setattr(pipeline, "assess_region_models", _assessor)
    monkeypatch.setattr(cpa_band, "_fit_model", _failed_fit)


@pytest.mark.parametrize("assessment_only", [False, True])
def test_public_failed_global_assessment_retains_all_raw_spectra_and_selected_counts(controlled_fits, assessment_only):
    records, config, selected = _case(count=35, short_record=True)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=assessment_only)
    assert result.plan is None and not result.region_results
    assert result.draft.recommendations[0].status == "no_eligible_model"
    fallback, = result.voltage_independent_results
    assert len(fallback.records) == 34
    assert fallback.record_errors[0][0] == records[-1].filepath
    assert "60" in fallback.record_errors[0][1]
    assert fallback.global_assessment_input_sha256 == result.draft.recommendations[0].assessment_input_sha256
    assert fallback.global_rejection_reasons == ("component_width_outside_limits", "possible_saturation")
    for raw, working, independent in zip(records, result.records, fallback.records):
        assert independent.status == "failed"
        assert independent.preferred_model is None
        assert independent.fits[-1].key == "asymmetric_pseudo_voigt/4"
        assert all("possible_saturation" not in fit.flags for fit in independent.fits)
        for fit in independent.fits:
            mask = (raw.wavenumbers >= fit.bounds_cm1[0]) & (raw.wavenumbers <= fit.bounds_cm1[1])
            np.testing.assert_array_equal(fit.raw_y, working.intensities[mask])
            assert not fit.component_labels or fit.component_identity_status == "effective_envelope"


@pytest.mark.parametrize("assessment_only", [False, True])
def test_current_rejected_cache_generates_fallback_without_repeating_global_fits(controlled_fits, monkeypatch, assessment_only):
    records, config, selected = _case(pool=1)
    first = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)

    def unexpected_global(*args, **kwargs):
        raise AssertionError("Current global assessment must not be refitted")

    monkeypatch.setattr(pipeline, "assess_region_models", unexpected_global)
    cached = pipeline.run_analysis_on_records(records, config, first.draft, assessment_only=assessment_only)
    assert cached.draft == first.draft
    assert cached.voltage_independent_results[0].global_assessment_input_sha256 == first.voltage_independent_results[0].global_assessment_input_sha256
    assert tuple(item.filepath for item in cached.voltage_independent_results[0].records) == tuple(item.filepath for item in records)


def test_stale_cached_global_scope_does_not_receive_independent_results(controlled_fits):
    records, config, selected = _case(pool=1)
    first = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    stale = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=first.draft.acquisition_profile,
        candidates=first.draft.candidates, selected_regions=first.draft.selected_regions,
        recommendations=(replace(first.draft.recommendations[0], assessment_input_sha256="f" * 64),),
        preprocessing_provenance=first.draft.preprocessing_provenance,
    )
    result = pipeline.run_analysis_on_records(records, config, stale)
    assert result.draft.lifecycle == "regions_selected"
    assert not result.voltage_independent_results


@pytest.mark.parametrize("bounds", [(2190.0, 2300.0), (1950.0, 2100.0), (1930.0, 2050.0), (1899.0, 2100.0), (1930.0, 2121.0)])
def test_rejected_global_outside_native_band_domain_has_no_fallback(controlled_fits, monkeypatch, bounds):
    records, config, selected = _case(bounds=bounds, pool=1)

    def unexpected_independent(*args, **kwargs):
        raise AssertionError("Non-target region must not use independent fallback")

    monkeypatch.setattr(pipeline, "compare_voltage_independent_band", unexpected_independent)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert result.draft.recommendations[0].status == "no_eligible_model"
    assert not result.voltage_independent_results


def test_passing_or_blocked_global_assessment_has_no_fallback(controlled_fits, monkeypatch):
    records, config, selected = _case(pool=1)

    def assess(inputs, region, profile, **kwargs):
        rejected = _assessor(inputs, region, profile, **kwargs)
        return replace(
            rejected, status="recommended", recommendation=rejected.assessments[0].choice,
            assessments=tuple(replace(item, eligible=True, fit_status="fit_success", rejection_reasons=()) for item in rejected.assessments),
        )

    monkeypatch.setattr(pipeline, "assess_region_models", assess)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert result.draft.recommendations[0].status == "recommended"
    assert not result.voltage_independent_results

    def blocked(inputs, region, profile, **kwargs):
        return ComponentRecommendation(region.region_id, "no_eligible_model", None, (), "blocked", "unsupported_selection")

    monkeypatch.setattr(pipeline, "assess_region_models", blocked)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert not result.voltage_independent_results


@pytest.mark.parametrize("error", [CancelledError, RuntimeError, ValueError])
def test_independent_optimizer_cancellation_and_programming_errors_propagate(controlled_fits, monkeypatch, error):
    records, config, selected = _case(pool=1)

    def interrupted(*args, **kwargs):
        raise error("stop independent optimization")

    monkeypatch.setattr(cpa_band, "_fit_model", interrupted)
    with pytest.raises(error, match="stop independent optimization"):
        pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)


@pytest.mark.parametrize("tamper", ["dropped", "duplicate_error", "reorder", "hash", "metadata", "raw"])
def test_independent_result_rejects_incomplete_or_changed_source_ledger(controlled_fits, tamper):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    fallback, = result.voltage_independent_results
    with pytest.raises(ValueError):
        if tamper == "dropped":
            fallback = replace(fallback, records=fallback.records[:-1])
        elif tamper == "duplicate_error":
            fallback = replace(fallback, record_errors=((records[0].filepath, "also rejected"),))
        elif tamper == "reorder":
            fallback = replace(fallback, records=fallback.records[::-1])
        elif tamper == "hash":
            fallback = replace(fallback, global_assessment_input_sha256="e" * 64)
        elif tamper == "metadata":
            fallback = replace(fallback, records=(replace(fallback.records[0], voltage=100.0), *fallback.records[1:]))
        else:
            altered = replace(records[0], intensities=records[0].intensities + 1)
            replace(result, raw_records=(altered, *records[1:]))
            return
        replace(result, voltage_independent_results=(fallback,))


def test_independent_branch_validation_requires_assessed_mode_and_selected_region_order(controlled_fits):
    records, config, selected = _case(pool=1)
    second = replace(selected.selected_regions[0], region_id="second-band")
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=selected.acquisition_profile,
        candidates=selected.candidates, selected_regions=(*selected.selected_regions, second),
        preprocessing_provenance=selected.preprocessing_provenance,
    )
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert tuple(item.region.region_id for item in result.voltage_independent_results) == ("band", "second-band")
    with pytest.raises(ValueError, match="order"):
        replace(result, voltage_independent_results=result.voltage_independent_results[::-1])
    with pytest.raises(ValueError, match="assessed"):
        replace(result, draft=selected)


def test_cancellation_at_independent_progress_boundary_does_not_fit_or_return_partial_results(controlled_fits, monkeypatch):
    records, config, selected = _case(pool=1)
    stopped = False

    def progress(stage, completed, total):
        nonlocal stopped
        if stage == "voltage_independent":
            stopped = True

    def cancel_check():
        if stopped:
            raise CancelledError("cancel fallback")

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("Cancellation must be checked before starting an independent record")

    monkeypatch.setattr(pipeline, "compare_voltage_independent_band", unexpected_fit)
    with pytest.raises(CancelledError, match="cancel fallback"):
        pipeline.run_analysis_on_records(
            records, config, selected, assessment_only=True,
            progress_callback=progress, cancel_check=cancel_check,
        )


def test_independent_finalization_preserves_diagnostic_uncertainty_and_global_rejection(controlled_fits, monkeypatch):
    records, config, selected = _case(pool=2, short_record=True)
    assessed = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    fallback, = assessed.voltage_independent_results
    fallback.records[0].status = "review_required"
    fallback.records[0].notes = ("Independent diagnostic only; count remains unsupported.",)

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("Finalization must reuse native fits without optimization")

    monkeypatch.setattr(pipeline, "assess_region_models", unexpected_fit)
    monkeypatch.setattr(pipeline, "compare_voltage_independent_band", unexpected_fit)
    monkeypatch.setattr(cpa_band, "_fit_model", unexpected_fit)
    final = pipeline.finalize_voltage_independent_analysis(assessed)

    assert final.voltage_independent_finalized
    assert not assessed.voltage_independent_finalized
    assert final.draft is assessed.draft
    assert final.plan is None and final.region_results == ()
    assert all(not assessment.eligible for assessment in final.draft.recommendations[0].assessments)
    assert final.draft.recommendations[0].recommendation is None
    with pytest.raises(ValueError):
        pipeline.resolve_analysis_plan(final.draft)
    independent, = final.voltage_independent_results
    assert independent.global_rejection_reasons == ("component_width_outside_limits", "possible_saturation")
    assert independent.record_errors == fallback.record_errors
    assert independent.records[0].status == "review_required"
    assert independent.records[0].preferred_component_count is None
    assert independent.records[0].notes == fallback.records[0].notes
    for raw, working, record in zip(records, final.records, independent.records):
        for fit in record.fits:
            assert fit.center_standard_errors_cm1 == (None,) * fit.choice.component_count
            assert fit.center_start_spans_cm1 == (float("inf"),) * fit.choice.component_count
            assert not fit.eligible
            mask = (raw.wavenumbers >= fit.bounds_cm1[0]) & (raw.wavenumbers <= fit.bounds_cm1[1])
            np.testing.assert_array_equal(fit.raw_y, working.intensities[mask])


@pytest.mark.parametrize("mode", ["missing", "unassessed", "resolved", "error_only"])
def test_finalizer_rejects_missing_fits_and_invalid_global_modes(controlled_fits, mode):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    if mode == "missing":
        result.voltage_independent_results = ()
    elif mode == "unassessed":
        result.draft = selected
    elif mode == "resolved":
        # AnalysisResult is mutable: a caller must not be able to force a
        # resolved-global mode onto retained independent results.
        result.plan = result.draft
    else:
        fallback, = result.voltage_independent_results
        result.voltage_independent_results = (replace(
            fallback, records=(),
            record_errors=tuple((raw.filepath, "Native input unavailable.") for raw in records),
        ),)
    with pytest.raises(ValueError):
        pipeline.finalize_voltage_independent_analysis(result)


def test_finalizer_rejects_untyped_results_and_non_boolean_final_state(controlled_fits):
    with pytest.raises(TypeError, match="AnalysisResult"):
        pipeline.finalize_voltage_independent_analysis(object())
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    with pytest.raises(TypeError, match="boolean"):
        replace(result, voltage_independent_finalized="final")


@pytest.mark.parametrize("change", ["native", "acquisition", "draft_hash", "rejection"])
def test_finalization_rechecks_mutable_inputs_against_retained_evidence(controlled_fits, change):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    if change == "native":
        result.raw_records[0].intensities[0] += 1
    elif change == "acquisition":
        result.raw_records[0].metadata["is_voltage_applied"] = False
    elif change == "draft_hash":
        result.draft = replace(result.draft, content_sha256="f" * 64)
    else:
        fallback, = result.voltage_independent_results
        result.voltage_independent_results = (replace(fallback, global_rejection_reasons=()),)
    with pytest.raises(ValueError):
        pipeline.finalize_voltage_independent_analysis(result)


def test_cached_reassessment_does_not_inherit_independent_final_status(controlled_fits):
    records, config, selected = _case(pool=1)
    first = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    final = pipeline.finalize_voltage_independent_analysis(first)
    cached = pipeline.run_analysis_on_records(records, config, final.draft, assessment_only=True)
    assert not cached.voltage_independent_finalized
    assert cached.draft == final.draft
    changed = [replace(raw, intensities=raw.intensities + 1) for raw in records]
    with pytest.raises(ValueError, match="candidate evidence"):
        pipeline.run_analysis_on_records(changed, config, final.draft, assessment_only=True)
    fresh_selection = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=selected.acquisition_profile,
        candidates=replace(selected.candidates, record_digests=record_content_digests(changed)),
        selected_regions=selected.selected_regions,
        preprocessing_provenance=selected.preprocessing_provenance,
    )
    refreshed = pipeline.run_analysis_on_records(changed, config, fresh_selection, assessment_only=True)
    assert not refreshed.voltage_independent_finalized
    assert refreshed.voltage_independent_results[0].records[0].input_sha256 != final.voltage_independent_results[0].records[0].input_sha256


@pytest.mark.parametrize("normalization", ["none", "minmax", "background_match"])
@pytest.mark.parametrize("enabled", [False, True])
def test_fallback_consumes_single_configured_full_range_preprocessing(controlled_fits, normalization, enabled):
    records, config, selected = _case(pool=1)
    for record in records:
        record.intensities[60] += 800.0
        record.intensities[190] -= 800.0
    originals = [record.intensities.copy() for record in records]
    config = replace(config, despike_enabled=enabled, endpoint_leveling_enabled=enabled,
                     spectrum_normalization=normalization)
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=config.acquisition_profile,
        candidates=replace(selected.candidates, record_digests=record_content_digests(records)),
        selected_regions=selected.selected_regions,
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    )
    expected = pipeline._prepare_staged_working_records(
        records, config, config.acquisition_profile, cancel_check=None,
    )
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    for raw, original, working, prepared, fitted in zip(
        records, originals, result.records, expected, result.voltage_independent_results[0].records,
    ):
        np.testing.assert_array_equal(raw.intensities, original)
        np.testing.assert_array_equal(working.intensities, prepared.intensities)
        assert set(working.metadata["despike"]["corrected_indices"]) == ({60, 190} if enabled else set())
        assert fitted.input_sha256 == cpa_band.native_band_input_sha256(prepared.wavenumbers, prepared.intensities)
        for fit in (*fitted.fits, *fitted.sensitivity_fits):
            mask = (prepared.wavenumbers >= fit.bounds_cm1[0]) & (prepared.wavenumbers <= fit.bounds_cm1[1])
            np.testing.assert_array_equal(fit.raw_y, prepared.intensities[mask])


@pytest.mark.parametrize("tamper", ["working", "audit", "fit", "sensitivity", "coherent"])
def test_fallback_rejects_changed_retained_preprocessing_and_fit_arrays(controlled_fits, tamper):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    altered = result
    working = altered.records[0]
    fitted = altered.voltage_independent_results[0].records[0]
    if tamper in {"working", "coherent"}:
        working.intensities += 3.0
    if tamper == "audit":
        working.metadata["endpoint_leveling"]["slope_intensity_per_cm1"] += 0.1
    if tamper == "fit":
        fitted.fits[0].raw_y += 2.0
    if tamper == "sensitivity":
        fitted.sensitivity_fits[0].raw_y += 2.0
    if tamper == "coherent":
        fitted.input_sha256 = cpa_band.native_band_input_sha256(working.wavenumbers, working.intensities)
        for fit in (*fitted.fits, *fitted.sensitivity_fits):
            fit.raw_y += 3.0
    with pytest.raises(ValueError, match="Independent"):
        replace(altered)


def test_standalone_cpa_action_still_fits_supplied_raw_counts(controlled_fits):
    records, config, selected = _case(pool=1, count=1)
    raw = replace(records[0], metadata={**records[0].metadata, "compound": "CPA"})
    comparison = cpa_band.compare_cpa_band(raw, cpa_band.CPABandSettings(bounds_cm1=selected.selected_regions[0].bounds_cm1))
    assert comparison.input_sha256 == cpa_band.native_band_input_sha256(raw.wavenumbers, raw.intensities)
    for fit in (*comparison.fits, *comparison.sensitivity_fits):
        mask = (raw.wavenumbers >= fit.bounds_cm1[0]) & (raw.wavenumbers <= fit.bounds_cm1[1])
        np.testing.assert_array_equal(fit.raw_y, raw.intensities[mask])
