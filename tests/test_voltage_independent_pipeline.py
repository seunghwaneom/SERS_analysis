from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from sers_core import cpa_band, pipeline
from sers_core.candidate_discovery import record_content_digests
from sers_core.config import (
    AnalysisConfig, acquisition_profile_sha256, build_analysis_plan_draft,
    built_in_acquisition_profile, validate_acquisition_profile,
)
from sers_core.fitters import build_region_assessment_scope
from sers_core.types import (
    BaselineSpec, CandidateSet, ComponentRecommendation, MatrixFitProvenance,
    ModelAssessment, PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping,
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
    _, matrices, digest = build_region_assessment_scope(
        region, inputs, profile, kwargs["records_by_id"],
        random_seed=kwargs["random_seed"], fit_attempts=kwargs["fit_attempts"],
        fit_tolerance=kwargs["fit_tolerance"], fit_maxfev=kwargs["fit_maxfev"],
    )
    return ComponentRecommendation(
        region.region_id, "fit_failed", None,
        tuple(ModelAssessment(
            choice, len(inputs.record_ids), 100, 10, None, None, None, None, None,
            False, (), (), fit_status="fit_failed",
            warning_codes=("component_width_outside_limits", "possible_saturation"),
            matrix_fit_provenance=tuple(MatrixFitProvenance(
                matrix.matrix_id, matrix.matrix_input_sha256, digest,
                f"{choice.family}_{choice.component_count}", "fit_failed", "fit_failed",
                tuple(row.identity for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate")),
                None, None, None, False,
            ) for matrix in matrices),
        ) for choice in cpa_band.voltage_independent_models(len(region.candidate_ids))),
        "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.", assessment_input_sha256=digest,
    )


@pytest.fixture
def controlled_fits(monkeypatch):
    monkeypatch.setattr(pipeline, "assess_region_models", _assessor)
    monkeypatch.setattr(cpa_band, "compare_voltage_independent_band", lambda *_a, **_k: pytest.fail("No new fallback fits"))


@pytest.mark.parametrize("assessment_only", [False, True])
def test_public_fit_failure_keeps_raw_records_and_offers_no_independent_fallback(controlled_fits, assessment_only):
    records, config, selected = _case(count=35, short_record=True)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=assessment_only)
    assert result.plan is None and result.region_results == ()
    assert result.draft.recommendations[0].status == "fit_failed"
    assert result.draft.recommendations[0].recommendation is None
    assert all(not item.eligible and item.fit_status == "fit_failed" and not item.rejection_reasons
               for item in result.draft.recommendations[0].assessments)
    assert result.raw_records == tuple(records)
    assert result.voltage_independent_results == ()
    assert not result.voltage_independent_finalized


@pytest.mark.parametrize("assessment_only", [False, True])
def test_cached_failed_assessment_never_produces_independent_fit(controlled_fits, monkeypatch, assessment_only):
    records, config, selected = _case(pool=1)
    first = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)

    def unexpected_global(*_args, **_kwargs):
        pytest.fail("A current assessment must not be rerun")

    monkeypatch.setattr(pipeline, "assess_region_models", unexpected_global)
    cached = pipeline.run_analysis_on_records(records, config, first.draft, assessment_only=assessment_only)
    assert cached.draft.recommendations == first.draft.recommendations
    assert cached.draft.selected_regions == first.draft.selected_regions
    assert cached.voltage_independent_results == ()


def test_stale_cached_global_scope_reselects_without_independent_results(controlled_fits):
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
    assert result.diagnostics["assessment_invalidation_reason"] == "assessment_input_mismatch"
    assert result.voltage_independent_results == ()


@pytest.mark.parametrize("bounds", [(2190.0, 2300.0), (1950.0, 2100.0), (1930.0, 2050.0), (1899.0, 2100.0), (1930.0, 2121.0)])
def test_failed_region_has_no_fallback_regardless_of_band_domain(controlled_fits, bounds):
    records, config, selected = _case(bounds=bounds, pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert result.draft.recommendations[0].status == "fit_failed"
    assert not result.voltage_independent_results


def test_fitted_and_blocked_assessments_have_no_independent_branch(controlled_fits, monkeypatch):
    records, config, selected = _case(pool=1)

    def assess(inputs, region, profile, **kwargs):
        failed = _assessor(inputs, region, profile, **kwargs)
        winner = failed.assessments[0].choice
        return replace(failed, status="recommended", recommendation=winner,
                       assessments=tuple(replace(item, eligible=True, fit_status="fit_success",
                                                 aicc=1.0 if item.choice == winner else 2.0)
                                         for item in failed.assessments))

    monkeypatch.setattr(pipeline, "assess_region_models", assess)
    fitted = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert fitted.draft.recommendations[0].status == "recommended"
    assert fitted.voltage_independent_results == ()

    def blocked(inputs, region, profile, **kwargs):
        del inputs, profile, kwargs
        return ComponentRecommendation(region.region_id, "fit_failed", None, (), "blocked", "unsupported_selection")

    monkeypatch.setattr(pipeline, "assess_region_models", blocked)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert result.draft.recommendations[0].assessment_operation == "unsupported_selection"
    assert result.voltage_independent_results == ()


@pytest.mark.parametrize("error", [CancelledError, RuntimeError, ValueError])
def test_retired_independent_optimizer_is_not_invoked(controlled_fits, monkeypatch, error):
    records, config, selected = _case(pool=1)

    def unexpected(*_args, **_kwargs):
        raise error("independent fitting is retired")

    assert not hasattr(pipeline, "compare_voltage_independent_band")
    monkeypatch.setattr(cpa_band, "compare_voltage_independent_band", unexpected)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert result.draft.recommendations[0].status == "fit_failed"
    assert result.voltage_independent_results == ()


@pytest.mark.parametrize("tamper", ["dropped", "duplicate_error", "reorder", "hash", "metadata", "raw"])
def test_failed_assessment_rejects_changed_source_or_hash(controlled_fits, tamper):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    if tamper == "dropped":
        changed = records[:-1]
    elif tamper == "duplicate_error":
        changed = [*records, records[0]]
    elif tamper == "reorder":
        changed = records[::-1]
    elif tamper == "hash":
        changed_plan = replace(result.draft, content_sha256="e" * 64)
        with pytest.raises(ValueError, match="content_sha256"):
            pipeline.run_analysis_on_records(records, config, changed_plan)
        return
    elif tamper == "metadata":
        changed = [replace(records[0], metadata={**records[0].metadata, "is_voltage_applied": False}), *records[1:]]
    else:
        changed = [replace(records[0], intensities=records[0].intensities + 1), *records[1:]]
    if tamper == "reorder":
        replay = pipeline.run_analysis_on_records(changed, config, result.draft)
        assert replay.draft.recommendations == result.draft.recommendations
        assert replay.voltage_independent_results == ()
    else:
        with pytest.raises(ValueError, match="record|candidate|content|filepath|unique"):
            pipeline.run_analysis_on_records(changed, config, result.draft)


def test_selected_region_order_and_hash_remain_bound(controlled_fits):
    records, config, selected = _case(pool=1)
    second = replace(selected.selected_regions[0], region_id="second-band")
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=selected.acquisition_profile,
        candidates=selected.candidates, selected_regions=(*selected.selected_regions, second),
        preprocessing_provenance=selected.preprocessing_provenance,
    )
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert tuple(item.region_id for item in result.draft.recommendations) == ("band", "second-band")
    assert not result.voltage_independent_results
    reordered = replace(result.draft, selected_regions=result.draft.selected_regions[::-1])
    with pytest.raises(ValueError, match="content_sha256"):
        pipeline.run_analysis_on_records(records, config, reordered)


def test_cancellation_at_assessment_progress_boundary_does_not_return_partial_results(controlled_fits):
    records, config, selected = _case(pool=1)
    completed = False

    def progress(stage, _completed, _total):
        nonlocal completed
        if stage == "prepare":
            completed = True

    def cancel_check():
        if completed:
            raise CancelledError("cancel assessment")

    with pytest.raises(CancelledError, match="cancel assessment"):
        pipeline.run_analysis_on_records(records, config, selected, assessment_only=True,
                                         progress_callback=progress, cancel_check=cancel_check)


def test_new_failed_analysis_cannot_finalize_independent_results(controlled_fits):
    records, config, selected = _case(pool=2, short_record=True)
    failed = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert failed.voltage_independent_results == ()
    with pytest.raises(ValueError, match="precomputed"):
        pipeline.finalize_voltage_independent_analysis(failed)
    assert failed.draft.recommendations[0].status == "fit_failed"
    assert failed.draft.recommendations[0].warning_codes == ()


@pytest.mark.parametrize("mode", ["missing", "unassessed", "resolved", "error_only"])
def test_finalizer_refuses_new_runs_without_archived_evidence(controlled_fits, mode):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    assert not result.voltage_independent_results
    if mode == "unassessed":
        result.draft = selected
    elif mode == "resolved":
        result.plan = result.draft
    elif mode == "error_only":
        result.voltage_independent_finalized = True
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
def test_cached_failed_assessment_rechecks_mutable_sources(controlled_fits, change):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    if change == "native":
        result.raw_records[0].intensities[0] += 1
    elif change == "acquisition":
        result.raw_records[0].metadata["is_voltage_applied"] = False
    elif change == "draft_hash":
        result.draft = replace(result.draft, content_sha256="f" * 64)
    else:
        result.draft = replace(result.draft, recommendations=(replace(result.draft.recommendations[0],
                            assessment_input_sha256="e" * 64),))
    with pytest.raises(ValueError, match="content|candidate|hash"):
        pipeline.run_analysis_on_records(records, config, result.draft)


def test_cached_reassessment_never_inherits_independent_final_state(controlled_fits):
    records, config, selected = _case(pool=1)
    first = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    cached = pipeline.run_analysis_on_records(records, config, first.draft, assessment_only=True)
    assert not cached.voltage_independent_finalized and not cached.voltage_independent_results
    changed = [replace(raw, intensities=raw.intensities + 1) for raw in records]
    with pytest.raises(ValueError, match="candidate evidence"):
        pipeline.run_analysis_on_records(changed, config, first.draft, assessment_only=True)
    fresh_selection = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=selected.acquisition_profile,
        candidates=replace(selected.candidates, record_digests=record_content_digests(changed)),
        selected_regions=selected.selected_regions,
        preprocessing_provenance=selected.preprocessing_provenance,
    )
    refreshed = pipeline.run_analysis_on_records(changed, config, fresh_selection, assessment_only=True)
    assert not refreshed.voltage_independent_finalized and not refreshed.voltage_independent_results
    assert refreshed.draft.content_sha256 != first.draft.content_sha256


@pytest.mark.parametrize("normalization", ["none", "minmax", "background_match"])
@pytest.mark.parametrize("enabled", [False, True])
def test_failed_fit_retains_one_configured_full_range_preprocessing(controlled_fits, normalization, enabled):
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
    expected = pipeline._prepare_staged_working_records(records, config, config.acquisition_profile, cancel_check=None)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    for raw, original, working, prepared in zip(records, originals, result.records, expected, strict=True):
        np.testing.assert_array_equal(raw.intensities, original)
        np.testing.assert_array_equal(working.intensities, prepared.intensities)
        assert set(working.metadata["despike"]["corrected_indices"]) == ({60, 190} if enabled else set())
    assert result.voltage_independent_results == ()


@pytest.mark.parametrize("tamper", ["working", "audit", "fit", "sensitivity", "coherent"])
def test_failed_fit_rejects_changed_retained_working_evidence(controlled_fits, tamper):
    records, config, selected = _case(pool=1)
    result = pipeline.run_analysis_on_records(records, config, selected, assessment_only=True)
    if tamper == "working":
        result.records[0].intensities += 3.0
    elif tamper == "audit":
        result.records[0].metadata["endpoint_leveling"]["slope_intensity_per_cm1"] += 0.1
    elif tamper == "fit":
        result.draft = replace(result.draft, recommendations=(replace(result.draft.recommendations[0],
                               assessment_input_sha256="e" * 64),))
    elif tamper == "sensitivity":
        result.draft = replace(result.draft, preprocessing_provenance=freeze_json_mapping({}))
    else:
        result.records[0].intensities += 3.0
        result.draft = replace(result.draft, content_sha256="e" * 64)
    if tamper in {"working", "audit"}:
        replay = pipeline.run_analysis_on_records(records, config, result.draft, assessment_only=True)
        fresh = pipeline._prepare_staged_working_records(records, config, config.acquisition_profile, cancel_check=None)
        np.testing.assert_array_equal(replay.records[0].intensities, fresh[0].intensities)
        assert replay.records[0].metadata["endpoint_leveling"] == fresh[0].metadata["endpoint_leveling"]
    else:
        with pytest.raises(ValueError, match="content|candidate|hash|provenance"):
            pipeline.run_analysis_on_records(records, config, result.draft, assessment_only=True)


def test_standalone_cpa_action_still_fits_supplied_raw_counts(controlled_fits):
    records, config, selected = _case(pool=1, count=1)
    raw = replace(records[0], metadata={**records[0].metadata, "compound": "CPA"})
    comparison = cpa_band.compare_cpa_band(raw, cpa_band.CPABandSettings(bounds_cm1=selected.selected_regions[0].bounds_cm1))
    assert comparison.input_sha256 == cpa_band.native_band_input_sha256(raw.wavenumbers, raw.intensities)
    for fit in (*comparison.fits, *comparison.sensitivity_fits):
        mask = (raw.wavenumbers >= fit.bounds_cm1[0]) & (raw.wavenumbers <= fit.bounds_cm1[1])
        np.testing.assert_array_equal(fit.raw_y, raw.intensities[mask])
