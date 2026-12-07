from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import find_peaks

from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    validate_acquisition_profile,
)
from sers_core.candidate_discovery import discover_peak_candidates, record_content_digests
from sers_core.analysis import compute_correlated_slope_inference
from sers_core.fitters import (
    LEGACY_FIT_POLICY,
    RegionModelInput,
    assess_region_models,
    build_region_assessment_scope,
    build_voltage_matrices,
)
from sers_core.pipeline import run_analysis_on_records
from sers_core.io import load_spectral_data
from sers_core.reporting import _a_preprocessing_payload
from sers_core.preprocess import (
    ProjectBaselineProvider,
    background_match_normalize_records,
    first_difference_mad_sigma,
    prepare_despiked_records,
)
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import (
    BaselineChallengeSpec,
    BaselineResult,
    BaselineSpec,
    CandidateSet,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    MatrixFitProvenance,
    ModelAssessment,
    ModelChoice,
    PeakComponentFit,
    PeakCandidate,
    PeakObservation,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    canonical_json_bytes,
    freeze_json_mapping,
)


_ASSESSMENT_CHOICES = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
    ModelChoice("pseudo_voigt", 2),
    ModelChoice("asymmetric_pseudo_voigt", 2),
)


def test_readonly_staged_array_reuses_only_owned_readonly_arrays() -> None:
    from sers_core import pipeline

    reusable = np.array([1.0, 2.0, 3.0], dtype=np.float64, order="C")
    reusable.flags.writeable = False
    assert pipeline._readonly_staged_array(reusable, np.float64) is reusable

    writable = np.array([4.0, 5.0, 6.0], dtype=np.float64, order="C")
    copied_writable = pipeline._readonly_staged_array(writable, np.float64)
    assert copied_writable is not writable
    assert copied_writable.flags.owndata
    assert copied_writable.flags.c_contiguous
    assert not copied_writable.flags.writeable
    writable[0] = 40.0
    assert copied_writable[0] == 4.0

    owner = np.array([7.0, 8.0, 9.0, 10.0], dtype=np.float64)
    readonly_view = owner[::2]
    readonly_view.flags.writeable = False
    copied_view = pipeline._readonly_staged_array(readonly_view, np.float64)
    assert copied_view is not readonly_view
    assert copied_view.flags.owndata
    assert copied_view.flags.c_contiguous
    assert not copied_view.flags.writeable
    owner[0] = 70.0
    assert copied_view[0] == 7.0


def _no_eligible_recommendation(
    region_id: str,
    record_count: int,
    component_count: int = 1,
) -> ComponentRecommendation:
    residual = ResidualDiagnostics(
        mean_standardized=0.0,
        std_standardized=1.0,
        lag1_autocorrelation=0.0,
        max_abs_standardized=1.0,
        unresolved_peak_count=1,
    )
    return ComponentRecommendation(
        region_id=region_id,
        status="fit_failed",
        recommendation=None,
        assessments=tuple(
            ModelAssessment(
                choice=choice,
                record_count=record_count,
                n_points=0,
                n_parameters=(
                    5 if choice.family == "asymmetric_pseudo_voigt" else 4
                )
                * choice.component_count,
                neg2_log_likelihood=None,
                aic=None,
                aicc=None,
                bic=None,
                covariance_condition=None,
                eligible=False,
                rejection_reasons=(),
                warning_codes=("multi_start_no_common_basin",),
                fit_status="fit_failed",
                residuals=(residual,),
            )
            for choice in _ASSESSMENT_CHOICES
            if choice.component_count <= component_count
        ),
        rationale="No finite synthetic fit.",
        assessment_input_sha256="0" * 64,
    )


def test_production_retains_complete_intake_and_selected_source_bindings(tmp_path):
    x = np.linspace(2175.0, 2305.0, 521)
    y = 10.0 + 0.03 * np.sin(x) + 2.0 * np.exp(-0.5 * ((x - 2240.0) / 3.0) ** 2)
    np.savetxt(tmp_path / "first_0V.asc", np.column_stack((x, y)))
    np.savetxt(tmp_path / "second_0.1V.asc", np.column_stack((x, y + 1.0)))
    (tmp_path / "broken.asc").write_text("unreadable spectrum", encoding="utf-8")
    admission = load_spectral_data(str(tmp_path))
    selected = admission.records[0]
    profile = built_in_acquisition_profile()
    result = run_analysis_on_records(
        [selected],
        AnalysisConfig(
            base_dir=str(tmp_path),
            acquisition_profile=profile,
            acquisition_profile_sha256=acquisition_profile_sha256(profile),
            profile_source_kind="built_in",
            profile_base_id=profile.profile_id,
            spectrum_normalization="none",
            verbose=False,
        ),
        input_admission=admission,
    )
    ledger = result.input_admission
    assert ledger is not None
    assert ledger.discovered_record_ids == admission.discovered
    assert ledger.admitted_record_ids == tuple(entry.filepath for entry in admission.loaded)
    assert ledger.selected_record_ids == (selected.filepath,)
    assert ledger.excluded[0].record_id == admission.skipped[0].filepath
    assert ledger.excluded[0].reason == admission.skipped[0].reason
    assert ledger.admitted[0].binding == selected.admission_binding
    assert result.draft is not None
    projected = _a_preprocessing_payload(result.draft.preprocessing_provenance)
    assert (
        projected["discovery_execution"]["primary_records"][0]["record_id"]
        == selected.filepath
    )


@pytest.mark.parametrize("fit_normalization", ["none", "minmax", "background_match"])
def test_discovery_provenance_describes_background_noise_and_peak_detection(fit_normalization: str) -> None:
    base_profile = built_in_acquisition_profile()
    endpoint_baseline = BaselineSpec(
        method="endpoint",
        parameters=freeze_json_mapping({}),
        context_pad_cm1=25.0,
        provider="project_endpoint",
        provider_version="project-endpoint/v1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    profile = validate_acquisition_profile(
        replace(
            base_profile,
            discovery=replace(
                base_profile.discovery,
                baseline=endpoint_baseline,
                challengers=BaselineChallengeSpec(
                    enabled=False,
                    methods=(),
                    center_drift_cm1=1.0,
                    width_relative_drift=0.25,
                    count_mismatch_is_sensitive=True,
                ),
                minimum_separation_cm1=1.0,
                minimum_width_cm1=0.1,
                smoothing_window_cm1=12.0,
            ),
        )
    )
    sample_positions = np.arange(521, dtype=float)
    x = np.linspace(2175.0, 2305.0, 521) + 0.002 * np.sin(
        2.0 * np.pi * sample_positions / 20.0
    )
    peak = 2.0 * np.exp(-0.5 * ((x - 2240.0) / 0.8) ** 2)
    y = 10.0 + 0.02 * (x - x[0]) + 0.03 * np.sin((x - x[0]) / 1.7) + peak
    spike_index = int(np.argmin(np.abs(x - 2190.0)))
    y[spike_index - 1 : spike_index + 2] = np.interp(
        x[spike_index - 1 : spike_index + 2],
        x[[spike_index - 2, spike_index + 2]],
        y[[spike_index - 2, spike_index + 2]],
    )
    y[spike_index] += 5.0
    record = SpectralRecord(
        filepath="/synthetic/provenance.asc",
        datetime=datetime(2026, 1, 1),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=x[::-1],
        intensities=y[::-1],
        metadata={},
    )
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        despike_enabled=True,
        spectrum_normalization=fit_normalization,
        verbose=False,
    )

    with (
        patch("sers_core.pipeline.first_difference_mad_sigma", wraps=first_difference_mad_sigma) as noise_estimator,
        patch("sers_core.candidate_discovery.find_peaks", wraps=find_peaks) as peak_detector,
    ):
        result = run_analysis_on_records([record], config)

    producer_context = json.loads(canonical_json_bytes(result.producer_context))
    assert producer_context["schema"] == "sers-a-producer-context/v1"
    assert producer_context["producer_policy_version"] == "sers-a-producer-policy/v2"
    assert producer_context["source_record_ids"] == [record.filepath]
    assert producer_context["source_bindings"][0]["record_id"] == record.filepath
    assert producer_context["source_bindings"][0]["raw_bytes_sha256"] is None

    assert result.draft is not None
    assert result.draft.lifecycle == "discovered"
    assert result.draft.candidates is not None
    assert result.draft.candidates.candidates
    provenance = _a_preprocessing_payload(result.draft.preprocessing_provenance)
    execution = provenance["discovery_execution"]
    assert execution["schema"] == "nir-discovery-execution/v2"
    assert len(execution["primary_records"]) == 1
    primary = execution["primary_records"][0]
    observation_record_ids = {
        observation.record_id
        for candidate in result.draft.candidates.candidates
        for observation in candidate.observations
    }
    assert primary["record_id"] == record.filepath
    assert observation_record_ids == {primary["record_id"]}
    assert primary["input_stage"] == ("preprocessed_native_full_range" if fit_normalization == "none" else "preprocessed_normalized_full_range")
    assert primary["despike"]["enabled"] is True
    assert spike_index in primary["despike"]["corrected_indices"]
    assert primary["endpoint_leveling"]["enabled"] is True
    assert primary["endpoint_leveling"]["source_range_cm1"] == [2175.0, 2305.0]
    assert primary["normalization"]["kind"] == result.records[0].metadata["normalization"]
    assert primary["normalization"]["background_match_method"] == result.records[0].metadata.get("background_match_method")
    assert primary["baseline"]["context_range_cm1"] == [2175.0, 2305.0]
    assert primary["baseline"]["search_range_cm1"] == [2175.0, 2305.0]
    assert primary["baseline"]["diagnostics"]["provider"] == "project_endpoint"
    assert primary["baseline"]["diagnostics"]["method"] == "endpoint"

    assert provenance["normalization"] == fit_normalization
    assert provenance["despike"]["enabled"] is True
    assert execution["signal_policy"] == "full_range_despike_endpoint_level_then_background/v2"
    assert execution["normalization"] == fit_normalization
    assert execution["processing_order"][:4] == [
        "sort_native_full_range", "despike_full_range",
        "endpoint_level_full_range", "optional_normalization_full_range",
    ]
    assert "smooth_for_detection" not in execution["processing_order"]
    assert execution["processing_order"].index("baseline_correct_context") < execution["processing_order"].index("detect_peaks")
    from sers_core.pipeline import _prepare_staged_working_records
    working = _prepare_staged_working_records(
        [record], config, profile, cancel_check=None,
    )[0]
    context = (working.wavenumbers >= 2175.0) & (working.wavenumbers <= 2305.0)
    baseline_result = ProjectBaselineProvider().estimate(
        working.wavenumbers[context],
        working.intensities[context],
        profile.discovery.baseline,
    )
    search_in_context = np.ones(baseline_result.x.shape, dtype=bool)
    corrected_search = baseline_result.corrected[search_in_context]
    expected_sigma = first_difference_mad_sigma(corrected_search)
    raw_search = working.intensities[context]
    baseline_search = baseline_result.baseline[search_in_context]
    expected_floor = np.sqrt(np.finfo(np.float64).eps) * max(
        np.finfo(np.float64).tiny,
        np.max(np.abs(raw_search)),
        np.max(np.abs(baseline_search)),
    )
    noise = primary["noise"]
    assert noise["estimator"] == "first_difference_mad_div_sqrt2/v1"
    assert noise["sigma"] == pytest.approx(expected_sigma)
    # A linear baseline need not change first-difference MAD; verify the
    # actual estimator input instead of assuming that its value must change.
    np.testing.assert_array_equal(noise_estimator.call_args.args[0], corrected_search)
    np.testing.assert_array_equal(peak_detector.call_args_list[0].args[0], corrected_search)
    np.testing.assert_array_equal(raw_search, result.records[0].intensities)
    assert not np.array_equal(raw_search, y)
    np.testing.assert_array_equal(record.intensities, y[::-1])
    assert not np.array_equal(corrected_search, raw_search)
    assert noise["numerical_prominence_floor"] == pytest.approx(expected_floor)
    assert noise["prominence_threshold"] == pytest.approx(
        max(
            profile.discovery.minimum_prominence_noise_ratio * expected_sigma,
            expected_floor,
        )
    )
    assert noise["positive_height_threshold"] == noise["prominence_threshold"]
    assert primary["smoothing"] == {
        "requested_window_cm1": profile.discovery.smoothing_window_cm1,
        "applied": False,
        "irregular_grid": False,
    }

    payload = analysis_plan_to_dict(result.draft)
    assert analysis_plan_from_dict(payload) == result.draft
    tampered = copy.deepcopy(payload)
    tampered["preprocessing_provenance"]["discovery_execution"]["primary_records"][0]["noise"][
        "prominence_threshold"
    ] += 1e-6
    with pytest.raises(ValueError, match="content_sha256"):
        analysis_plan_from_dict(tampered)


def test_discovery_result_exposes_baseline_corrected_plot_evidence() -> None:
    base_profile = built_in_acquisition_profile()
    profile = validate_acquisition_profile(
        replace(
            base_profile,
            discovery=replace(
                base_profile.discovery,
                baseline=BaselineSpec(
                    method="endpoint",
                    parameters=freeze_json_mapping({}),
                    context_pad_cm1=25.0,
                    provider="project_endpoint",
                    provider_version="project-endpoint/v1",
                    irregular_grid_policy="uniform_baseline_interpolation",
                ),
                challengers=BaselineChallengeSpec(
                    enabled=False,
                    methods=(),
                    center_drift_cm1=1.0,
                    width_relative_drift=0.25,
                    count_mismatch_is_sensitive=True,
                ),
            ),
        )
    )
    x = np.linspace(2100.0, 2400.0, 1201)
    baseline = 10.0 + 0.02 * (x - x[0])
    y = baseline + 2.0 * np.exp(-0.5 * ((x - 2240.0) / 1.2) ** 2)
    record = SpectralRecord(
        filepath="/synthetic/corrected-evidence.asc",
        datetime=datetime(2026, 1, 1),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=x,
        intensities=y,
        metadata={},
    )
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        spectrum_normalization="minmax",
        verbose=False,
    )

    from sers_core.discovery_background import prepare_discovery_background

    background = prepare_discovery_background([record], config)
    with patch.object(ProjectBaselineProvider, "estimate", side_effect=AssertionError("second baseline")):
        result = run_analysis_on_records([record], config, discovery_background=background)

    working = result.records[0]
    context_mask = np.ones(working.wavenumbers.shape, dtype=bool)
    expected = ProjectBaselineProvider().estimate(
        working.wavenumbers[context_mask],
        working.intensities[context_mask],
        profile.discovery.baseline,
    )
    evidence = result.diagnostics["discovery_plot_evidence"]
    assert len(evidence) == 1
    assert evidence[0]["record_id"] == record.filepath
    assert np.array_equal(evidence[0]["x"], expected.x)
    assert np.array_equal(evidence[0]["corrected"], expected.corrected)
    assert evidence[0]["x"].size == int(np.count_nonzero(context_mask))


def _reusable_background_case():
    from sers_core.discovery_background import prepare_discovery_background

    profile = built_in_acquisition_profile()
    x = np.linspace(2100.0, 2400.0, 601)
    record = SpectralRecord(
        filepath="/synthetic/reusable.asc", datetime=datetime(2026, 1, 1), voltage=0.0,
        suffix=0, spot_folder="SPOT A", spot_letter="A", wavenumbers=x,
        intensities=50 + np.exp(-0.5 * ((x - 2240) / 3) ** 2) * 100,
        metadata={"intensity_units": "counts", "nested": {"detector": "original"}},
    )
    config = AnalysisConfig(
        base_dir="/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        spectrum_normalization="none", verbose=False,
    )
    return record, config, prepare_discovery_background([record], config)


def test_reused_background_rejects_changed_preprocessing_config() -> None:
    record, config, background = _reusable_background_case()
    changed = replace(config, spectrum_normalization="minmax")
    with pytest.raises(ValueError, match="Discovery background source or profile is stale"):
        run_analysis_on_records([record], changed, discovery_background=background)
    reused = run_analysis_on_records([record], config, discovery_background=background)
    fresh = run_analysis_on_records([record], config)
    assert reused.draft.candidates == fresh.draft.candidates


def test_reused_background_does_not_alias_mutable_result_records() -> None:
    record, config, background = _reusable_background_case()
    result = run_analysis_on_records([record], config, discovery_background=background)
    retained = background.working_records[0]
    assert result.records[0] is not retained
    assert not retained.wavenumbers.flags.writeable
    assert not retained.intensities.flags.writeable
    assert retained.metadata is not result.records[0].metadata
    result.records[0].intensities[0] = -1
    result.records[0].metadata["nested"]["detector"] = "changed"
    assert retained.metadata["nested"]["detector"] == "original"
    second = run_analysis_on_records([record], config, discovery_background=background)
    assert second.draft.candidates == result.draft.candidates


def test_final_region_inputs_use_constant_corrected_first_difference_mad_sigma() -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    x = np.linspace(2180.0, 2300.0, 481)
    baseline = 1000.0 + 0.5 * (x - x[0])
    noise = 0.2 * np.sin(np.arange(x.size, dtype=float) * 1.7)
    peak = 25.0 * np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2)
    record = SpectralRecord(
        filepath="/synthetic/final-sigma.asc",
        datetime=datetime(2026, 1, 1),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=x,
        intensities=baseline + noise + peak,
        metadata={},
    )
    candidate = PeakCandidate(
        candidate_id="candidate-1",
        center_cm1=2240.0,
        prominence=25.0,
        width_cm1=4.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )
    candidates = CandidateSet(
        search_range_cm1=(2180.0, 2300.0),
        candidates=(candidate,),
        config=profile.discovery,
        record_ids=(record.filepath,),
    )
    region = SelectedRegion(
        region_id="region-1",
        bounds_cm1=(2220.0, 2260.0),
        candidate_ids=(candidate.candidate_id,),
        selection_origin="automatic",
        rationale="Synthetic final-sigma region.",
    )
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=(region,),
        preprocessing_provenance=freeze_json_mapping({}),
    )

    fast_provider = SimpleNamespace(
        estimate=lambda context_x, context_y, _spec, **_kwargs: BaselineResult(
            context_x,
            1000.0 + 0.5 * (context_x - x[0]),
            context_y - (1000.0 + 0.5 * (context_x - x[0])),
            {},
            True,
            1,
            "synthetic_known_baseline",
        )
    )
    inputs = pipeline._build_staged_region_input(
        [record],
        region,
        selected,
        fast_provider,
        cancel_check=None,
    )

    corrected = inputs.corrected_y_values[0]
    sigma = inputs.sigma_values[0]
    expected_sigma = first_difference_mad_sigma(corrected[inputs.fit_masks[0]])
    poisson_sigma = np.sqrt(
        np.maximum(
            np.interp(inputs.x_values[0], record.wavenumbers, record.intensities),
            1.0,
        )
    )
    assert sigma.shape == corrected.shape == inputs.fit_masks[0].shape
    assert np.all(sigma == expected_sigma)
    assert not np.allclose(sigma, poisson_sigma)


@pytest.mark.parametrize("irregular", (False, True))
def test_final_baseline_preserves_broad_peak_and_is_independent_of_region_crop(
    irregular: bool,
) -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    fraction = np.linspace(0.0, 1.0, 1650)
    x = 1650.0 + 1050.0 * (fraction**1.1 if irregular else fraction)
    truth = 18000.0 + 0.2 * (x - 2000.0)
    peak = 23000.0 * np.exp(-0.5 * ((x - 2000.0) / 25.0) ** 2)
    y = truth + peak + 20.0 * np.sin(np.arange(x.size) * 1.7)
    record = SpectralRecord(
        filepath="/synthetic/broad-peak.asc", datetime=datetime(2026, 1, 1),
        voltage=0.0, suffix=0, spot_folder="SPOT B1", spot_letter="B",
        wavenumbers=x, intensities=y, metadata={},
    )
    candidate = PeakCandidate(
        candidate_id="broad", center_cm1=2000.0, prominence=23000.0,
        width_cm1=40.0, support_record_count=1, total_record_count=1,
        support_fraction=1.0, observations=(),
    )
    regions = tuple(SelectedRegion(
        region_id=f"region-{i}", bounds_cm1=bounds,
        candidate_ids=(candidate.candidate_id,), selection_origin="manual",
        rationale="Same broad peak with alternative fit windows.",
    ) for i, bounds in enumerate(((1935.0, 2085.0), (1970.0, 2030.0)), 1))
    # Use separate plans: a peak cannot belong to two regions in one plan.
    def plan_for(region):
        return build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=profile,
            candidates=CandidateSet(
                search_range_cm1=(float(x[0]), float(x[-1])),
                candidates=(candidate,), config=profile.discovery,
                record_ids=(record.filepath,),
            ),
            selected_regions=(region,), preprocessing_provenance={},
        )

    provider = ProjectBaselineProvider()
    expected = provider.estimate(x, y, profile.discovery.baseline)
    outputs = []
    for region in regions:
        inputs = pipeline._build_staged_region_inputs(
            [record], plan_for(region), provider, cancel_check=None,
        )[region.region_id]
        context = (x >= region.bounds_cm1[0] - 25.0) & (x <= region.bounds_cm1[1] + 25.0)
        np.testing.assert_array_equal(inputs.x_values[0], x[context])
        np.testing.assert_array_equal(inputs.baseline_values[0], expected.baseline[context])
        np.testing.assert_allclose(inputs.corrected_y_values[0] + inputs.baseline_values[0], y[context])
        assert not inputs.baseline_values[0].flags.writeable
        active = inputs.fit_masks[0]
        # Known synthetic peak, with an a priori 5% amplitude tolerance.
        assert np.max(inputs.corrected_y_values[0][active]) == pytest.approx(23000.0, rel=0.05)
        provenance = json.loads(canonical_json_bytes(inputs.baseline_provenance))
        assert provenance["estimation_domain"] == "shared_discovery_context/v1"
        assert provenance["records"][0]["diagnostics"]["estimation_range_cm1"] == [1650.0, 2700.0]
        outputs.append(inputs)
    common, left, right = np.intersect1d(
        outputs[0].x_values[0], outputs[1].x_values[0], return_indices=True,
    )
    assert common.size > 0
    np.testing.assert_array_equal(outputs[0].baseline_values[0][left], outputs[1].baseline_values[0][right])


def test_assessment_uses_deterministic_bounded_screening() -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        assessment_fit_attempts=2,
        assessment_fit_maxfev=1200,
        assessment_fit_tolerance=1e-8,
        fit_attempts=6,
        fit_maxfev=6000,
        verbose=False,
    )
    x = np.linspace(2200.0, 2280.0, 161)
    records = [
        SpectralRecord(
            filepath=f"/synthetic/record-{index:02d}.asc",
            datetime=datetime(2026, 1, 1),
            voltage=float(index),
            suffix=index,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x.copy(),
            intensities=np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2),
            metadata={},
        )
        for index in range(45)
    ]
    observations = tuple(
        PeakObservation(
            record_id=record.filepath,
            sample_index=int(np.argmin(np.abs(x - 2240.0))),
            center_cm1=2240.0,
            prominence=1.0,
            width_cm1=4.0,
            left_base_cm1=2235.0,
            right_base_cm1=2245.0,
            plateau_width_cm1=None,
        )
        for record in records
    )
    candidate = PeakCandidate(
        candidate_id="candidate-1",
        center_cm1=2240.0,
        prominence=1.0,
        width_cm1=4.0,
        support_record_count=len(records),
        total_record_count=len(records),
        support_fraction=1.0,
        observations=observations,
    )
    paired_candidate = replace(
        candidate,
        candidate_id="candidate-2",
        center_cm1=2244.0,
    )
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(candidate, paired_candidate),
        config=profile.discovery,
        record_ids=tuple(record.filepath for record in records),
        record_digests=record_content_digests(records),
    )
    region = SelectedRegion(
        region_id="region-1",
        bounds_cm1=(2225.0, 2255.0),
        candidate_ids=("candidate-1",),
        selection_origin="automatic",
        rationale="Synthetic bounded assessment region.",
    )
    paired_region = SelectedRegion(
        region_id="region-2",
        bounds_cm1=(2225.0, 2255.0),
        candidate_ids=(candidate.candidate_id, paired_candidate.candidate_id),
        selection_origin="automatic",
        rationale="Synthetic two-peak bounded assessment region.",
    )
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=(region, paired_region),
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    )
    recommendations = {
        region.region_id: _no_eligible_recommendation(region.region_id, len(records)),
        paired_region.region_id: _no_eligible_recommendation(
            paired_region.region_id,
            len(records),
            component_count=2,
        ),
    }
    captured: list[dict[str, object]] = []

    def assess(_inputs, assessed_region, _profile, **kwargs):
        captured.append(kwargs)
        return recommendations[assessed_region.region_id]

    region_input = SimpleNamespace(
        record_ids=tuple(record.filepath for record in records)
    )
    with (
        patch.object(
            pipeline,
            "_prepare_staged_working_records",
            return_value=records,
        ),
        patch.object(
            pipeline,
            "_build_staged_region_inputs",
            return_value={
                region.region_id: region_input,
                paired_region.region_id: region_input,
            },
        ),
        patch.object(pipeline, "assess_region_models", side_effect=assess),
    ):
        result = run_analysis_on_records(
            records,
            config,
            selected,
            assessment_only=True,
        )

    assert len(captured) == 2
    assert all(item["fit_attempts"] == 2 for item in captured)
    assert all(item["fit_maxfev"] == 1200 for item in captured)
    assert all(item["fit_tolerance"] == 1e-8 for item in captured)
    assert result.draft is not None
    assert tuple(
        assessment.choice
        for assessment in result.draft.recommendations[1].assessments
    ) == _ASSESSMENT_CHOICES
    assert result.diagnostics["assessment_policy"]["completed_work_units"] == 45 * 6


def test_bounded_assessment_preserves_recommendation_and_rejections() -> None:
    from sers_core.fitters import RegionModelInput, assess_region_models

    profile = built_in_acquisition_profile()
    x = np.linspace(2225.0, 2255.0, 61)
    records = tuple(
        SpectralRecord(
            filepath=f"/synthetic/record-{index:02d}.asc",
            datetime=datetime(2026, 1, 1),
            voltage=float(index),
            suffix=index,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=x.copy(),
            intensities=np.exp(-0.5 * ((x - 2240.0) / 2.0) ** 2),
            metadata={},
        )
        for index in range(45)
    )
    candidate = PeakCandidate(
        candidate_id="candidate-1",
        center_cm1=2240.0,
        prominence=1.0,
        width_cm1=4.0,
        support_record_count=len(records),
        total_record_count=len(records),
        support_fraction=1.0,
        observations=(),
    )
    paired_candidate = replace(
        candidate,
        candidate_id="candidate-2",
        center_cm1=2244.0,
    )
    region = SelectedRegion(
        region_id="region-1",
        bounds_cm1=(2225.0, 2255.0),
        candidate_ids=(candidate.candidate_id,),
        selection_origin="automatic",
        rationale="Synthetic full-cohort sentinel region.",
    )
    paired_region = SelectedRegion(
        region_id="region-2",
        bounds_cm1=(2225.0, 2255.0),
        candidate_ids=(candidate.candidate_id, paired_candidate.candidate_id),
        selection_origin="automatic",
        rationale="Synthetic two-peak full-cohort sentinel region.",
    )
    inputs = RegionModelInput(
        record_ids=tuple(record.filepath for record in records),
        filepaths=tuple(record.filepath for record in records),
        x_values=tuple(record.wavenumbers for record in records),
        corrected_y_values=tuple(record.intensities for record in records),
        fit_masks=tuple(np.ones(x.size, dtype=bool) for _record in records),
        sigma_values=tuple(np.full(x.size, 0.05) for _record in records),
        baseline_values=tuple(np.zeros(x.size) for _record in records),
        selected_candidates=(candidate,),
        baseline_provenance=freeze_json_mapping(
            {"provider": "synthetic", "version": "v1"}
        ),
    )
    paired_inputs = replace(
        inputs,
        selected_candidates=(candidate, paired_candidate),
    )
    curve_fit_calls = 0
    progress_by_region: dict[str, list[tuple[int, int]]] = {
        region.region_id: [],
        paired_region.region_id: [],
    }

    def fake_curve_fit(_model, _x, _y, *, p0, **_kwargs):
        nonlocal curve_fit_calls
        within_choice = curve_fit_calls % (len(records) * 2)
        curve_fit_calls += 1
        if within_choice >= (len(records) - 1) * 2:
            raise RuntimeError("last-record hard failure")
        parameters = np.asarray(p0, dtype=float)
        return parameters, np.eye(parameters.size)

    with patch("sers_core.fitters.curve_fit", side_effect=fake_curve_fit):
        recommendation = assess_region_models(
            inputs,
            region,
            profile,
            fit_attempts=2,
            fit_maxfev=6000,
            progress_callback=lambda completed, total: progress_by_region[
                region.region_id
            ].append((completed, total)),
        )
        paired_recommendation = assess_region_models(
            paired_inputs,
            paired_region,
            profile,
            fit_attempts=2,
            fit_maxfev=6000,
            progress_callback=lambda completed, total: progress_by_region[
                paired_region.region_id
            ].append((completed, total)),
        )

    assert curve_fit_calls == 45 * 12 * 2
    assert progress_by_region[region.region_id] == [
        (completed, 45 * 4) for completed in range(1, 181)
    ]
    assert progress_by_region[paired_region.region_id] == [
        (completed, 45 * 8) for completed in range(1, 361)
    ]
    expanded_choices = tuple(
        ModelChoice(family, count)
        for count in (1, 2)
        for family in (
            "pseudo_voigt", "asymmetric_pseudo_voigt",
            "generalized_gaussian", "uniform_lorentzian",
        )
    )
    assert [assessment.choice for assessment in recommendation.assessments] == list(
        choice for choice in expanded_choices if choice.component_count == 1
    )
    assert [
        assessment.choice for assessment in paired_recommendation.assessments
    ] == list(
        expanded_choices
    )
    assert all(
        assessment.record_count == len(records)
        for assessment in (
            *recommendation.assessments,
            *paired_recommendation.assessments,
        )
    )
    assert all(
        "multi_start_no_common_basin" in assessment.warning_codes
        for assessment in (
            *recommendation.assessments,
            *paired_recommendation.assessments,
        )
    )
    assert recommendation.status == "review_required_no_finite_aicc"
    assert recommendation.recommendation is None
    assert paired_recommendation.status == "review_required_no_finite_aicc"
    assert paired_recommendation.recommendation is None
    assert any(item.fit_status == "fit_success" for item in recommendation.assessments)


def test_final_run_after_bounded_assessment_uses_all_records() -> None:
    from sers_core import pipeline
    from sers_core.types import ModelChoice

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        fit_attempts=6,
        verbose=False,
    )
    records = [
        SpectralRecord(
            filepath=f"/synthetic/record-{index:02d}.asc",
            datetime=datetime(2026, 1, 1),
            voltage=float(index),
            suffix=index,
            spot_folder="SPOT A1",
            spot_letter="A",
            wavenumbers=np.asarray([2210.0, 2220.0, 2230.0]),
            intensities=np.asarray([0.0, 1.0, 0.0]),
            metadata={},
        )
        for index in range(45)
    ]
    region = SimpleNamespace(region_id="region-1", candidate_ids=())
    choice = ModelChoice("pseudo_voigt", 1)
    decision = SimpleNamespace(region_id=region.region_id, choice=choice)
    recommendation = SimpleNamespace(
        region_id=region.region_id,
        assessments=(SimpleNamespace(choice=choice),),
        assessment_operation="ready",
        assessment_input_sha256=None,
        status="recommended",
    )
    plan = SimpleNamespace(
        recommendations=(recommendation,),
        final_decisions=(decision,),
        selected_regions=(region,),
        acquisition_profile=profile,
        content_sha256="a" * 64,
    )
    constructor_attempts: list[int] = []

    class _FakeFitter:
        last_voltage_matrices = ()
        last_matrix_fit_provenance = ()
        last_iteration_traces = ()
        last_voltage_audit = {}
        last_record_audit = ()

        def __init__(
            self,
            _region,
            _profile,
            *,
            fit_attempts,
            fit_maxfev,
            fit_tolerance,
            random_seed,
        ):
            del fit_maxfev, fit_tolerance, random_seed
            constructor_attempts.append(fit_attempts)

        def fit_voltage_sets(self, inputs, _choice, _records_by_id, *, cancel_check=None):
            del _choice, _records_by_id, cancel_check
            return tuple(
                FitResult(
                    filepath=record_id,
                    region_id=region.region_id,
                    region_bounds_cm1=(2210.0, 2230.0),
                    model_family="pseudo_voigt",
                    components=(),
                    parameter_order=(),
                    covariance=None,
                    success=True,
                    error=None,
                )
                for record_id in inputs.record_ids
            )

    inputs = SimpleNamespace(record_ids=tuple(record.filepath for record in records))
    with (
        patch.object(pipeline, "StagedRegionFitter", _FakeFitter),
        patch.object(
            pipeline,
            "_with_staged_record_metadata",
            side_effect=lambda result, _record: result,
        ),
        patch.object(pipeline, "build_group_maps", return_value={}),
        patch.object(
            pipeline,
            "build_summaries",
            side_effect=lambda _groups, fits: {
                "all": {"All": {"fit_count": len(fits)}}
            },
        ),
    ):
        result = pipeline._run_staged_final_fits(
            records,
            records,
            config,
            plan,
            {region.region_id: inputs},
            progress_callback=None,
            cancel_check=None,
        )

    assert constructor_attempts == [config.fit_attempts]
    assert len(result.region_results) == 1
    assert len(result.region_results[0].fits) == len(records)
    assert {
        fit.filepath for fit in result.region_results[0].fits
    } == {record.filepath for record in records}


def test_discovery_binds_candidate_evidence_to_record_content() -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    x = np.linspace(2180.0, 2300.0, 241)
    record = SpectralRecord(
        filepath="/synthetic/content-bound.asc", datetime=datetime(2026, 1, 1),
        voltage=0.0, suffix=0, spot_folder="SPOT A1", spot_letter="A",
        wavenumbers=x, intensities=np.exp(-((x - 2240.0) / 3.0) ** 2), metadata={},
    )
    candidates = CandidateSet(
        search_range_cm1=(2180.0, 2300.0), candidates=(),
        config=profile.discovery, record_ids=(record.filepath,),
        record_digests=record_content_digests([record]),
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered", acquisition_profile=profile, candidates=candidates,
        preprocessing_provenance=freeze_json_mapping({}),
    )
    record.intensities[20] += 0.1
    with pytest.raises(ValueError, match="content"):
        pipeline._validate_staged_record_identity([record], draft)


def test_discovery_uses_full_range_and_retains_weak_supported_peak() -> None:
    base = built_in_acquisition_profile()
    profile = validate_acquisition_profile(replace(
        base,
        region_search=replace(base.region_search, search_range_cm1=(2230.0, 2250.0)),
        discovery=replace(
            base.discovery,
            minimum_prominence_noise_ratio=1e-12,
            minimum_relative_prominence=0.0,
            minimum_width_cm1=0.1,
            maximum_width_cm1=None,
            maximum_candidates=10,
        ),
    ))
    x = np.linspace(2200.0, 2280.0, 801)
    y = (
        np.exp(-0.5 * ((x - 2236.0) / 0.8) ** 2)
        + 0.05 * np.exp(-0.5 * ((x - 2246.0) / 0.8) ** 2)
    )
    record = SpectralRecord(
        filepath="/synthetic/range.asc", datetime=None, voltage=0.0, suffix=0,
        spot_folder="SPOT A1", spot_letter="A", wavenumbers=x, intensities=y,
    )
    fast_provider = SimpleNamespace(
        estimate=lambda context_x, context_y, _spec, **_kwargs: BaselineResult(
            context_x,
            np.zeros_like(context_y),
            context_y,
            {},
            True,
            1,
            "synthetic_zero_baseline",
        )
    )
    result = discover_peak_candidates([record], profile, provider=fast_provider)
    assert result.search_range_cm1 == (2200.0, 2280.0)
    assert len(result.candidates) == 2


def test_partial_decisions_survive_another_fit_failed_recommendation() -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    candidate = PeakCandidate(
        candidate_id="candidate", center_cm1=2240.0, prominence=1.0,
        width_cm1=2.0, support_record_count=1, total_record_count=1,
        support_fraction=1.0, observations=(),
    )
    paired_candidate = replace(
        candidate,
        candidate_id="paired-candidate",
        center_cm1=2242.0,
    )
    first = SelectedRegion("first", (2235.0, 2245.0), ("candidate",), "automatic", "")
    second = SelectedRegion(
        "second",
        (2235.0, 2255.0),
        ("candidate", "paired-candidate"),
        "automatic",
        "",
    )
    decision = FinalRegionDecision(
        "first", ModelChoice("pseudo_voigt", 1), "analyst_accept", None, None, None
    )
    assessment = ModelAssessment(
        choice=decision.choice, record_count=1, n_points=20, n_parameters=4,
        neg2_log_likelihood=1.0, aic=1.0, aicc=1.0, bic=1.0,
        covariance_condition=1.0, fit_status="fit_success", eligible=True, rejection_reasons=(),
        residuals=(
            ResidualDiagnostics(0.0, 1.0, 0.0, 1.0, 0),
        ),
    )
    recommended = ComponentRecommendation(
        "first",
        "recommended",
        decision.choice,
        tuple(
            replace(
                assessment,
                choice=choice,
                n_parameters=(
                    5 if choice.family == "asymmetric_pseudo_voigt" else 4
                )
                * choice.component_count,
            )
            for choice in _ASSESSMENT_CHOICES
            if choice.component_count == 1
        ),
        "supported",
        assessment_input_sha256="1" * 64,
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=CandidateSet(
            (2180.0, 2300.0),
            (candidate, paired_candidate),
            profile.discovery,
            ("r",),
        ),
        selected_regions=(first, second),
        recommendations=(
            recommended,
            _no_eligible_recommendation("second", 1, component_count=2),
        ),
        partial_decisions=(decision,), preprocessing_provenance=freeze_json_mapping({}),
    )
    advanced = pipeline._advance_staged_decisions(draft)
    assert advanced.partial_decisions == (decision,)
    assert advanced.recommendations[1].status == "fit_failed"


def test_background_matching_does_not_endpoint_extrapolate_full_ranges() -> None:
    x_reference = np.linspace(0.0, 10.0, 101)
    x_wide = np.linspace(-5.0, 15.0, 201)
    records = [
        SpectralRecord(
            "/synthetic/reference.asc", None, 0.0, 0, "SPOT A1", "A",
            x_reference, x_reference + 0.1 * np.sin(x_reference), {},
        ),
        SpectralRecord(
            "/synthetic/wide.asc", None, 1.0, 1, "SPOT A1", "A",
            x_wide, 2.0 * x_wide + 3.0, {},
        ),
    ]
    normalized = background_match_normalize_records(
        records, retain_full_range=True, max_peaks=1
    )
    wide = normalized[1]
    below_shared_grid = wide.intensities[wide.wavenumbers < 0.0]
    assert below_shared_grid.size > 2
    assert not np.allclose(below_shared_grid, below_shared_grid[0])


def _task8_region_inputs(
    *, include_individual_only: bool = False,
) -> tuple[list[SpectralRecord], SelectedRegion, RegionModelInput]:
    x = np.linspace(2220.0, 2240.0, 81)
    candidate = PeakCandidate(
        "candidate-task8", 2230.0, 120.0, 4.0, 3, 3, 1.0, ()
    )
    region = SelectedRegion(
        "region-task8",
        (2220.0, 2240.0),
        (candidate.candidate_id,),
        "automatic",
        "Task 8 pooled-assessment fixture.",
    )
    rows: list[tuple[str, float, bool]] = [
        (f"C:/synthetic/common-parent/A_{voltage:.0f}V.asc", voltage, True)
        for voltage in (0.0, 1.0, 2.0)
    ]
    if include_individual_only:
        rows.append(("C:/synthetic/common-parent/A_reference.asc", 0.0, False))
    records: list[SpectralRecord] = []
    corrected: list[np.ndarray] = []
    for index, (filepath, voltage, applied) in enumerate(rows):
        center = 2230.0 + 0.2 * voltage
        y = 120.0 * np.exp(-0.5 * ((x - center) / 1.8) ** 2)
        records.append(
            SpectralRecord(
                filepath,
                datetime(2026, 1, 1),
                voltage,
                index,
                "common-parent",
                "A",
                x.copy(),
                y.copy(),
                {"is_voltage_applied": applied},
            )
        )
        corrected.append(y)
    inputs = RegionModelInput(
        tuple(record.filepath for record in records),
        tuple(record.filepath for record in records),
        tuple(x.copy() for _ in records),
        tuple(value.copy() for value in corrected),
        tuple(np.ones(x.size, dtype=bool) for _ in records),
        tuple(np.full(x.size, 0.5) for _ in records),
        tuple(np.zeros(x.size) for _ in records),
        (candidate,),
        freeze_json_mapping({}),
    )
    return records, region, inputs


def test_legacy_fit_policy_reproduces_eligibility_statuses() -> None:
    from sers_core import pipeline

    records, region, inputs = _task8_region_inputs()
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id=profile.profile_id,
        assessment_fit_attempts=2, assessment_fit_maxfev=1200, verbose=False,
    )
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=profile,
        candidates=CandidateSet(
            profile.region_search.search_range_cm1, inputs.selected_candidates,
            profile.discovery, inputs.record_ids, record_content_digests(records),
        ),
        selected_regions=(region,),
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    )
    legacy_selected = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=profile,
        candidates=selected.candidates, selected_regions=selected.selected_regions,
        preprocessing_provenance=selected.preprocessing_provenance, schema_version=1,
    )
    with (
        patch.object(pipeline, "_prepare_staged_working_records", return_value=records),
        patch.object(pipeline, "_build_staged_region_inputs", return_value={region.region_id: inputs}),
    ):
        legacy = run_analysis_on_records(
            records, config, legacy_selected, assessment_only=True,
            fit_policy=LEGACY_FIT_POLICY,
        )
        staged = run_analysis_on_records(records, config, selected, assessment_only=True)
    assert legacy.draft is not None and staged.draft is not None
    assert legacy.draft.schema_version == 1
    assert legacy.draft.recommendations[0].status == "ambiguous"
    assert legacy.diagnostics["assessment_policy"]["schema"] == "sers-model-assessment-policy/v1"
    assert staged.draft.schema_version == 2
    assert staged.draft.recommendations[0].status in {"recommended", "review_required_no_finite_aicc"}
    assert all(not item.rejection_reasons for item in staged.draft.recommendations[0].assessments)

    recommendation = legacy.draft.recommendations[0]
    assert recommendation.recommendation is not None
    decided = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=legacy.draft.candidates,
        selected_regions=legacy.draft.selected_regions,
        recommendations=legacy.draft.recommendations,
        partial_decisions=(FinalRegionDecision(
            region.region_id, recommendation.recommendation,
            "analyst_accept", "Reviewed ambiguous legacy assessment.",
            "analyst", None,
        ),),
        preprocessing_provenance=legacy.draft.preprocessing_provenance,
        schema_version=1,
    )
    from sers_core.config import resolve_analysis_plan

    plan = resolve_analysis_plan(decided)
    assert plan.schema_version == 1
    with (
        patch.object(pipeline, "_prepare_staged_working_records", return_value=records),
        patch.object(pipeline, "_build_staged_region_inputs", return_value={region.region_id: inputs}),
    ):
        final = run_analysis_on_records(records, config, plan, fit_policy=LEGACY_FIT_POLICY)
    assert final.plan is not None and final.plan.schema_version == 1
    assert final.diagnostics["assessment_policy"]["schema"] == "sers-model-assessment-policy/v1"


def _task8_correlated_slope_fixture() -> tuple[
    tuple[FitResult, ...], MatrixFitProvenance
]:
    matrix_id = "d" * 64
    order = tuple(
        CenterCovarianceOrderEntry(
            matrix_id,
            spot,
            float(np.float64(voltage)).hex(),
            f"C:/synthetic/common-parent/{spot}_{voltage:.0f}V.asc",
            "candidate-task8",
            "component-task8",
        )
        for spot in ("A", "B")
        for voltage in (0.0, 1.0, 2.0)
    )
    shared = np.asarray((0.1, 0.2, 0.4, 0.15, 0.32, 0.5))
    covariance = np.diag(np.linspace(0.4, 0.9, len(order))) + np.outer(
        shared, shared
    )
    center_covariance = CenterCovariance(
        covariance,
        order,
        "winning_full_native_grid_weighted_jacobian",
        "dense",
        float(np.linalg.cond(covariance)),
    )
    provenance = MatrixFitProvenance(
        matrix_id,
        "e" * 64,
        "f" * 64,
        "pseudo_voigt_1",
        "fit_success",
        "recommended",
        tuple(entry.identity[:4] for entry in order),
        center_covariance,
        "dense",
        center_covariance.source,
        True,
        center_covariance.scalar_identity,
    )
    fits = tuple(
        FitResult(
            entry.record_id,
            "region-task8",
            (2220.0, 2240.0),
            "pseudo_voigt",
            (
                PeakComponentFit(
                    entry.component_id,
                    entry.candidate_id,
                    100.0,
                    2230.0
                    + (0.4 if entry.spot_id == "A" else -0.3)
                    * float.fromhex(entry.voltage_hex),
                    2.0,
                    0.5,
                    None,
                    4.0,
                    (),
                ),
            ),
            (),
            None,
            True,
            None,
            voltage=float.fromhex(entry.voltage_hex),
            is_voltage_applied=True,
            spot_folder="common-parent",
            spot_letter=entry.spot_id,
            fit_strategy="global_voltage_set",
            global_fit_id=matrix_id,
        )
        for entry in order
    )
    return fits, provenance


@pytest.mark.parametrize(("candidate_pool_count", "component_count"), ((1, 1), (3, 2)))
def test_assessment_bundle_reuse_requires_exact_input_hash(
    candidate_pool_count: int, component_count: int,
) -> None:
    from sers_core import pipeline

    records, region, inputs = _task8_region_inputs()
    candidates = tuple(
        replace(
            inputs.selected_candidates[0],
            candidate_id=f"pool-candidate-{index}",
            center_cm1=2226.0 + 4.0 * index,
        )
        for index in range(candidate_pool_count)
    )
    region = replace(region, candidate_ids=tuple(item.candidate_id for item in candidates))
    inputs = replace(inputs, selected_candidates=candidates)
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        assessment_fit_attempts=2,
        assessment_fit_maxfev=1200,
        assessment_fit_tolerance=1e-8,
        verbose=False,
    )
    _, eligible, digest = build_region_assessment_scope(
        region,
        inputs,
        profile,
        {record.filepath: record for record in records},
        random_seed=config.random_seed,
        fit_attempts=config.assessment_fit_attempts,
        fit_tolerance=config.assessment_fit_tolerance,
        fit_maxfev=config.assessment_fit_maxfev,
    )
    choice = ModelChoice("pseudo_voigt", component_count)
    provenances = tuple(
        MatrixFitProvenance(
            matrix.matrix_id,
            matrix.matrix_input_sha256,
            digest,
            f"pseudo_voigt_{component_count}",
            "fit_success",
            "recommended",
            tuple(
                row.identity
                for row in matrix.rows
                if row.row_status in ("included_global", "duplicate_replicate")
            ),
            None,
            None,
            None,
            True,
        )
        for matrix in eligible
    )
    assessment = SimpleNamespace(
        choice=choice,
        eligible=True,
        fit_status="fit_success",
        matrix_fit_provenance=provenances,
    )
    recommendation = SimpleNamespace(
        region_id=region.region_id,
        assessment_input_sha256=digest,
        assessments=(assessment,),
        status="recommended",
        recommendation=choice,
        assessment_operation="ready",
    )
    plan = SimpleNamespace(
        selected_regions=(region,),
        recommendations=(recommendation,),
        final_decisions=(SimpleNamespace(region_id=region.region_id, choice=choice, override_reason=None, origin="analyst_accept"),),
        acquisition_profile=profile,
        preprocessing_provenance=freeze_json_mapping({}),
    )
    assert pipeline._assessment_bundle_matches_current_inputs(
        plan, {region.region_id: inputs}, records, config
    )
    recommendation.assessment_input_sha256 = "f" * 64
    assert not pipeline._assessment_bundle_matches_current_inputs(
        plan, {region.region_id: inputs}, records, config
    )
    recommendation.assessment_input_sha256 = digest
    plan.final_decisions[0].choice = ModelChoice("pseudo_voigt", candidate_pool_count + 1)
    assert not pipeline._assessment_bundle_matches_current_inputs(
        plan, {region.region_id: inputs}, records, config
    )
    plan.final_decisions[0].choice = choice
    changed_y = list(inputs.corrected_y_values)
    changed_y[0] = changed_y[0].copy()
    changed_y[0][20] += 0.01
    changed = replace(inputs, corrected_y_values=tuple(changed_y))
    assert not pipeline._assessment_bundle_matches_current_inputs(
        plan, {region.region_id: changed}, records, config
    )


def test_individual_only_records_do_not_change_global_recommendation_or_slopes() -> None:
    profile = built_in_acquisition_profile()
    applied_records, region, applied_inputs = _task8_region_inputs()
    all_records, _, all_inputs = _task8_region_inputs(include_individual_only=True)
    kwargs = dict(
        fit_attempts=2,
        fit_maxfev=2000,
        fit_tolerance=1e-8,
        random_seed=17,
    )
    applied = assess_region_models(
        applied_inputs,
        region,
        profile,
        records_by_id={record.filepath: record for record in applied_records},
        **kwargs,
    )
    with_individual = assess_region_models(
        all_inputs,
        region,
        profile,
        records_by_id={record.filepath: record for record in all_records},
        **kwargs,
    )
    assert with_individual.status == applied.status
    assert with_individual.recommendation == applied.recommendation
    for actual, expected in zip(
        with_individual.assessments, applied.assessments, strict=True
    ):
        assert actual.choice == expected.choice
        assert actual.eligible == expected.eligible
        assert actual.neg2_log_likelihood == pytest.approx(
            expected.neg2_log_likelihood
        )
        assert actual.aicc == pytest.approx(expected.aicc)
        assert actual.bic == pytest.approx(expected.bic)

    matrices = build_voltage_matrices(
        region, all_inputs, {record.filepath: record for record in all_records}
    )
    objective_ids = {
        row.record_id
        for matrix in matrices
        for row in matrix.rows
        if row.row_status in ("included_global", "duplicate_replicate")
    }
    assert all_records[-1].filepath not in objective_ids
    assert any(
        row.row_status == "individual_only_non_applied"
        for matrix in matrices
        for row in matrix.rows
    )
    fits, provenance = _task8_correlated_slope_fixture()
    individual = replace(
        fits[0],
        filepath="C:/synthetic/common-parent/A_reference.asc",
        is_voltage_applied=False,
        voltage=999.0,
    )
    baseline_slopes, baseline_covariance, _ = compute_correlated_slope_inference(
        "region-task8", "pseudo_voigt_1", fits, (provenance,)
    )
    actual_slopes, actual_covariance, _ = compute_correlated_slope_inference(
        "region-task8", "pseudo_voigt_1", (*fits, individual), (provenance,)
    )
    assert actual_slopes == baseline_slopes
    assert actual_covariance is not None and baseline_covariance is not None
    np.testing.assert_array_equal(actual_covariance.values, baseline_covariance.values)


def test_common_parent_filename_spots_preserve_full_cross_slope_covariance() -> None:
    fits, provenance = _task8_correlated_slope_fixture()
    slopes, slope_covariance, _ = compute_correlated_slope_inference(
        "region-task8", "pseudo_voigt_1", fits, (provenance,)
    )
    assert [item.spot_id for item in slopes] == ["A", "B"]
    assert slope_covariance is not None
    assert slope_covariance.values.shape == (2, 2)
    assert abs(float(slope_covariance.values[0, 1])) > 1e-12


def test_final_pipeline_publishes_actual_global_covariance_and_two_spot_slopes() -> None:
    from sers_core import pipeline
    from sers_core.models import pseudo_voigt
    from sers_core.types import ResolvedAnalysisPlan

    records, region, inputs = _task8_region_inputs()
    records += [
        replace(record, filepath=record.filepath.replace("/A_", "/B_"), spot_letter="B")
        for record in records
    ]
    corrected = tuple(
        pseudo_voigt(
            record.wavenumbers,
            120.0,
            2230.0 + (0.2 if record.spot_letter == "A" else -0.1) * record.voltage,
            1.8,
            0.45,
        ) + 0.01 * np.sin(record.wavenumbers)
        for record in records
    )
    records = [replace(record, intensities=y) for record, y in zip(records, corrected, strict=True)]
    inputs = replace(
        inputs,
        record_ids=tuple(record.filepath for record in records),
        filepaths=tuple(record.filepath for record in records),
        x_values=inputs.x_values * 2,
        corrected_y_values=corrected,
        fit_masks=inputs.fit_masks * 2,
        sigma_values=inputs.sigma_values * 2,
        baseline_values=inputs.baseline_values * 2,
    )
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="C:/synthetic/common-parent",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        assessment_fit_attempts=2,
        assessment_fit_maxfev=2000,
        assessment_fit_tolerance=1e-8,
        verbose=False,
    )
    recommendation = assess_region_models(
        inputs,
        region,
        profile,
        records_by_id={record.filepath: record for record in records},
        fit_attempts=config.assessment_fit_attempts,
        fit_maxfev=config.assessment_fit_maxfev,
        fit_tolerance=config.assessment_fit_tolerance,
        random_seed=config.random_seed,
    )
    choice = ModelChoice("pseudo_voigt", 1)
    assert next(item for item in recommendation.assessments if item.choice == choice).eligible
    decision = FinalRegionDecision(
        region.region_id, choice, "analyst_override", "Reviewed synthetic residual warning.",
        "test", "2026-09-05T00:00:00Z",
    )
    plan = ResolvedAnalysisPlan(
        2,
        profile,
        CandidateSet(region.bounds_cm1, inputs.selected_candidates, profile.discovery, inputs.record_ids),
        (region,),
        (recommendation,),
        (decision,),
        freeze_json_mapping({}),
        "a" * 64,
    )

    result = pipeline._run_staged_final_fits(
        records, records, config, plan, {region.region_id: inputs},
        progress_callback=None, cancel_check=None,
    )
    final = result.region_results[0]
    assert result.diagnostics["final_optimizer"] == {
        "fit_attempts": config.fit_attempts,
        "fit_maxfev": config.fit_maxfev,
        "fit_tolerance": 1e-12,
        "assessment_digest_reused": False,
    }
    # Final covariance is recomputed with the final budget, while the original
    # assessment still validates the input/model decision independently.
    assert pipeline._assessment_bundle_matches_current_inputs(
        plan, {region.region_id: inputs}, records, config
    )
    assert len(final.voltage_matrices) == 1
    matrix = final.voltage_matrices[0]
    assert len(final.fits) == 6 and all(fit.success for fit in final.fits)
    assert {fit.global_fit_id for fit in final.fits} == {matrix.matrix_id}
    assessment = next(item for item in final.recommendation.assessments if item.choice == choice)
    assert assessment.matrix_fit_provenance[0].assessment_input_sha256 == recommendation.assessment_input_sha256
    assert final.recommendation is recommendation
    assert final.final_fit_provenance[0].assessment_input_sha256 != recommendation.assessment_input_sha256
    assert final.final_fit_provenance[0].center_covariance is not None
    assert final.final_fit_provenance[0].center_covariance.values.shape == (6, 6)
    assert [slope.spot_id for slope in final.spot_slopes] == ["A", "B"]
    assert all(slope.status == "slope_included" for slope in final.spot_slopes)
    np.testing.assert_allclose([slope.slope for slope in final.spot_slopes], [0.2, -0.1], atol=0.003)
    assert final.slope_covariance is not None
    aggregate = final.aggregate_slopes[0]
    assert aggregate.method == "correlated_gls_spot_slopes"
    assert aggregate.valid_spot_count == 2 and aggregate.interval_95 is not None
    values = np.asarray([slope.slope for slope in final.spot_slopes])
    weights = np.linalg.solve(final.slope_covariance.values, np.ones(2))
    assert aggregate.mean_slope == pytest.approx(float(weights @ values / weights.sum()))


def test_native_intensity_mode_preserves_samples_and_baseline_units() -> None:
    from sers_core import pipeline

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
    )
    assert config.spectrum_normalization == "none"
    x = np.array([2200.0, 2200.7, 2201.3, 2202.0, 2202.6])
    y = np.array([10000.0, 10001.0, 10200.0, 10003.0, 10004.0])
    record = SpectralRecord(
        filepath="/synthetic/native.asc", datetime=datetime(2026, 1, 1),
        voltage=0.0, suffix=0, spot_folder="A", spot_letter="A",
        wavenumbers=x[::-1], intensities=y[::-1], metadata={},
    )
    with patch.object(pipeline, "background_match_normalize_records", side_effect=AssertionError("resampling")), patch.object(pipeline, "prepare_full_range_record", side_effect=AssertionError("normalization")):
        working = pipeline._prepare_staged_working_records(
            [record], config, profile, cancel_check=None,
        )[0]
    np.testing.assert_array_equal(working.wavenumbers, x)
    np.testing.assert_array_equal(working.intensities, y)
    np.testing.assert_array_equal(record.intensities, y[::-1])
    assert working.metadata["normalization"] == "none_native_intensity"
    baseline = ProjectBaselineProvider().estimate(
        working.wavenumbers, working.intensities,
        BaselineSpec(method="endpoint", parameters=freeze_json_mapping({}), context_pad_cm1=0.0, provider="project_endpoint", provider_version="project-endpoint/v1", irregular_grid_policy="uniform_baseline_interpolation"),
    )
    np.testing.assert_allclose(baseline.corrected + baseline.baseline, y)
    assert baseline.corrected[2] > 190.0
    assert pipeline._staged_preprocessing_provenance(config)["normalization"] == "none"


@pytest.mark.parametrize("stale_cache", (False, True))
def test_assessment_only_preserves_current_decisions_but_reassesses_stale_digest(
    stale_cache: bool,
) -> None:
    from sers_core import pipeline
    from sers_core.config import resolve_analysis_plan

    records, region, inputs = _task8_region_inputs()
    profile = built_in_acquisition_profile()
    profile = validate_acquisition_profile(replace(
        profile,
        discovery=replace(
            profile.discovery,
            baseline=BaselineSpec(
                method="endpoint",
                parameters=freeze_json_mapping({}),
                context_pad_cm1=25.0,
                provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
            challengers=replace(
                profile.discovery.challengers, enabled=False, methods=(),
            ),
        ),
    ))
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        verbose=False,
    )
    choice = ModelChoice("pseudo_voigt", 1)
    recommendation = replace(
        _no_eligible_recommendation(region.region_id, len(records)),
        status="recommended",
        recommendation=choice,
        assessments=tuple(
            replace(
                assessment,
                eligible=assessment.choice == choice,
                fit_status="fit_success" if assessment.choice == choice else "fit_failed",
                rejection_reasons=(),
                aicc=1.0 if assessment.choice == choice else None,
            )
            for assessment in _no_eligible_recommendation(
                region.region_id, len(records)
            ).assessments
        ),
    )
    decision = FinalRegionDecision(
        region.region_id, choice, "analyst_accept", None,
        "reviewer", "2026-09-01T00:00:00Z",
    )
    resolved = resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            region.bounds_cm1, inputs.selected_candidates, profile.discovery,
            inputs.record_ids, record_digests=record_content_digests(records),
        ),
        selected_regions=(region,),
        recommendations=(recommendation,),
        partial_decisions=(decision,),
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
    ))
    working = pipeline._prepare_staged_working_records(
        records, config, profile, cancel_check=None,
    )
    region_inputs = pipeline._build_staged_region_inputs(
        working, resolved, pipeline.ProjectBaselineProvider(), cancel_check=None,
    )
    digest = build_region_assessment_scope(
        region, region_inputs[region.region_id], profile,
        {record.filepath: record for record in working},
        random_seed=config.random_seed,
        fit_attempts=config.assessment_fit_attempts,
        fit_tolerance=config.assessment_fit_tolerance,
        fit_maxfev=config.assessment_fit_maxfev,
    )[2]
    resolved = resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=resolved.candidates,
        selected_regions=resolved.selected_regions,
        recommendations=(replace(
            recommendation, assessment_input_sha256="f" * 64 if stale_cache else digest,
        ),),
        partial_decisions=(decision,),
        preprocessing_provenance=resolved.preprocessing_provenance,
    ))

    result = run_analysis_on_records(records, config, resolved, assessment_only=True)

    assert result.plan is None
    assert result.draft is not None
    assert result.draft.lifecycle == ("assessed" if stale_cache else "assessed")
    assert not result.region_results
    assert result.diagnostics["fit_count"] == 0
    # An exact digest without matching per-matrix provenance is not reusable.
    assert result.draft.partial_decisions == ()
    assert result.draft.recommendations[0].assessment_input_sha256 == digest
    assert result.draft.recommendations[0].assessments[0].fit_status in {"fit_success", "fit_failed"}


@pytest.mark.parametrize("corrections", [False, True])
def test_combination_precedes_discovery_and_replays(corrections: bool) -> None:
    # Given
    from sers_core import pipeline
    from sers_core.spot_combination import build_spot_combination_spec, combine_spot_records, spot_record_id
    x = np.linspace(2200., 2280., 401)
    records = [SpectralRecord(
        f"C:/fixture/combined/{spot}_{voltage}.asc", None, voltage, 0,
        "combined", spot, x.copy(),
        2. + .01 * (x - 2200.) + amplitude * np.exp(-.5 * ((x - 2240. - voltage) / 2.) ** 2),
        {"is_voltage_applied": True, "voltage_kind": "applied"},
    ) for voltage in (-1., 0., 1.) for spot, amplitude in (("A", 4.), ("B", 7.))]
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir="C:/fixture/combined", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            spectrum_normalization="minmax" if corrections else "none",
                            despike_enabled=corrections, endpoint_leveling_enabled=corrections)
    ids = sorted({spot_record_id(r) for r in records})
    spec = build_spot_combination_spec(records, ids)
    raw = combine_spot_records(records, ids)
    expected = pipeline._prepare_staged_working_records(list(raw), config, config.acquisition_profile, cancel_check=None)
    # When
    result = run_analysis_on_records(records, config, spot_combination=spec)
    assert result.draft is not None
    replay = run_analysis_on_records(records, config, analysis_plan_from_dict(json.loads(json.dumps(analysis_plan_to_dict(result.draft)))))
    # Then
    assert tuple(r.filepath for r in result.source_records) == tuple(r.filepath for r in records)
    assert tuple(r.filepath for r in result.raw_records) == tuple(r.filepath for r in raw)
    assert tuple(r.filepath for r in replay.raw_records) == tuple(r.filepath for r in raw)
    for actual, reference in zip(result.records, expected, strict=True):
        np.testing.assert_array_equal(actual.intensities, reference.intensities)
    assert result.draft.candidates.record_digests == record_content_digests(list(raw))
    assert set(result.draft.candidates.record_ids) == {r.filepath for r in raw}


def test_combination_rejects_changed_source_plan() -> None:
    # Given
    from sers_core.spot_combination import build_spot_combination_spec, spot_record_id
    x = np.linspace(2200., 2280., 401)
    records = [SpectralRecord(f"C:/fixture/stale/{spot}.asc", None, 0., 0, "stale", spot,
                              x.copy(), np.exp(-.5 * ((x - 2240.) / 2.) ** 2), {}) for spot in ("A", "B")]
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(base_dir="C:/fixture/stale", acquisition_profile=profile,
                            acquisition_profile_sha256=acquisition_profile_sha256(profile),
                            profile_source_kind="built_in", profile_base_id=profile.profile_id,
                            spectrum_normalization="none")
    spec = build_spot_combination_spec(records, [spot_record_id(r) for r in records])
    discovered = run_analysis_on_records(records, config, spot_combination=spec)
    changed = [replace(records[0], intensities=records[0].intensities + .1), records[1]]
    # When / Then
    with pytest.raises(ValueError, match="source|stale"):
        run_analysis_on_records(changed, config, discovered.draft)
