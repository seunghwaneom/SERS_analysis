from __future__ import annotations

from dataclasses import replace
import importlib
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np
import pytest
from scipy.special import gammaincc

from sers_core.config import (
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
)
from sers_core.types import (
    AnalysisResult,
    AggregateSlopeResult,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    GalleryBuildResult,
    GalleryManifestEntry,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakComponentFit,
    RegionAnalysisResult,
    SelectedRegion,
    SpectralRecord,
    SpotSlopeResult,
    VoltageMatrixExclusion,
    VoltageMatrixInputError,
    VoltageMatrixQCCell,
    VoltageMatrixRow,
    VoltageSetMatrix,
)


def test_global_presentation_payload_orders_qc_evidence_spot_and_aggregate_sections() -> None:
    from sers_local_gui.analysis_assessment import build_global_presentation_payload

    payload = build_global_presentation_payload(_global_payload_result(), generation=7)
    assert tuple(section.key for section in payload.sections) == (
        "workflow-status",
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-summary",
        "aggregate-slope-summary",
    )


def test_presentation_lists_only_images_rendered_for_each_region() -> None:
    from sers_local_gui.analysis_rendering import build_global_presentation_payload

    result = _multi_region_assessed_result()
    first = ("region-1", "voltage-matrix-qc")
    missing = ("region-1", "representative-fit-residual")
    second = ("region-2", "global-model-evidence")
    stale = ("region-2", "global-fit-voltage-set")
    gallery = GalleryBuildResult(
        "complete",
        {first: Figure(), second: Figure()},
        (
            GalleryManifestEntry(*first, True, True),
            GalleryManifestEntry(*missing, False, False),
            GalleryManifestEntry(*second, True, True),
            GalleryManifestEntry(*stale, False, True),
        ),
        (),
    )
    payload = build_global_presentation_payload(replace(result, gallery_result=gallery))

    assert payload.regions[0].figure_keys == (first,)
    assert payload.regions[1].figure_keys == (second,)
    assert payload.figure_names == (first[1], second[1])
    assert missing not in payload.figure_keys
    assert stale not in payload.figure_keys


@pytest.mark.parametrize("present, rendered", [(True, True), (True, False), (False, True), (False, False)])
def test_presentation_includes_only_rendered_joint_keys(present, rendered) -> None:
    from sers_local_gui.analysis_rendering import build_global_presentation_payload

    result = _multi_region_assessed_result()
    keys = (("all-regions", "joint-component-overlay"),
            ("all-regions", "joint-center-voltage"))
    figures = {key: Figure() for key in keys} if present else {}
    gallery = GalleryBuildResult(
        "complete", figures,
        tuple(GalleryManifestEntry(*key, False, rendered) for key in keys), (),
    )
    try:
        payload = build_global_presentation_payload(replace(result, gallery_result=gallery))
        assert payload.figure_keys == (keys if present and rendered else ())
        assert tuple(region.region_id for region in payload.regions) == ("region-1", "region-2")
        assert all(not region.figure_keys for region in payload.regions)
    finally:
        for figure in figures.values():
            figure.clear()


def test_global_presentation_payload_covers_every_locked_state_and_exclusion_count() -> None:
    from sers_local_gui.analysis_assessment import build_global_presentation_payload

    result = _global_payload_result()
    payload = build_global_presentation_payload(result, generation=11)
    assert payload.generation == 11
    assert payload.operation_status == "ready"
    assert payload.regions[0].exclusion_count == 1
    assert payload.regions[0].assessment_input_sha256 == "a" * 64
    assert payload.regions[0].matrix_refs == (("b" * 64, "c" * 64),)
    assert {item.status for item in payload.sections[1].items} == {"global_eligible"}
    assert {item.status for item in payload.sections[3].items} == {
        "slope_included",
        "slope_ineligible_insufficient_voltage",
    }
    assert {item.status for item in payload.sections[4].items} == {
        "aggregate_slope_available",
        "aggregate_slope_ci_unavailable",
    }
    recommendation = result.region_results[0].recommendation
    for decision_status in ("recommended", "ambiguous", "no_eligible_model"):
        changed_recommendation = replace(
            recommendation,
            status=decision_status,
            recommendation=(
                recommendation.recommendation
                if decision_status != "no_eligible_model"
                else None
            ),
        )
        changed = replace(
            result,
            region_results=(
                replace(
                    result.region_results[0],
                    recommendation=changed_recommendation,
                ),
            ),
        )
        assert build_global_presentation_payload(changed).regions[0].decision_status == decision_status

    matrix = result.region_results[0].voltage_matrices[0]
    insufficient = replace(
        matrix,
        status="global_ineligible_insufficient_voltage",
    )
    failed = replace(
        matrix,
        matrix_input_sha256=None,
        status="input_integrity_error",
        input_errors=(
            VoltageMatrixInputError(
                matrix.canonical_parent,
                "record-a",
                "voltage",
                "fixture input failure",
            ),
        ),
    )
    for changed_matrix, expected_status in (
        (insufficient, "global_ineligible_insufficient_voltage"),
        (failed, "input_integrity_error"),
    ):
        changed = replace(
            result,
            region_results=(
                replace(
                    result.region_results[0],
                    voltage_matrices=(changed_matrix,),
                ),
            ),
        )
        matrix_items = build_global_presentation_payload(changed).sections[1].items
        assert tuple(item.status for item in matrix_items) == (expected_status,)

    for operation in (
        "peak_selection_required",
        "unsupported_selection",
        "running",
        "failed",
        "cancelled",
        "stale_discarded",
    ):
        changed = replace(
            result,
            region_results=(
                replace(
                    result.region_results[0],
                    recommendation=replace(
                        recommendation,
                        assessment_operation=operation,
                        assessment_input_sha256=None,
                    ),
                ),
            ),
        )
        assert build_global_presentation_payload(changed).operation_status == operation


class _Variable:
    def __init__(self) -> None:
        self.value = ""

    def set(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value


class _Widget:
    def __init__(self) -> None:
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class _Canvas:
    def __init__(self) -> None:
        self.draw_count = 0
        self.widget = _Widget()

    def draw_idle(self) -> None:
        self.draw_count += 1

    def get_tk_widget(self) -> _Widget:
        return self.widget


def _visualization():
    module = importlib.import_module("sers_local_gui.analysis_visualization")
    visualization = module.AnalysisVisualization.__new__(
        module.AnalysisVisualization
    )
    visualization.figure = Figure(figsize=(7.2, 3.7), dpi=100)
    visualization.canvas = _Canvas()
    visualization.title_var = _Variable()
    visualization.summary_var = _Variable()
    visualization._closed = False
    return visualization


def _record(name: str, offset: float) -> SpectralRecord:
    wavenumbers = np.linspace(2100.0, 2300.0, 121)
    intensities = (
        0.08
        + offset
        + np.exp(-0.5 * ((wavenumbers - 2230.0) / 4.0) ** 2)
    )
    return SpectralRecord(
        filepath=name,
        datetime=None,
        voltage=offset,
        suffix=0,
        spot_folder="spot-a",
        spot_letter="a",
        wavenumbers=wavenumbers,
        intensities=intensities,
    )


def _discovered_result() -> AnalysisResult:
    profile = built_in_acquisition_profile()
    candidate = PeakCandidate(
        candidate_id="candidate-1",
        center_cm1=2230.0,
        prominence=0.92,
        width_cm1=8.0,
        support_record_count=2,
        total_record_count=2,
        support_fraction=1.0,
        observations=(),
        flags=("baseline_sensitive",),
    )
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(candidate,),
        config=profile.discovery,
        record_ids=("sample-a.asc", "sample-b.asc"),
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidates,
        preprocessing_provenance={},
    )
    records = [_record("sample-a.asc", 0.0), _record("sample-b.asc", 0.12)]
    return AnalysisResult(
        records=records,
        raw_records=records,
        draft=draft,
        plan=None,
        region_results=[],
        diagnostics={},
    )


def _assessed_result() -> AnalysisResult:
    discovered = _discovered_result()
    assert discovered.draft is not None
    region = SelectedRegion(
        region_id="region-1",
        bounds_cm1=(2210.0, 2250.0),
        candidate_ids=("candidate-1",),
        selection_origin="automatic",
        rationale="Candidate-centered test region.",
    )
    recommended = ModelChoice("pseudo_voigt", 1)
    alternative = ModelChoice("asymmetric_pseudo_voigt", 1)
    choices = (
        (recommended, 20.5, 0.8, True, ()),
        (alternative, 24.0, 1.0, False, ("residual_autocorrelation",)),
    )
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=recommended,
        assessments=tuple(
            ModelAssessment(
                choice=choice,
                record_count=2,
                n_points=80,
                n_parameters=choice.component_count * 4,
                neg2_log_likelihood=12.0,
                aic=aicc - 0.5,
                aicc=aicc,
                bic=aicc + 1.0,
                chi2=(
                    float(80 - choice.component_count * 4) * reduced_chi2
                    if reduced_chi2 is not None
                    else None
                ),
                chi2_dof=(
                    80 - choice.component_count * 4
                    if reduced_chi2 is not None
                    else None
                ),
                reduced_chi2=reduced_chi2,
                chi2_p_value=(
                    float(
                        gammaincc(
                            (80 - choice.component_count * 4) / 2.0,
                            (80 - choice.component_count * 4)
                            * reduced_chi2
                            / 2.0,
                        )
                    )
                    if reduced_chi2 is not None
                    else None
                ),
                covariance_condition=8.0,
                eligible=True,
                fit_status="fit_success",
                warning_codes=rejection_reasons,
                rejection_reasons=(),
                residuals=(),
            )
            for choice, aicc, reduced_chi2, eligible, rejection_reasons in choices
        ),
        rationale="AICc and BIC agree on the single-peak model.",
        assessment_input_sha256="a" * 64,
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=discovered.draft.acquisition_profile,
        candidates=discovered.draft.candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=discovered.draft.preprocessing_provenance,
    )
    return AnalysisResult(
        records=discovered.records,
        raw_records=discovered.raw_records,
        draft=draft,
        plan=None,
        region_results=[],
        diagnostics={},
    )


def _selected_result() -> AnalysisResult:
    discovered = _discovered_result()
    assert discovered.draft is not None
    draft = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=discovered.draft.acquisition_profile,
        candidates=discovered.draft.candidates,
        selected_regions=(
            SelectedRegion(
                region_id="region-1",
                bounds_cm1=(2210.0, 2250.0),
                candidate_ids=("candidate-1",),
                selection_origin="automatic",
                rationale="Committed candidate evidence.",
            ),
        ),
        preprocessing_provenance=discovered.draft.preprocessing_provenance,
    )
    return AnalysisResult(
        records=discovered.records,
        raw_records=discovered.raw_records,
        draft=draft,
        plan=None,
        region_results=[],
        diagnostics={},
    )


def _multi_region_assessed_result() -> AnalysisResult:
    first = _assessed_result()
    assert first.draft is not None
    assert first.draft.candidates is not None
    first_candidate = first.draft.candidates.candidates[0]
    second_candidate = replace(
        first_candidate,
        candidate_id="candidate-2",
        center_cm1=2260.0,
    )
    candidates = replace(
        first.draft.candidates,
        candidates=(first_candidate, second_candidate),
    )
    first_region = first.draft.selected_regions[0]
    second_region = replace(
        first_region,
        region_id="region-2",
        bounds_cm1=(2240.0, 2280.0),
        candidate_ids=("candidate-2",),
    )
    first_recommendation = first.draft.recommendations[0]
    second_recommendation = replace(
        first_recommendation,
        region_id="region-2",
        assessments=tuple(
            replace(
                assessment,
                aicc=(30.0, 31.0)[index],
            )
            for index, assessment in enumerate(first_recommendation.assessments)
        ),
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=first.draft.acquisition_profile,
        candidates=candidates,
        selected_regions=(first_region, second_region),
        recommendations=(first_recommendation, second_recommendation),
        preprocessing_provenance=first.draft.preprocessing_provenance,
    )
    return replace(first, draft=draft)


def _final_result_with_numeric_string_rmse() -> AnalysisResult:
    assessed = _assessed_result()
    assert assessed.draft is not None
    x_values = np.linspace(2210.0, 2250.0, 81)
    fitted_y = np.exp(-0.5 * ((x_values - 2230.0) / 4.0) ** 2)
    region = assessed.draft.selected_regions[0]
    recommendation = assessed.draft.recommendations[0]
    choice = recommendation.recommendation
    assert choice is not None
    fit = FitResult(
        filepath="sample-a.asc",
        region_id=region.region_id,
        region_bounds_cm1=region.bounds_cm1,
        model_family="pseudo_voigt",
        components=(
            PeakComponentFit(
                component_id="component-1",
                candidate_id="candidate-1",
                height=1.0,
                center_cm1=2230.0,
                sigma_cm1=4.0,
                eta=0.5,
                asymmetry=None,
                fwhm_cm1=8.0,
                standard_errors=(),
            ),
        ),
        parameter_order=(),
        covariance=None,
        success=True,
        error=None,
        x_roi=x_values,
        y_roi=fitted_y + 0.02,
        fitted_y=fitted_y,
        rmse="0.02",
    )
    decision = FinalRegionDecision(
        region_id=region.region_id,
        choice=choice,
        origin="cli_plan",
        override_reason=None,
        decided_by="test",
        decided_at="2026-09-03T00:00:00Z",
    )
    plan = resolve_analysis_plan(
        build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=assessed.draft.acquisition_profile,
            candidates=assessed.draft.candidates,
            selected_regions=(region,),
            recommendations=(recommendation,),
            partial_decisions=(decision,),
            preprocessing_provenance=assessed.draft.preprocessing_provenance,
        )
    )
    return replace(
        assessed,
        draft=None,
        plan=plan,
        region_results=[
            RegionAnalysisResult(
                region=region,
                recommendation=recommendation,
                final_decision=decision,
                fits=[fit],
                summaries={},
            )
        ],
    )


def _global_payload_result() -> AnalysisResult:
    result = _final_result_with_numeric_string_rmse()
    region_result = result.region_results[0]
    matrix_id = "b" * 64
    matrix = VoltageSetMatrix(
        matrix_id=matrix_id,
        matrix_input_sha256="c" * 64,
        region_id=region_result.region.region_id,
        region_bounds_cm1=region_result.region.bounds_cm1,
        canonical_parent="c:/fixture/spot-a",
        selected_candidate_ids=("candidate-1",),
        rows=(
            VoltageMatrixRow(
                matrix_id,
                "A",
                0.0,
                "record-a",
                "c:/fixture/spot-a/a.asc",
                "included_global",
            ),
        ),
        exclusions=(
            VoltageMatrixExclusion(
                region_result.region.region_id,
                "c:/fixture/spot-a",
                "missing-1",
                "excluded_missing_record",
                "missing cohort reference",
            ),
        ),
        qc_cells=(VoltageMatrixQCCell(matrix_id, "A", 0.0, "observed", ("record-a",)),),
        status="global_eligible",
        input_errors=(),
        x=np.array([[2230.0]]),
        y=np.array([[1.0]]),
        sigma=np.array([[0.1]]),
        active_mask=np.array([[True]]),
    )
    interval_type = "local-linear correlated-covariance 95% interval"
    spot_slopes = (
        SpotSlopeResult(
            region_result.region.region_id,
            matrix_id,
            "pseudo_voigt_1",
            "candidate-1",
            "component-1",
            "A",
            "slope_included",
            "correlated_gls",
            3,
            0.8,
            0.1,
            (0.6, 1.0),
            interval_type,
        ),
        SpotSlopeResult(
            region_result.region.region_id,
            matrix_id,
            "pseudo_voigt_1",
            "candidate-1",
            "component-1",
            "B",
            "slope_ineligible_insufficient_voltage",
            "descriptive_ols",
            2,
            uncertainty_unavailable_reason="fewer_than_three_distinct_voltages",
        ),
    )
    aggregate_slopes = (
        AggregateSlopeResult(
            region_result.region.region_id,
            "candidate-1",
            "component-1",
            "aggregate_slope_available",
            "correlated_gls_spot_slopes",
            2,
            2,
            0.75,
            0.08,
            (0.59, 0.91),
            interval_type,
            between_spot_sd=0.05,
        ),
        AggregateSlopeResult(
            region_result.region.region_id,
            "candidate-2",
            "component-2",
            "aggregate_slope_ci_unavailable",
            "descriptive_spot_mean",
            1,
            2,
            mean_slope=0.55,
            uncertainty_unavailable_reason="correlated_covariance_unavailable",
        ),
    )
    figure_names = (
        "voltage-matrix-qc",
        "global-model-evidence",
        "spot-slope-small-multiples",
        "aggregate-slope-forest",
        "representative-fit-residual",
        "global-fit-voltage-set",
    )
    gallery = GalleryBuildResult(
        "complete",
        {},
        tuple(
            GalleryManifestEntry(
                region_result.region.region_id,
                name,
                index < 4,
                False,
            )
            for index, name in enumerate(figure_names)
        ),
        (),
    )
    return replace(
        result,
        region_results=(
            replace(
                region_result,
                voltage_matrices=(matrix,),
                spot_slopes=spot_slopes,
                aggregate_slopes=aggregate_slopes,
            ),
        ),
        gallery_result=gallery,
    )


def test_empty_view_explains_the_next_analysis_action() -> None:
    # Given: a new staged workflow with no published analysis result.
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    visualization = _visualization()

    # When: the analysis canvas renders the initial workflow state.
    view = visualization.render(None, draft, frozenset(), ())

    # Then: a composed empty state explains the next concrete action.
    assert view.mode == "empty"
    assert visualization.title_var.get() == "Analysis canvas"
    assert "choose a spectra folder" in visualization.summary_var.get().lower()
    assert any(
        "Discover spectra" in text.get_text()
        for axis in visualization.figure.axes
        for text in axis.texts
    )
    assert visualization.canvas.draw_count == 1


def test_discovery_view_renders_spectra_and_candidate_markers() -> None:
    # Given: two processed spectra and one published discovery candidate.
    result = _discovered_result()
    assert result.draft is not None
    visualization = _visualization()

    # When: the discovery result is rendered beside the workflow controls.
    view = visualization.render(result, result.draft, frozenset(), ())

    # Then: spectra and labeled candidate evidence share one readable axis.
    axis = visualization.figure.axes[0]
    labels = [line.get_label() for line in axis.lines]
    assert view.mode == "discovered"
    assert "sample-a.asc" in labels
    assert "sample-b.asc" in labels
    assert "candidate-1" in labels
    assert axis.get_xlabel() == "Raman shift (cm⁻¹)"
    assert "1 candidate" in visualization.summary_var.get()


def test_discovery_view_explains_preprocessing_and_peak_threshold() -> None:
    # Given: a discovered candidate from the working, staged preprocessing path.
    result = _discovered_result()
    assert result.draft is not None
    result = replace(result, draft=replace(result.draft, preprocessing_provenance={
        "normalization": "background_match", "despike": {"enabled": True},
    }))
    visualization = _visualization()

    # When: discovery evidence is rendered with the candidate marker.
    view = visualization.render(result, result.draft, frozenset(), ())
    axis = visualization.figure.axes[0]

    # Then: visible artist/text state names the data basis and detection method,
    # rather than presenting an unexplained peak marker.
    assert "candidate-1" in [line.get_label() for line in axis.lines]
    rendered_text = " ".join(
        (
            view.title,
            visualization.summary_var.get(),
            axis.get_xlabel(),
            axis.get_ylabel(),
            *(text.get_text() for text in axis.texts),
            *(text.get_text() for text in visualization.figure.texts),
        )
    ).lower()
    for token in (
        "working",
        "despiked",
        "background-matched",
        "local",
        "arpls",
        "correction",
        "first-difference",
        "mad",
        "detection-only",
        "smoothing",
        "prominence",
        "3x",
        "sigma",
    ):
        assert token in rendered_text


def test_discovery_view_reports_effective_background_only_policy_for_saved_smoothing() -> None:
    result = _discovered_result()
    profile = result.draft.acquisition_profile
    profile = replace(profile, discovery=replace(profile.discovery, smoothing_window_cm1=12.0))
    draft = replace(result.draft, acquisition_profile=profile, preprocessing_provenance={
        "normalization": "minmax", "despike": {"enabled": True},
        "discovery_execution": {
            "signal_policy": "background_only/v1", "normalization": "none",
            "primary_records": [
                {"record_id": record.filepath, "despike": {"enabled": False}}
                for record in result.records
            ],
        },
    })
    result = replace(result, draft=draft)
    visualization = _visualization()
    try:
        view = visualization.render(result, draft, frozenset(), ())
        assert "native intensity (no normalization)" in view.summary
        assert "not despiked" in view.summary
        assert "smoothing (none)" in view.summary
        assert "Savitzky-Golay" not in view.summary
    finally:
        visualization.figure.clear()


def test_discovery_view_marks_pending_multi_peak_group_before_region_commit() -> None:
    result = _discovered_result()
    assert result.draft is not None
    candidates = result.draft.candidates
    assert candidates is not None
    second_candidate = replace(
        candidates.candidates[0],
        candidate_id="candidate-2",
        center_cm1=2254.0,
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=result.draft.acquisition_profile,
        candidates=replace(
            candidates,
            candidates=(*candidates.candidates, second_candidate),
        ),
        preprocessing_provenance=result.draft.preprocessing_provenance,
    )
    visualization = _visualization()

    visualization.render(
        replace(result, draft=draft),
        draft,
        frozenset(),
        (("candidate-1", "candidate-2"),),
    )
    axis = visualization.figure.axes[0]

    assert any("multi-peak group M1" in text.get_text() for text in axis.texts)
    assert axis.patches
    assert {"candidate-1", "candidate-2"}.issubset(
        {line.get_label() for line in axis.lines}
    )


def test_working_view_plots_baseline_corrected_discovery_evidence() -> None:
    result = _discovered_result()
    assert result.draft is not None
    corrected_x = np.linspace(2200.0, 2280.0, 81)
    corrected_a = np.exp(-0.5 * ((corrected_x - 2230.0) / 4.0) ** 2)
    corrected_b = 0.8 * corrected_a
    raw_records = [
        replace(
            record,
            intensities=100.0 + 0.5 * (record.wavenumbers - 2100.0),
        )
        for record in result.raw_records
    ]
    result = replace(
        result,
        raw_records=raw_records,
        diagnostics={
            "discovery_plot_evidence": (
                {
                    "record_id": "sample-a.asc",
                    "x": corrected_x,
                    "corrected": corrected_a,
                },
                {
                    "record_id": "sample-b.asc",
                    "x": corrected_x,
                    "corrected": corrected_b,
                },
            )
        },
    )
    visualization = _visualization()

    visualization.render(result, result.draft, frozenset(), ())
    working_axis = visualization.figure.axes[0]
    assert working_axis.get_ylabel() == "Display-normalized intensity + offset"
    assert any(text.get_text() == "Display-normalized intensity + offset" for text in working_axis.texts)
    working_line = next(
        line for line in working_axis.lines if line.get_label() == "sample-a.asc"
    )
    working_marker = next(
        line for line in working_axis.lines if line.get_label() == "candidate-1"
    )
    working_x = np.asarray(working_line.get_xdata(), dtype=float).copy()
    working_y = np.asarray(working_line.get_ydata(), dtype=float).copy()
    marker_x = np.asarray(working_marker.get_xdata(), dtype=float).copy()

    visualization.set_evidence_basis("raw")
    raw_axis = visualization.figure.axes[0]
    assert raw_axis.get_ylabel() == "Raw intensity (units unknown)"
    raw_line = next(
        line for line in raw_axis.lines if line.get_label() == "sample-a.asc"
    )
    raw_marker = next(
        line for line in raw_axis.lines if line.get_label() == "candidate-1"
    )

    assert np.array_equal(working_x, corrected_x)
    assert np.allclose(working_y, corrected_a / np.max(corrected_a))
    assert np.array_equal(
        raw_line.get_xdata(),
        raw_records[0].wavenumbers,
    )
    assert np.array_equal(
        raw_line.get_ydata(),
        raw_records[0].intensities,
    )
    assert np.array_equal(raw_marker.get_xdata(), marker_x)


def test_fitted_warning_remains_visible_without_covariance() -> None:
    result = _assessed_result()
    recommendation = result.draft.recommendations[0]
    warned = replace(
        recommendation.assessments[1], fit_status="fit_success", eligible=False,
        rejection_reasons=("ill_conditioned_covariance",),
        warning_codes=("ill_conditioned_covariance",),
    )
    draft = replace(result.draft, recommendations=(replace(
        recommendation, assessments=(recommendation.assessments[0], warned),
    ),))
    from sers_local_gui.analysis_assessment import build_global_presentation_payload

    payload = build_global_presentation_payload(replace(result, draft=draft))
    item = payload.sections[2].items[1]
    assert item.status == "fitted_warning"
    assert dict(item.values)["covariance_available"] is False
    assert item.diagnostics and "ill_conditioned_covariance" not in item.diagnostics


def test_assessment_view_compares_models_and_highlights_recommendation() -> None:
    # Given: an assessed region with one recommended and one rejected model.
    result = _assessed_result()
    assert result.draft is not None
    visualization = _visualization()

    # When: the assessed draft is rendered.
    view = visualization.render(result, result.draft, frozenset({"candidate-1"}), ())

    # Then: AICc bars compare choices and explicitly classify peak multiplicity.
    axis = visualization.figure.axes[0]
    labels = [tick.get_text() for tick in axis.get_yticklabels()]
    colors = {patch.get_facecolor() for patch in axis.patches}
    assert view.mode == "assessed"
    assert labels == [
        "pseudo voigt / single peak",
        "asymmetric pseudo voigt / single peak",
    ]
    assert [patch.get_width() for patch in axis.patches] == [0.0, 3.5]
    assert "ΔAICc" in axis.get_xlabel()
    assert axis.get_xlim()[1] >= 5.5
    assert any(
        np.allclose(np.asarray(line.get_xdata(), dtype=float), (2.0, 2.0))
        for line in axis.lines
    )
    assert len(colors) == 2
    assert any(
        "recommended" in text.get_text().lower()
        for text in (*axis.texts, *visualization.figure.texts)
    )
    assert any("fitted_warning" in text.get_text() for text in axis.texts)
    assert sum("ΔAICc=" in text.get_text() for text in axis.texts) == 2
    assert sum("BIC=" in text.get_text() for text in axis.texts) == 2
    assert sum("χ²ν=" in text.get_text() for text in axis.texts) == 2
    assert visualization.summary_var.get() == (
        "AICc and BIC agree on the single-peak model. "
        "pseudo voigt / single peak: χ²ν 0.80, "
        f"p {float(gammaincc(38.0, 30.4)):.3f}."
    )


@pytest.mark.parametrize("component_count", (2, 3, 5))
@pytest.mark.parametrize("status", ("recommended", "review_required_no_finite_aicc"))
def test_assessment_view_displays_actual_component_count(component_count: int, status: str) -> None:
    result = _assessed_result()
    draft = result.draft
    assert draft is not None and draft.candidates is not None
    candidates = tuple(
        replace(draft.candidates.candidates[0], candidate_id=f"candidate-{index + 1}",
                center_cm1=2215.0 + 5.0 * index)
        for index in range(component_count)
    )
    assessments = tuple(
        replace(item, choice=ModelChoice(item.choice.family, count),
                eligible=(status != "recommended" or (count == component_count and item.choice.family == "pseudo_voigt")),
                fit_status=("fit_success" if status != "recommended" or (count == component_count and item.choice.family == "pseudo_voigt") else "fit_failed"),
                aicc=None if status != "recommended" else item.aicc + 10 * (component_count - count),
                warning_codes=())
        for count in range(1, component_count + 1)
        for item in draft.recommendations[0].assessments
    )
    recommendation = replace(
        draft.recommendations[0], status=status, assessments=assessments,
        recommendation=ModelChoice("pseudo_voigt", component_count) if status == "recommended" else None,
        rationale="The candidate pool supports this fitted component count.",
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=draft.acquisition_profile,
        candidates=replace(draft.candidates, candidates=candidates),
        selected_regions=(replace(draft.selected_regions[0],
                                  candidate_ids=tuple(item.candidate_id for item in candidates)),),
        recommendations=(recommendation,),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    visualization = _visualization()
    try:
        view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
        assert len(visualization.figure.axes[0].get_yticklabels()) == 2 * component_count
        assert [tick.get_text() for tick in visualization.figure.axes[0].get_yticklabels()][-2:] == [
            f"pseudo voigt / multi-peak ({component_count} components)",
            f"asymmetric pseudo voigt / multi-peak ({component_count} components)",
        ]
        if status == "recommended":
            assert f"multi-peak suspected ({component_count} components)" in view.summary
        else:
            assert view.presentation.regions[0].decision_status == "review_required_no_finite_aicc"
    finally:
        visualization.figure.clear()


def test_recommendation_near_tie_warning_is_reported_without_blocking_choice() -> None:
    result = _assessed_result()
    recommendation = replace(result.draft.recommendations[0],
                             warning_codes=("aicc_near_tie",))
    draft = replace(result.draft, recommendations=(recommendation,))
    visualization = _visualization()
    view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
    assert view.presentation.regions[0].decision_status == "recommended"
    assert recommendation.warning_codes == ("aicc_near_tie",)
    assert "AICc" in view.summary


def test_assessment_view_consumes_published_payload_without_recomputing() -> None:
    from sers_local_gui.analysis_assessment import build_global_presentation_payload

    result = _assessed_result()
    assert result.draft is not None
    module = importlib.import_module("sers_local_gui.analysis_visualization")
    payload = build_global_presentation_payload(result, generation=19)
    evidence = next(
        section
        for section in payload.sections
        if section.key == "global-model-evidence"
    )
    replacement_items = tuple(
        replace(
            item,
            label=f"payload label {index}",
            status=f"payload status {index}",
            summary=f"payload metrics {index}",
            values=(("delta_aicc", (11.25, 18.5)[index]), ("aicc_available", True)),
        )
        for index, item in enumerate(evidence.items)
    )
    published = replace(
        payload,
        sections=tuple(
            replace(section, items=replacement_items)
            if section.key == evidence.key
            else section
            for section in payload.sections
        ),
        regions=(
            replace(
                payload.regions[0],
                decision_summary="payload decision summary",
                assessment_axis_max=29.0,
            ),
        ),
    )
    visualization = _visualization()

    with patch.object(module, "build_global_presentation_payload", return_value=published):
        visualization.render(result, result.draft, frozenset(), (), generation=19)

    axis = visualization.figure.axes[0]
    assert [patch.get_width() for patch in axis.patches] == [11.25, 18.5]
    assert [tick.get_text() for tick in axis.get_yticklabels()] == [
        "payload label 0",
        "payload label 1",
    ]
    assert [text.get_text() for text in axis.texts] == [
        "payload status 0\npayload metrics 0",
        "payload status 1\npayload metrics 1",
    ]
    assert axis.get_xlim()[1] == 29.0
    assert visualization.summary_var.get() == "payload decision summary"


def test_assessment_view_marks_unavailable_aicc_as_not_ranked() -> None:
    result = _assessed_result()
    assert result.draft is not None
    recommendation = result.draft.recommendations[0]
    unavailable_choice = recommendation.assessments[-1].choice
    assessments = tuple(
        replace(
            assessment,
            n_points=assessment.n_parameters + 1,
            aicc=None,
            eligible=True,
            warning_codes=("aicc_undefined",),
            rejection_reasons=(),
        )
        if assessment.choice == unavailable_choice
        else assessment
        for assessment in recommendation.assessments
    )
    draft = replace(
        result.draft,
        recommendations=(replace(recommendation, assessments=assessments),),
    )
    visualization = _visualization()

    visualization.render(result, draft, frozenset({"candidate-1"}), ())

    axis = visualization.figure.axes[0]
    unavailable_bar = axis.patches[-1]
    unavailable_text = axis.texts[-1].get_text()
    assert unavailable_bar.get_width() > 0.0
    assert unavailable_bar.get_hatch()
    assert "AICc unavailable" in unavailable_text
    assert assessments[-1].n_points == assessments[-1].n_parameters + 1
    assert "ΔAICc=" not in unavailable_text


def test_assessment_view_does_not_blame_roi_size_for_other_aicc_failures() -> None:
    result = _assessed_result()
    assert result.draft is not None
    recommendation = result.draft.recommendations[0]
    unavailable_choice = recommendation.assessments[-1].choice
    assessments = tuple(
        replace(
            assessment,
            aicc=None,
            eligible=True,
            warning_codes=("aicc_undefined",),
            rejection_reasons=(),
        )
        if assessment.choice == unavailable_choice
        else assessment
        for assessment in recommendation.assessments
    )
    draft = replace(
        result.draft,
        recommendations=(replace(recommendation, assessments=assessments),),
    )
    visualization = _visualization()

    visualization.render(result, draft, frozenset({"candidate-1"}), ())

    unavailable_text = visualization.figure.axes[0].texts[-1].get_text()
    assert "AICc unavailable" in unavailable_text
    assert "too few ROI points" not in unavailable_text


def test_assessment_view_shows_fitting_failure_and_region_reselection() -> None:
    result = _assessed_result()
    recommendation = result.draft.recommendations[0]
    failed = replace(recommendation, status="fit_failed", recommendation=None,
        assessments=tuple(replace(item, eligible=False, fit_status="fit_failed",
                                  warning_codes=(), rejection_reasons=())
                          for item in recommendation.assessments))
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=result.draft.acquisition_profile,
        candidates=result.draft.candidates, selected_regions=result.draft.selected_regions,
        recommendations=(failed,), preprocessing_provenance=result.draft.preprocessing_provenance,
    )
    visualization = _visualization()
    view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
    assert view.presentation.regions[0].decision_status == "fit_failed"
    assert all(item.status == "fit_failed" for item in view.presentation.sections[2].items)

def test_assessment_view_names_warning_without_excluding_fit() -> None:
    result = _assessed_result()
    recommendation = result.draft.recommendations[0]
    warned = replace(recommendation.assessments[1], warning_codes=("multi_start_no_common_basin",))
    draft = replace(result.draft, recommendations=(replace(
        recommendation, assessments=(recommendation.assessments[0], warned),
    ),))
    visualization = _visualization()
    view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
    item = view.presentation.sections[2].items[1]
    assert item.status == "fitted_warning"
    assert item.diagnostics and "multi_start_no_common_basin" not in item.diagnostics

def test_assessment_view_preserves_unsupported_operation_without_fabricated_fit() -> None:
    result = _assessed_result()
    recommendation = replace(result.draft.recommendations[0],
        status="fit_failed", recommendation=None, assessments=(),
        assessment_operation="unsupported_selection", assessment_input_sha256=None)
    draft = replace(result.draft, recommendations=(recommendation,))
    visualization = _visualization()
    view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
    assert view.presentation.regions[0].operation_status == "unsupported_selection"
    assert view.presentation.sections[2].items == ()

def test_assessment_view_no_finite_aicc_keeps_fitted_models_reviewable() -> None:
    result = _assessed_result()
    recommendation = replace(result.draft.recommendations[0],
        status="review_required_no_finite_aicc", recommendation=None,
        assessments=tuple(replace(item, n_points=5, aicc=None, eligible=True,
                                  warning_codes=("aicc_undefined",), rejection_reasons=())
                          for item in result.draft.recommendations[0].assessments))
    draft = replace(result.draft, recommendations=(recommendation,))
    visualization = _visualization()
    view = visualization.render(replace(result, draft=draft), draft, frozenset(), ())
    assert view.presentation.regions[0].decision_status == "review_required_no_finite_aicc"
    assert all(item.status == "fitted_warning" for item in view.presentation.sections[2].items)
    assert all(dict(item.values)["aicc_available"] is False for item in view.presentation.sections[2].items)

def test_assessment_view_follows_the_active_decision_region() -> None:
    result = _multi_region_assessed_result()
    assert result.draft is not None
    visualization = _visualization()

    view = visualization.render(
        result,
        result.draft,
        frozenset(),
        (),
        "region-2",
    )

    assert view.title == "Model comparison · region-2"
    assert [patch.get_width() for patch in visualization.figure.axes[0].patches] == [
        0.0,
        1.0,
    ]


def test_selected_view_keeps_committed_candidate_evidence_included() -> None:
    result = _selected_result()
    assert result.draft is not None
    visualization = _visualization()

    view = visualization.render(result, result.draft, frozenset(), ())

    assert view.mode == "selected"
    assert "1 included" in visualization.summary_var.get()


def test_final_view_formats_numeric_string_rmse() -> None:
    result = _final_result_with_numeric_string_rmse()
    visualization = _visualization()

    view = visualization.render(result, result.plan, frozenset(), ())

    assert view.mode == "final"
    assert "RMSE 0.02" in visualization.summary_var.get()
    overlay, residual = visualization.figure.axes
    labels = {line.get_label() for line in overlay.lines}
    assert {"observed", "total fit", "P1"}.issubset(labels)
    assert all("candidate-1" not in label for label in labels)
    details = visualization.summary_var.get()
    for value in ("component-1", "2230.0 cm⁻¹", "FWHM 8.0", "candidate-1"):
        assert value in details
    assert residual.get_ylabel() == "Residual"
    assert len(residual.lines) == 2


def test_visualization_shutdown_releases_embedded_figure() -> None:
    # Given: a populated embedded analysis visualization.
    result = _discovered_result()
    assert result.draft is not None
    visualization = _visualization()
    visualization.render(result, result.draft, frozenset(), ())
    widget = visualization.canvas.get_tk_widget()

    # When: the owning application closes the visualization.
    visualization.close()
    visualization.close()

    # Then: the Tk widget and Matplotlib contents are released idempotently.
    assert visualization._closed is True
    assert widget.destroyed is True
    assert visualization.figure.axes == []


def test_final_view_intensity_units_follow_provenance_without_rescaling() -> None:
    base = _final_result_with_numeric_string_rmse()
    fit = base.region_results[0].fits[0]
    for normalization, units, suffix in (
        ("none", None, ""), ("none", "counts", " (counts)"),
        ("none", "photons", " (photons)"), ("minmax", "counts", " (normalized units)"),
        ("background_match", "counts", " (normalized units)"), ("unknown", "counts", ""),
    ):
        raw_records = tuple(replace(
            record, metadata={**record.metadata, **({"intensity_units": units} if units else {})},
        ) for record in base.raw_records)
        result = replace(
            base, raw_records=raw_records,
            plan=replace(base.plan, preprocessing_provenance={"normalization": normalization}),
        )
        visualization = _visualization()
        try:
            view = visualization.render(result, result.plan, frozenset(), ())
            assert view.mode == "final"
            overlay, residual = visualization.figure.axes
            assert overlay.get_ylabel() == f"Intensity{suffix}"
            assert residual.get_ylabel() == f"Residual{suffix}"
            observed = next(line for line in overlay.lines if line.get_label() == "observed")
            total = next(line for line in overlay.lines if line.get_label() == "total fit")
            np.testing.assert_array_equal(observed.get_ydata(), fit.y_roi)
            np.testing.assert_array_equal(total.get_ydata(), fit.fitted_y)
            np.testing.assert_array_equal(residual.lines[0].get_ydata(), fit.y_roi - fit.fitted_y)
        finally:
            visualization.figure.clear()


def test_discovery_discloses_display_scaling_and_only_recorded_preprocessing() -> None:
    base = _discovered_result()
    for provenance, expected in (
        ({"normalization": "none", "despike": {"enabled": False}}, "native intensity (no normalization)"),
        ({}, "working-processing provenance unavailable"),
    ):
        result = replace(base, draft=replace(base.draft, preprocessing_provenance=provenance))
        visualization = _visualization()
        try:
            view = visualization.render(result, result.draft, frozenset(), ())
            axis = visualization.figure.axes[0]
            visible = " ".join((view.summary, *(text.get_text() for text in axis.texts),
                                *(text.get_text() for text in visualization.figure.texts))).lower()
            assert expected in visible
            assert axis.get_ylabel() == "Display-normalized intensity + offset"
            assert "background-matched" not in visible
            if not provenance:
                assert "despiked" not in visible
        finally:
            visualization.figure.clear()


def _render_discovery_preprocessing_summary(provenance: dict) -> str:
    base = _discovered_result()
    result = replace(base, draft=replace(base.draft, preprocessing_provenance=provenance))
    visualization = _visualization()
    originals = tuple(record.intensities.copy() for record in result.records)
    try:
        view = visualization.render(result, result.draft, frozenset(), ())
        axis = visualization.figure.axes[0]
        assert axis.get_ylabel() == "Display-normalized intensity + offset"
        for index, (record, original) in enumerate(zip(result.records, originals)):
            line = next(line for line in axis.lines if line.get_label() == record.filepath)
            expected = (original - original.min()) / np.ptp(original) + index * 0.08
            np.testing.assert_array_equal(line.get_xdata(), record.wavenumbers)
            np.testing.assert_array_equal(line.get_ydata(), expected)
            np.testing.assert_array_equal(record.intensities, original)
        return view.summary.lower()
    finally:
        visualization.figure.clear()


def _discovery_primary_record(record_id: str, kind: str, enabled: bool | None = False) -> dict:
    record = {"record_id": record_id, "normalization": {"kind": kind}}
    if enabled is not None:
        record["despike"] = {"enabled": enabled}
    return record


def test_discovery_summary_prefers_explicit_execution_normalization_over_fit_settings() -> None:
    for saved_fit in ("minmax", "background_match"):
        for primary_records in ([], [_discovery_primary_record("sample-a.asc", "minmax_full_raw_wavenumber_range")]):
            summary = _render_discovery_preprocessing_summary({
                "normalization": saved_fit, "despike": {"enabled": True},
                "discovery_execution": {"normalization": "none", "primary_records": primary_records},
            })
            assert "native intensity (no normalization)" in summary
            assert "background-matched" not in summary
            assert "full-range normalized" not in summary
    for actual, expected in (("minmax", "full-range normalized"), ("background_match", "background-matched")):
        summary = _render_discovery_preprocessing_summary({
            "normalization": "none", "discovery_execution": {"normalization": actual},
        })
        assert expected in summary
        assert "native intensity" not in summary


def test_discovery_summary_infers_legacy_execution_from_all_matching_record_ids() -> None:
    for kinds, expected in (
        (("none", "none_native_intensity"), "native intensity (no normalization)"),
        (("background_match_major_peak_excluded_safe",) * 2, "background-matched"),
        (("minmax_full_raw_wavenumber_range",) * 2, "full-range normalized"),
    ):
        records = [_discovery_primary_record(name, kind) for name, kind in zip(("sample-a.asc", "sample-b.asc"), kinds)]
        records.insert(0, _discovery_primary_record("unplotted.asc", "unrecognized", True))
        summary = _render_discovery_preprocessing_summary({
            "normalization": "minmax", "despike": {"enabled": True},
            "discovery_execution": {"primary_records": records},
        })
        assert expected in summary
        assert "not despiked" in summary


def test_discovery_summary_never_substitutes_fit_normalization_for_incomplete_execution() -> None:
    first = _discovery_primary_record("sample-a.asc", "none_native_intensity")
    for execution in (
        {},
        {"primary_records": []},
        {"primary_records": [first]},
        {"primary_records": [first, _discovery_primary_record("unplotted.asc", "none_native_intensity")]},
        {"primary_records": [first, _discovery_primary_record("sample-b.asc", "minmax_full_raw_wavenumber_range")]},
        {"primary_records": [first, {"record_id": "sample-b.asc"}]},
    ):
        summary = _render_discovery_preprocessing_summary({
            "normalization": "background_match", "despike": {"enabled": True},
            "discovery_execution": execution,
        })
        assert "normalization provenance unavailable" in summary
        assert "background-matched" not in summary
        assert "native intensity" not in summary
    legacy = _render_discovery_preprocessing_summary({
        "normalization": "background_match", "despike": {"enabled": True},
    })
    assert "despiked + background-matched" in legacy


def test_discovery_summary_uses_actual_despike_metadata_or_reports_its_absence() -> None:
    for first_enabled, second_enabled, expected in (
        (False, False, "not despiked"),
        (True, True, "despiked +"),
        (False, True, "despike provenance unavailable"),
        (False, None, "despike provenance unavailable"),
        (None, None, "despiked +"),
    ):
        summary = _render_discovery_preprocessing_summary({
            "normalization": "minmax", "despike": {"enabled": True},
            "discovery_execution": {
                "primary_records": [
                    _discovery_primary_record("sample-a.asc", "none_native_intensity", first_enabled),
                    _discovery_primary_record("sample-b.asc", "none_native_intensity", second_enabled),
                ],
            },
        })
        assert expected in summary
        assert "native intensity (no normalization)" in summary
    partial = _render_discovery_preprocessing_summary({
        "despike": {"enabled": True}, "discovery_execution": {
            "normalization": "none",
            "primary_records": [_discovery_primary_record("sample-a.asc", "none_native_intensity", False)],
        },
    })
    assert "despike provenance unavailable" in partial
