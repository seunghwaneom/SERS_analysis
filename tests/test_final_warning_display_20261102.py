"""Final-fit warning policy reaches diagnostic figures without changing evidence."""

from dataclasses import replace
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pypdf import PdfReader

from sers_core import plotting, reviewed_a_publication as api
from sers_core.fit_status import assessment_status, final_fit_status
from sers_core.publication_export import FixedPageSpec
from sers_core.reporting import build_a_references
from tests.test_plot_quality_rendering import scientific_result
from tests.test_reviewed_a_semantics_patch import _result, _selection


@pytest.mark.parametrize("warning", [
    "multi_start_no_common_basin", "component_identity_ambiguous", "covariance_unavailable",
])
def test_final_warning_withholds_selected_center_tracks_without_changing_rows(warning):
    result = _result()
    region = result.region_results[0]
    fit = region.fits[0]
    selection = _selection(result)
    before = api._resolved_rows(result, selection)
    selected = region.final_decision.choice
    assessment = next(item for item in region.recommendation.assessments if item.choice == selected)
    earlier = assessment_status(assessment, region.recommendation.recommendation)
    assert earlier.center_quantification == "allowed"
    fit.warnings = (warning, warning, "unrelated_diagnostic")
    status = api._selected_center_quantification(result, selection)
    assert status.center_quantification == "withheld"
    assert status.model_comparison == earlier.model_comparison
    assert status.reasons == (warning,)
    assert api._resolved_rows(result, selection) == before
    figure = api._render_figure(selection, before, FixedPageSpec(85, 100), center_quantification=status)
    try:
        centers, heights = figure.axes
        for axis, series in ((centers, "center_cm1"), (heights, "height")):
            tracks = [line for line in axis.lines if (line.get_gid() or "").startswith("track:")]
            assert len(tracks) == 2
            for index, track in enumerate(tracks):
                rows = [row for row in before if row.series == series and row.component_index == index]
                np.testing.assert_array_equal(track.get_xdata(), [row.x for row in rows])
                np.testing.assert_array_equal(track.get_ydata(), [row.y for row in rows])
                assert (track.get_linestyle() == "None") is (series == "center_cm1")
        assert len(centers.containers) == 2
        assert warning in " ".join(text.get_text() for text in figure.texts)
    finally:
        plt.close(figure)


def test_selected_final_warning_scope_excludes_other_records_models_and_regions():
    result = _result()
    region = result.region_results[0]
    fit = region.fits[0]
    selection = _selection(result)
    warning = ("multi_start_no_common_basin",)
    region.fits = (
        fit,
        replace(fit, filepath="C:/synthetic-only/other.asc", warnings=warning),
        replace(fit, components=fit.components[:1], warnings=warning),
    )
    other_region = replace(
        region, region=replace(region.region, region_id="other-region"),
        recommendation=replace(region.recommendation, region_id="other-region"),
        final_decision=replace(region.final_decision, region_id="other-region"),
        fits=(replace(fit, region_id="other-region", warnings=warning),),
    )
    result.region_results = (region, other_region)
    assert api._selected_center_quantification(result, selection).center_quantification == "allowed"


def test_assessment_and_final_reasons_are_both_retained_without_new_thresholds():
    result = _result(warnings=("below_minimum_prominence", "component_identity_ambiguous"))
    fit = result.region_results[0].fits[0]
    fit.warnings = ("component_identity_ambiguous", "multi_start_no_common_basin")
    status = api._selected_center_quantification(result, _selection(result))
    assert status.reasons == (
        "below_minimum_prominence", "component_identity_ambiguous", "multi_start_no_common_basin",
    )
    assert status.optimization == "repeat_convergence_not_confirmed"
    clean = replace(fit, warnings=("budget_limited_best_finite",))
    assert final_fit_status((clean,)).center_quantification == "allowed"
    assert final_fit_status((clean,)).optimization == "repeat_convergence_not_confirmed"


def test_final_warning_is_present_in_public_standalone_export():
    result = _result()
    fit = result.region_results[0].fits[0]
    fit.warnings = ("multi_start_no_common_basin",)
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(result), FixedPageSpec(85, 100),
    )
    text = " ".join(page.extract_text() for page in PdfReader(BytesIO(prepared.asset("pdf"))).pages)
    assert "multi_start_no_common_basin" in text
    assert "Center quantification withheld" in " ".join(text.split())
    assert [row.y for row in prepared.rows if row.series == "center_cm1"] == [2228.0, 2240.0]


def test_final_warning_reaches_live_panel_summary():
    from sers_core.session_workflow import SessionWorkflow
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState

    result = _result()
    result.region_results[0].fits[0].warnings = ("multi_start_no_common_basin",)
    workflow = SessionWorkflow()
    try:
        workflow._state.result = result
        section = PotentialResponseSection(SessionState(workflow))
        section.render()
        assert 'data-center-quantification="withheld"' in section.summary_plot.object
        assert "multi_start_no_common_basin" in section.summary_plot.object
        assert "data:image/png;base64," in section.summary_plot.object
        assert workflow.result is result and workflow.potential_result is None
    finally:
        workflow.close()


@pytest.mark.parametrize(("warning", "expected"), [
    ("multi_start_no_common_basin", "allowed"),
    ("component_identity_ambiguous", "withheld"),
])
def test_final_warning_reaches_region_summaries_without_changing_values_or_se(warning, expected):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    before = plotting.peak_vs_potential_summary(region)
    components = tuple(fit.components for fit in region.fits)
    covariance = tuple(None if fit.covariance is None else fit.covariance.copy() for fit in region.fits)
    region.fits[0].warnings = (warning,)
    after = plotting.peak_vs_potential_summary(region)
    assert after["center_quantification"] == expected
    assert (warning in after["withheld_reasons"]) is (expected == "withheld")
    np.testing.assert_equal(after["components"], before["components"])
    row, = plotting.final_status_rows(result)
    assert row["center_quantification"] == expected
    assert row["qc_fully_normal"] is False
    assert (warning in row["quantification_reasons"]) is (expected == "withheld")
    assert region.fits[0].warnings == (warning,)
    assert tuple(fit.components for fit in region.fits) == components
    for fit, original in zip(region.fits, covariance):
        np.testing.assert_equal(fit.covariance, original)


@pytest.mark.parametrize("warnings", [(), ("below_minimum_prominence", "multi_start_excess_center_spread")])
@pytest.mark.parametrize("units", [None, "counts", "normalized units"])
def test_individual_reference_annotation_retains_curves_and_conditional_se(warnings, units):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    fit = replace(
        region.fits[0], fit_strategy="individual", is_voltage_applied=False,
        voltage_label="OCV", warnings=warnings,
    )
    # Other records cannot make this individual reference withheld.
    region.fits[-1].warnings = ("component_identity_ambiguous",)
    components = fit.components
    figure = plotting.build_representative_fit_residual_figure(region, fit, intensity_units=units)
    try:
        top, residual = figure.axes
        np.testing.assert_array_equal(top.lines[0].get_xdata(), fit.x_roi)
        np.testing.assert_array_equal(top.lines[0].get_ydata(), fit.y_roi)
        np.testing.assert_array_equal(top.lines[1].get_ydata(), fit.fitted_y)
        np.testing.assert_array_equal(residual.lines[0].get_ydata(), fit.y_roi - fit.fitted_y)
        text = " ".join([top.get_title(loc="left"), *(item.get_text() for item in figure.texts)])
        assert ("Center quantification withheld" in text) is bool(warnings)
        assert all(reason in text for reason in warnings)
        assert "component_identity_ambiguous" not in text
        if warnings:
            assert "conditional local center SE" in text
        expected_units = units or "units unknown"
        assert top.get_ylabel() == f"Intensity ({expected_units})"
        assert residual.get_ylabel() == f"Residual ({expected_units})"
        assert fit.components == components
    finally:
        plt.close(figure)
