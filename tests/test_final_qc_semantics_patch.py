"""Regression coverage for applied-QC scope and retained reference diagnostics."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from sers_core.config import build_analysis_plan_draft
from sers_core.fitters import _baseline_provenance_is_nonconverged
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import freeze_json_mapping
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState
from test_plot_quality_rendering import scientific_result
from test_reference_records import reference_result


def _reference_only(label="unknown", *, failed=False):
    result = reference_result(label)
    region = result.region_results[0]
    fit = region.fits[-1]
    fit.sigma = np.ones_like(fit.y_roi)
    region.fits = (fit, replace(fit, filepath="C:/synthetic/A/reference-2.asc", success=not failed))
    # Retain the matrix inventory: non-applied records may have matrices without
    # being members of a global applied-potential objective.
    return result


@pytest.mark.parametrize("passed", [True, False, None])
def test_qc_uses_frozen_stability_and_matches_core(passed):
    result = scientific_result()
    entry = {"termination": "iteration_limit", "converged": False,
             "diagnostics": {} if passed is None else {"output_stability": {"passed": passed}}}
    provenance = freeze_json_mapping({"records": [entry]})
    for fit in result.region_results[0].fits:
        fit.baseline_provenance = provenance
    row, = plotting.final_status_rows(result)
    assert row["baseline_records"] == 1
    assert row["baseline_criterion_unmet"] == int(passed is not True)
    assert bool(row["baseline_criterion_unmet"]) == _baseline_provenance_is_nonconverged(provenance)


def test_stability_only_overrides_iteration_limit_as_in_core():
    result = scientific_result()
    provenance = freeze_json_mapping({"records": [{
        "termination": "failed", "converged": False,
        "diagnostics": {"output_stability": {"passed": True}},
    }]})
    result.region_results[0].fits[0].baseline_provenance = provenance
    row, = plotting.final_status_rows(result)
    assert row["baseline_criterion_unmet"] == 1
    assert _baseline_provenance_is_nonconverged(provenance)


def test_empty_qc_is_never_fully_normal():
    result = scientific_result()
    result.region_results[0].fits = ()
    row, = plotting.final_status_rows(result)
    assert row["observed"] == row["fitted"] == row["failed"] == 0
    assert not row["qc_applicable"] and not row["qc_fully_normal"]


@pytest.mark.parametrize("category", ["quality", "voltage"])
def test_empty_draft_gallery_retains_renderable_status_choices(category):
    result = scientific_result()
    draft = build_analysis_plan_draft(
        lifecycle="discovered", acquisition_profile=result.plan.acquisition_profile,
        candidates=result.plan.candidates, preprocessing_provenance={"normalization": "none"},
    )
    result = replace(result, plan=None, draft=draft, region_results=())
    registry = AnalysisGalleryRegistry(result)
    assert registry.region_ids == ("gallery",)
    assert registry.choices(category, "gallery")
    figure = registry.build(GallerySelection("gallery", category))
    try:
        assert len(figure.axes) == 1
        assert figure.axes[0].texts
        assert not figure.axes[0].lines
    finally:
        plt.close(figure)


@pytest.mark.parametrize("label", ["OCV", "unknown"])
def test_reference_only_counts_are_separate_and_zero_qc_is_not_normal(label):
    result = _reference_only(label, failed=True)
    row, = plotting.final_status_rows(result)
    assert row["observed"] == row["fitted"] == 0
    assert row["reference_observed"] == 2
    assert row["reference_fitted"] == row["reference_failed"] == 1
    assert not row["qc_applicable"] and not row["qc_fully_normal"]
    assert not plotting.group_voltage_fits(result, global_only=True)


def test_mixed_counts_do_not_treat_unknown_placeholder_as_applied_duplicate():
    result = reference_result("unknown")
    region = result.region_results[0]
    ref = region.fits[-1]
    region.fits += (replace(ref, filepath="C:/synthetic/A/reference-2.asc"),)
    row, = plotting.final_status_rows(result)
    assert row["observed"] == row["fitted"] == 6
    assert row["reference_observed"] == row["reference_fitted"] == 2
    assert row["duplicates"] == 0 and row["qc_applicable"]


@pytest.mark.parametrize("label, condition", [("OCV", "OCV"), ("unknown", "no potential recorded")])
def test_reference_gallery_preserves_native_curves_without_numeric_potential(label, condition):
    result = _reference_only(label)
    registry = AnalysisGalleryRegistry(result)
    region_id = result.region_results[0].region.region_id
    assert "reference-fit-residual" in dict(registry.choices("quality", region_id))
    assert "representative-fit-residual" not in dict(registry.choices("quality", region_id))
    assert "spot-mean-voltage-fit" not in dict(registry.choices("voltage", region_id))
    assert not registry.voltages(region_id)
    figure = registry.build(GallerySelection(region_id, "quality", "reference-fit-residual"))
    try:
        fit = result.region_results[0].fits[0]
        lines = {line.get_label(): line for line in figure.axes[0].lines}
        np.testing.assert_array_equal(lines["observed"].get_xdata(), fit.x_roi)
        np.testing.assert_array_equal(lines["observed"].get_ydata(), fit.y_roi)
        np.testing.assert_array_equal(lines["total fit"].get_ydata(), fit.fitted_y)
        np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), fit.y_roi - fit.fitted_y)
        title = figure.axes[0].get_title(loc="left")
        assert condition in title and "0 V" not in title
    finally:
        plt.close(figure)


def test_reference_residual_atlas_contains_actual_rows_and_non_numeric_labels():
    result = _reference_only()
    figure = plotting.build_residual_atlas_figure(result, "region-one")
    try:
        axis = figure.axes[0]
        labels = [label.get_text() for label in axis.get_yticklabels()]
        assert len(labels) == 2 and all("no potential recorded" in label for label in labels)
        assert all("0.00 V" not in label for label in labels)
        assert len(axis.collections) == 2
        for mesh, fit in zip(axis.collections, result.region_results[0].fits):
            np.testing.assert_allclose(np.asarray(mesh.get_array()).ravel(), fit.y_roi - fit.fitted_y)
    finally:
        plt.close(figure)


def test_panel_reference_default_is_a_real_fit_and_qc_is_explicitly_inapplicable():
    session = SessionState(SessionWorkflow())
    session.workflow._state.result = _reference_only()
    try:
        section = ResultSection(session)
        section._refresh_registry()
        assert section.category_select.value == "overview"
        assert section.figure_select.value == "quality|reference-fit-residual"
        assert section.preview.object.startswith("<img")
        assert 'data-qc-applicable="false"' in section.status_strip.object
        assert 'data-reference-observed="2"' in section.status_strip.object
    finally:
        session.workflow.close()
