"""Joint regional figures retain native samples and scoped component identities."""
from dataclasses import replace

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting
from sers_core.config import build_analysis_plan_draft, resolve_analysis_plan
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.types import (
    AnalysisResult, FinalRegionDecision, FitResult, ModelChoice,
    ParameterUncertainty, PeakComponentFit, RegionAnalysisResult, SpectralRecord,
)
from tests.test_analysis_visualization import _multi_region_assessed_result


def joint_result(*, overlap: bool = False) -> AnalysisResult:
    base = _multi_region_assessed_result()
    draft = base.draft
    assert draft is not None and draft.candidates is not None
    candidates = tuple(replace(draft.candidates.candidates[0], candidate_id=f"c{i}",
                               center_cm1=2219.0 + (20 if overlap else 45)*(i//2) + 10*(i%2)) for i in range(4))
    regions = tuple(replace(region, candidate_ids=(f"c{2*i}", f"c{2*i+1}"),
                           bounds_cm1=(2210.0 + 20*i, 2240.0 + 20*i) if overlap
                           else (2210.0 + 45*i, 2240.0 + 45*i))
                    for i, region in enumerate(draft.selected_regions))
    choice = ModelChoice("pseudo_voigt", 2)
    recommendations = tuple(replace(rec, recommendation=choice, assessments=tuple(
        replace(a, choice=ModelChoice(a.choice.family, count), eligible=True,
                fit_status="fit_success", rejection_reasons=(),
                warning_codes=("active_parameter_bound",) if count == 1 else (),
                aicc=20.0 if ModelChoice(a.choice.family, count) == choice else 30.0 + count)
        for count in (1, 2) for a in rec.assessments)) for rec in draft.recommendations)
    decisions = tuple(FinalRegionDecision(r.region_id, choice, "cli_plan", None, None, None)
                      for r in regions)
    plan = resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=draft.acquisition_profile,
        candidates=replace(draft.candidates, candidates=candidates), selected_regions=regions,
        recommendations=recommendations, partial_decisions=decisions,
        preprocessing_provenance=draft.preprocessing_provenance))
    results = []
    for index, region in enumerate(regions):
        fits = []
        for spot in ("A", "B"):
            for voltage in (0.0, 1.0):
                x = np.linspace(*region.bounds_cm1, 61)
                components = tuple(PeakComponentFit(
                    f"component-{j+1}", f"c{2*index+j}", 1.0 + j / 2,
                    region.bounds_cm1[0] + 9 + 10*j + voltage + (spot == "B") * 0.2,
                    2.0, 0.4, None, 4.0,
                    () if spot == "B" and voltage == 1 and j == 1 else
                    (ParameterUncertainty("center_cm1", 0.1 + 0.05*j),)) for j in range(2))
                fit = FitResult(f"{spot}-{voltage:g}.asc", region.region_id,
                                region.bounds_cm1, "pseudo_voigt", components, (), None,
                                True, None, voltage=voltage, spot_folder=spot,
                                spot_letter=spot, x_roi=x)
                total = sum(plotting.component_curve(fit, c, x) for c in components)
                fits.append(replace(fit, y_roi=total + 0.015*np.sin(x), fitted_y=total,
                                    x_corrected=np.arange(2100., 2300.),
                                    y_corrected=np.full(200, 999.0)))
        results.append(RegionAnalysisResult(region, recommendations[index], decisions[index], tuple(fits), {}))
    return replace(base, draft=None, plan=plan, region_results=tuple(results))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_joint_overlay_contains_distinct_components_from_two_regions() -> None:
    # Given: two regions with repeated local IDs and a common requested record.
    result = joint_result()
    # When: the result-level overlay is drawn.
    figure = plotting.build_joint_component_overlay_figure(result, spot_id="A", voltage=1.0)
    # Then: native regional arrays and all scoped component curves share one axes.
    assert len(figure.axes) == 1
    assert figure.get_gid() == "A-1.asc"
    lines = {line.get_gid(): line for line in figure.axes[0].lines}
    for region in result.region_results:
        fit = region.fits[1]
        rid = region.region.region_id
        for kind, expected in (("observed", fit.y_roi), ("total", fit.fitted_y)):
            line = lines[f"{rid}/{kind}"]
            finite = np.isfinite(line.get_xdata())
            np.testing.assert_array_equal(np.asarray(line.get_xdata())[finite], fit.x_roi)
            np.testing.assert_array_equal(np.asarray(line.get_ydata())[finite], expected)
        for component in fit.components:
            key = f"{rid}/{component.component_id}"
            assert lines[key].get_label() == key
            np.testing.assert_array_equal(lines[key].get_xdata(), fit.x_roi)
            np.testing.assert_array_equal(lines[key].get_ydata(), plotting.component_curve(fit, component, fit.x_roi))
    FigureCanvasAgg(figure).draw()


def test_joint_centers_preserve_each_region_component_and_uncertainty() -> None:
    # Given: replicated centers with one unavailable SE and rejected observations.
    result = joint_result()
    first = result.region_results[0]
    invalid = (replace(first.fits[0], success=False, voltage=9),
               replace(first.fits[0], is_voltage_applied=False, voltage=8),
               replace(first.fits[0], voltage=float("nan")))
    result = replace(result, region_results=(replace(first, fits=first.fits + invalid), result.region_results[1]))
    overlay = plotting.build_joint_component_overlay_figure(result, spot_id="A", voltage=0)
    colors = {line.get_gid(): line.get_color() for line in overlay.axes[0].lines}
    # When: all spots are displayed as absolute centers.
    figure = plotting.build_joint_center_voltage_figure(result)
    # Then: each center/SE is retained, without replicate connections or zero imputation.
    assert len(figure.axes) == len(result.region_results)
    lines = {line.get_gid(): line for axis in figure.axes for line in axis.lines if line.get_gid()}
    expected_keys = {f"{r.region.region_id}/component-{i}" for r in result.region_results for i in (1, 2)}
    assert set(lines) == expected_keys
    for region in result.region_results:
        for index in range(2):
            key = f"{region.region.region_id}/component-{index+1}"
            line = lines[key]
            assert line.get_linestyle() == "None"
            assert line.get_color() == colors[key]
            np.testing.assert_array_equal(line.get_xdata(), [0, 1, 0, 1])
            np.testing.assert_array_equal(line.get_ydata(), [f.components[index].center_cm1 for f in region.fits[:4]])
    segments = [s for axis in figure.axes for collection in axis.collections for s in collection.get_segments()]
    expected = [(f.voltage, c.center_cm1, c.standard_errors[0].standard_error)
                for r in result.region_results for f in r.fits[:4] for c in f.components if c.standard_errors]
    assert len(segments) == len(expected)
    actual = sorted((s[0, 0], (s[0, 1]+s[1, 1])/2, (s[1, 1]-s[0, 1])/2) for s in segments)
    np.testing.assert_allclose(actual, sorted(expected))
    assert sum(len(axis.get_legend().get_texts()) for axis in figure.axes) == 4
    FigureCanvasAgg(figure).draw()


def test_joint_overlay_requires_common_record_and_preserves_roi_support() -> None:
    # Given: disjoint or overlapping supports, and a region without a shared file.
    disjoint = joint_result()
    overlap = joint_result(overlap=True)
    second = disjoint.region_results[1]
    unavailable = replace(disjoint, region_results=(disjoint.region_results[0], replace(
        second, fits=tuple(replace(f, filepath="other-" + f.filepath) for f in second.fits))))
    # When: each overlay is requested through the public builder.
    figures = [plotting.build_joint_component_overlay_figure(r, spot_id="A", voltage=0)
               for r in (disjoint, overlap, unavailable)]
    # Then: region supports are separate alternatives and unavailable never mixes files.
    for result, figure in zip((disjoint, overlap), figures):
        totals = [line for line in figure.axes[0].lines if line.get_gid().endswith("/total")]
        assert len(totals) == 2
        for line, region in zip(totals, result.region_results):
            x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
            assert np.isnan(x[-1]) and np.isnan(y[-1])
            np.testing.assert_array_equal(x[:-1], region.fits[0].x_roi)
            np.testing.assert_array_equal(y[:-1], region.fits[0].fitted_y)
    assert figures[2].get_gid() == "unavailable:no_common_eligible_record"
    assert not figures[2].axes[0].lines


def test_joint_gallery_keys_render_once_and_preserve_budgets() -> None:
    # Given: a resolved multi-region result and the existing mandatory budget.
    result = joint_result()
    keys = {("all-regions", "joint-component-overlay"), ("all-regions", "joint-center-voltage")}
    # When: eager, streamed, reused and lazy galleries render the real builders.
    gallery = plotting.build_analysis_gallery_result(result)
    streamed = list(plotting.iter_analysis_gallery_figures(result, existing_figures=gallery.figures))
    fresh = list(plotting.iter_analysis_gallery_figures(result))
    budget = plotting.build_analysis_gallery_result(result, max_figures=8)
    registry = AnalysisGalleryRegistry(result)
    lazy = [registry.build(GallerySelection("all-regions", category, name))
            for category, name in (("quality", "joint-component-overlay"), ("voltage", "joint-center-voltage"))]
    # Then: joint keys occur once, draw successfully and consume optional slots only.
    assert gallery.status == budget.status == "complete"
    assert keys <= set(gallery.figures)
    for key in keys:
        assert sum((m.region_id, m.figure_name) == key for m in gallery.ordered_manifest) == 1
        assert sum(k == key for k, _ in streamed) == sum(k == key for k, _ in fresh) == 1
        assert dict(streamed)[key] is gallery.figures[key]
    assert len(budget.figures) == 8
    assert all(m.mandatory for m in budget.ordered_manifest if m.rendered)
    assert keys <= {(o.region_id, o.figure_name) for o in budget.omissions}
    for figure in (*gallery.figures.values(), *(f for _, f in fresh), *lazy):
        FigureCanvasAgg(figure).draw()


@pytest.mark.parametrize("case, expected", [
    ("single", ()), ("fit-failed", ()), ("one-failed", ()),
    ("no-common", ("joint-center-voltage",)),
    ("duplicate", ("joint-center-voltage",)),
    ("no-centers", ("joint-component-overlay",)),
])
def test_joint_catalog_tracks_renderable_multi_region_data(case, expected) -> None:
    result = joint_result()
    if case == "single":
        from tests.test_visual_workflow import VisualWorkflowTests
        result = VisualWorkflowTests()._scientific_plot_result()
    elif case in {"fit-failed", "one-failed"}:
        for region in result.region_results[:2 if case == "fit-failed" else 1]:
            region.recommendation = replace(region.recommendation, status="fit_failed",
                                            recommendation=None)
    elif case == "no-common":
        region = result.region_results[1]
        region.fits = tuple(replace(fit, filepath="other-" + fit.filepath) for fit in region.fits)
    elif case == "duplicate":
        region = result.region_results[1]
        region.fits = region.fits + region.fits
    else:
        for region in result.region_results:
            for fit in region.fits:
                fit.components = tuple(replace(component, center_cm1=float("nan"))
                                       for component in fit.components)
    expected_keys = {("all-regions", name) for name in expected}
    registry = AnalysisGalleryRegistry(result)
    assert ("all-regions" in registry.selectable_region_ids) == bool(expected)
    assert { (entry.region_id, entry.figure_name) for entry in registry.ordered_manifest
             if entry.region_id == "all-regions" } == expected_keys
    required = 4 * len(result.region_results)
    for budget in (required - 1, required, None):
        gallery = plotting.build_analysis_gallery_result(result, max_figures=budget)
        assert gallery.status == ("gallery_budget_insufficient" if budget == required - 1 else "complete")
        assert {(entry.region_id, entry.figure_name) for entry in gallery.ordered_manifest
                if entry.region_id == "all-regions"} == expected_keys
        assert {key for key in gallery.figures if key[0] == "all-regions"} == (
            expected_keys if budget is None else set())
        assert len([entry for entry in gallery.ordered_manifest if entry.mandatory]) == required
        for figure in gallery.figures.values():
            plt.close(figure)
    stale = {("all-regions", name): plt.figure() for name in plotting.JOINT_GALLERY_FIGURE_NAMES}
    streamed = dict(plotting.iter_analysis_gallery_figures(result, existing_figures=stale))
    assert {key for key in streamed if key[0] == "all-regions"} == expected_keys


def test_analysis_result_source_records_are_snapshotted_and_typed() -> None:
    result = joint_result()
    assert result.source_records == ()
    record = SpectralRecord("source.asc", None, 0.0, 0, "A", "A",
                            np.arange(3.), np.ones(3))
    sources = [record]
    captured = replace(result, source_records=sources)
    sources.clear()
    assert captured.source_records == (record,)
    assert captured.source_records[0] is record
    with pytest.raises(TypeError, match="source_records"):
        replace(result, source_records=(object(),))
