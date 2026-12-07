"""Selected named peaks share spectrum axes without changing stored evidence."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import (
    build_dataset_comparison_figure, build_dataset_comparison_panel, comparison_peak_options,
)
from test_comparison_plotting import _overview_fixture, _overview_snapshot, _selected_overview
from test_multicohort_summary import _region


def named_shape_fixture(names=(("CN",), ("CN",)), shifts=(0, 40)):
    comparison, results = _overview_fixture(len(names))
    for (cohort, result), peak_names, shift in zip(results.items(), names, shifts, strict=True):
        region_id = result.region_results[0].region.region_id
        bounds = (2200.0 + shift, 2280.0 + shift)
        fits = [replace(
            fit, region_id=region_id, region_bounds_cm1=bounds,
            x_roi=fit.x_roi + shift, x_corrected=fit.x_corrected + shift,
            components=tuple(replace(
                fit.components[0], candidate_id=f"candidate-{cohort}-{slot}",
                component_id=f"component-{slot}-{cohort}",
                center_cm1=fit.components[0].center_cm1 + shift + slot * 10,
            ) for slot in range(len(peak_names))),
        ) for fit in result.region_results[0].fits]
        region = _region([], count=len(peak_names))
        region = replace(
            region, fits=tuple(fits),
            region=replace(region.region, region_id=region_id, bounds_cm1=bounds),
            recommendation=replace(region.recommendation, region_id=region_id),
            final_decision=replace(region.final_decision, region_id=region_id, peak_names=peak_names),
        )
        results[cohort] = replace(result, region_results=(region,))
    return replace(comparison, folder_results=results), results


def draw_named_shape(comparison, results, *, width=11, composed=False, **kwargs):
    choices = _selected_overview(comparison, results)
    choices.update(kwargs)
    if composed:
        return build_dataset_comparison_figure(comparison, results, **choices)
    return build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=width, height_in=4, caption="brief", **choices,
    )


def shape_axes(figure):
    return {ax.get_gid(): ax for ax in figure.axes if ax.get_label() == "spectrum"}


@pytest.mark.parametrize("width,composed", [(3.75, False), (11, False), (11, True)])
def test_same_selected_names_share_full_range_ticks_and_preserve_evidence(width, composed):
    comparison, results = named_shape_fixture()
    before = _overview_snapshot(results)
    figure, rows = draw_named_shape(comparison, results, width=width, composed=composed)
    FigureCanvasAgg(figure).draw()
    axes = shape_axes(figure)
    solo_limits = []
    for cohort in results:
        solo, solo_rows = draw_named_shape(comparison, results, visible_cohort_ids=(cohort,))
        solo_limits.append(shape_axes(solo)[cohort].get_xlim())
        assert [row for row in rows if row["panel"] == "spectrum" and row["cohort"] == cohort] == solo_rows
        solo.clear()
    expected = min(lo for lo, hi in solo_limits), max(hi for lo, hi in solo_limits)
    assert all(ax.get_xlim() == pytest.approx(expected) for ax in axes.values())
    np.testing.assert_array_equal(axes["dataset-0"].get_xticks(), axes["dataset-1"].get_xticks())
    assert _overview_snapshot(results) == before
    figure.clear()


@pytest.mark.parametrize("names", [(("CN",), ("Ring",)), (("",), ("",)), (("CN",), ("cn",))])
def test_different_or_unnamed_peaks_keep_local_limits(names):
    comparison, results = named_shape_fixture(names)
    figure, _ = draw_named_shape(comparison, results)
    for cohort, axis in shape_axes(figure).items():
        solo, _ = draw_named_shape(comparison, results, visible_cohort_ids=(cohort,))
        assert axis.get_xlim() == shape_axes(solo)[cohort].get_xlim()
        solo.clear()
    figure.clear()


def test_each_named_group_uses_only_visible_selected_peaks():
    comparison, results = named_shape_fixture(
        (("CN", "Other"), ("CN",), ("Ring",), ("Ring",)), (0, 40, 400, 450),
    )
    figure, _ = draw_named_shape(comparison, results)
    axes = shape_axes(figure)
    assert axes["dataset-0"].get_xlim() == axes["dataset-1"].get_xlim()
    assert axes["dataset-2"].get_xlim() == axes["dataset-3"].get_xlim()
    assert axes["dataset-0"].get_xlim() != axes["dataset-2"].get_xlim()
    choices = _selected_overview(comparison, results)
    choices["selected_peaks"]["dataset-0"] = comparison_peak_options(comparison, results)["dataset-0"][1][0]
    changed, _ = draw_named_shape(comparison, results, **choices)
    assert shape_axes(changed)["dataset-0"].get_xlim() != shape_axes(changed)["dataset-1"].get_xlim()
    hidden, _ = draw_named_shape(comparison, results, visible_cohort_ids=("dataset-0", "dataset-2"))
    assert shape_axes(hidden)["dataset-0"].get_xlim()[1] < axes["dataset-0"].get_xlim()[1]
    for fig in (figure, changed, hidden):
        fig.clear()


def test_additional_selected_name_links_region_facets_without_duplicating_spectra():
    comparison, results = named_shape_fixture((("Other", "CN"), ("CN",)))
    choices = _selected_overview(comparison, results)
    single, single_rows = draw_named_shape(comparison, results, **choices)
    choices["selected_peaks"]["dataset-0"] = tuple(
        key for key, _label in comparison_peak_options(comparison, results)["dataset-0"])
    many, rows = draw_named_shape(comparison, results, **choices)
    axes = shape_axes(many)
    assert axes["dataset-0"].get_xlim() == axes["dataset-1"].get_xlim()
    assert rows == single_rows
    assert len(axes) == 2
    single.clear()
    many.clear()


def test_unavailable_selected_peak_does_not_expand_visible_named_range():
    comparison, results = named_shape_fixture()
    choices = _selected_overview(comparison, results)
    valid = choices["selected_peaks"]["dataset-1"]
    choices["selected_peaks"]["dataset-1"] = (valid[0], "missing", valid[2])
    figure, rows = draw_named_shape(comparison, results, **choices)
    solo, _ = draw_named_shape(comparison, results, visible_cohort_ids=("dataset-0",))
    assert shape_axes(figure)["dataset-0"].get_xlim() == shape_axes(solo)["dataset-0"].get_xlim()
    assert all(row["kind"] == "unavailable" for row in rows if row["cohort"] == "dataset-1")
    figure.clear()
    solo.clear()
