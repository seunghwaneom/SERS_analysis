"""Shape-map facets share a wavenumber scale without changing native samples."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import build_dataset_comparison_panel
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw, response_fixture


def shape_map_region_fixture(region_bounds=((2200.0, 2280.0), (2210.0, 2260.0))):
    comparison, results = response_fixture([
        [-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
        [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4],
    ])
    for (key, result), bounds in zip(results.items(), region_bounds, strict=True):
        region = result.region_results[0]
        fits = []
        for fit in region.fits:
            mask = (fit.x_roi >= bounds[0]) & (fit.x_roi <= bounds[1])
            fits.append(replace(fit, region_bounds_cm1=bounds, fit_mask=mask,
                                x_roi=fit.x_roi[mask], y_roi=fit.y_roi[mask],
                                fitted_y=fit.fitted_y[mask]))
        results[key] = replace(result, region_results=(replace(
            region, region=replace(region.region, bounds_cm1=bounds), fits=tuple(fits),
        ),))
    return replace(comparison, folder_results=results), results


@pytest.mark.parametrize("width", [3.75, 11])
@pytest.mark.parametrize("region_bounds", [
    ((2200.0, 2280.0), (2210.0, 2260.0)),
    ((2230.0, 2280.0), (2200.0, 2250.0)),
])
def test_shape_map_shares_range_and_ticks_without_changing_native_data(width, region_bounds):
    comparison, results = shape_map_region_fixture(region_bounds)
    before = _overview_snapshot(results)
    source_fig, source = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=11, height_in=4.5,
        **_selected_overview(comparison, results))
    original = {(r["cohort"], r["potential_v"]): r for r in source if r["kind"] == "observed"}
    shared_bounds = (min(r["x"][0] for r in original.values()),
                     max(r["x"][-1] for r in original.values()))
    fig, ledger = draw("shape_map", comparison, results, width_in=width)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_map"]
    for index, ax in enumerate(axes):
        cohort = f"dataset-{index}"
        rows = [r for r in ledger if r["kind"] == "observed" and r["cohort"] == cohort]
        bounds = results[cohort].region_results[0].region.bounds_cm1
        assert ax.get_xlim() == pytest.approx(shared_bounds)
        np.testing.assert_array_equal(ax.get_xticks(), axes[0].get_xticks())
        assert [label.get_text() for label in ax.get_xticklabels()] == [
            label.get_text() for label in axes[0].get_xticklabels()]
        for mesh, row in zip(ax.collections, rows, strict=True):
            native = original[cohort, row["potential_v"]]
            assert row["x"] == native["x"] and row["y"] == native["y"]
            np.testing.assert_array_equal(mesh.get_array()[0], native["y"])
            xedges = mesh.get_coordinates()[0, :, 0]
            assert xedges[0] <= bounds[0] < bounds[1] <= xedges[-1]
        assert ax.get_ylim() == pytest.approx((-0.44, 0.44))
    # Only visible native curves contribute to the shared spectral range.
    solo, solo_ledger = draw("shape_map", comparison, results, width_in=width,
                             visible_cohort_ids=("dataset-1",))
    assert solo.axes[0].get_xlim() == pytest.approx(region_bounds[1])
    assert solo.axes[0].get_ylim() == axes[1].get_ylim()
    assert solo_ledger == [r for r in ledger if r["cohort"] == "dataset-1"]
    assert _overview_snapshot(results) == before
    for figure in (source_fig, fig, solo):
        figure.clear()
