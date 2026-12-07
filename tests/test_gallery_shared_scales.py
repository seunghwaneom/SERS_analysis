"""Corresponding folder figures share display limits without pooling evidence."""
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.gallery_scales import SharedGalleryYScales
from sers_core.voltage_mean_plotting import build_voltage_mean_summary
from test_plot_quality_rendering import scientific_result


def metal_result(metal):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    for fit in region.fits:
        fit.metal_group = metal
        spread = (0.1 if metal == "Au" else 1.5) * (fit.spot_letter == "B")
        slope = 1.2 if metal == "Au" else 3.7
        fit.components = tuple(replace(
            component, center_cm1=2215 + 7 * index + slope * fit.voltage + spread,
            height=(20 if metal == "Au" else 80) + 10 * index + 5 * fit.voltage + 10 * spread,
        ) for index, component in enumerate(fit.components))
        fit.fitted_y = sum(plotting.component_curve(fit, c, fit.x_roi) for c in fit.components)
        fit.y_roi = fit.fitted_y + 0.02 * np.cos(np.arange(len(fit.x_roi)))
    return result


def _data_axes(figure):
    return [axis for axis in figure.axes
            if axis.axison and axis.has_data() and axis.get_label() != "<colorbar>"]


@pytest.mark.parametrize(("category", "name"), [
    ("voltage", "voltage-set-mean"),
    ("voltage", "global-fit-voltage-set"),
    ("voltage", "spot-mean-voltage-fit"),
    ("voltage", "spot-mean-selection"),
    ("voltage", "component-trajectories"),
    ("voltage", "protocol-observables"),
    ("evidence", "shape-summary"),
    ("voltage", "spot-mean-slope"),
    ("voltage", "spot-slope-small-multiples"),
    ("quality", "representative-fit-residual"),
])
def test_corresponding_axes_share_full_ranges_and_preserve_coordinates(category, name, monkeypatch):
    results = [metal_result("Au"), metal_result("Ag")]
    before = [tuple(fit.components for fit in result.region_results[0].fits) for result in results]
    # Computing peer display bounds must never trigger the mean-spectrum refit route.
    monkeypatch.setattr(plotting, "spot_mean_refit_centres",
                        lambda *args, **kwargs: pytest.fail("shared limits refitted spectra"))
    scales = SharedGalleryYScales(results)
    selection = GallerySelection("region-one", category, name, voltage_domain=(-1, 1))
    plain = [AnalysisGalleryRegistry(result).build(selection) for result in results]
    shared = [AnalysisGalleryRegistry(result, shared_y_scales=scales).build(selection) for result in results]
    try:
        for left, right in zip(_data_axes(shared[0]), _data_axes(shared[1]), strict=True):
            np.testing.assert_array_equal(left.get_ylim(), right.get_ylim())
        for original, compared in zip(plain, shared, strict=True):
            for axis, common_axis in zip(_data_axes(original), _data_axes(compared), strict=True):
                assert common_axis.get_ylim()[0] <= axis.get_ylim()[0]
                assert common_axis.get_ylim()[1] >= axis.get_ylim()[1]
                for line, shared_line in zip(axis.lines, common_axis.lines, strict=True):
                    np.testing.assert_array_equal(line.get_xydata(), shared_line.get_xydata())
                # Autoscale includes the full stored sample SD, not just means.
                for collection in common_axis.collections:
                    if hasattr(collection, "get_segments"):
                        for segment in collection.get_segments():
                            if len(segment):
                                assert np.min(segment[:, 1]) >= common_axis.get_ylim()[0]
                                assert np.max(segment[:, 1]) <= common_axis.get_ylim()[1]
        assert before == [tuple(fit.components for fit in result.region_results[0].fits) for result in results]
    finally:
        for figure in (*plain, *shared):
            plt.close(figure)


def test_overlap_matching_is_independent_of_region_ids_and_folder_order():
    au, ag = metal_result("Au"), metal_result("Ag")
    region = ag.region_results[0]
    low, high = region.region.bounds_cm1
    region.region = replace(region.region, region_id="ag-cn", bounds_cm1=(low - 1, high + 1))
    for fit in region.fits:
        fit.region_id = "ag-cn"
    scales = SharedGalleryYScales([ag, au])
    figures = [AnalysisGalleryRegistry(result, shared_y_scales=scales).build(GallerySelection(
        region_id, "voltage", "voltage-set-mean"))
        for result, region_id in ((au, "region-one"), (ag, "ag-cn"))]
    try:
        np.testing.assert_array_equal(figures[0].axes[1].get_ylim(), figures[1].axes[1].get_ylim())
        for figure, expected in zip(figures, ("#D55E00", "#0072B2"), strict=True):
            for axis in figure.axes:
                for line in axis.lines:
                    if line.get_gid() in {"mean-absolute-center", "mean-relative-shift", "mean-center-ols",
                                          "mean-peak-height", "absolute-center-sd"}:
                        assert line.get_color() == expected
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize("different", ["compound", "window", "ambiguous"])
def test_unrelated_or_ambiguous_regions_do_not_change_limits(different):
    au, ag = metal_result("Au"), metal_result("Ag")
    region = ag.region_results[0]
    if different == "compound":
        for fit in region.fits:
            fit.compound = "another compound"
    elif different == "window":
        region.region = replace(region.region, bounds_cm1=(1000, 1100))
    else:
        duplicate = replace(
            region, region=replace(region.region, region_id="ambiguous-window"),
            recommendation=replace(region.recommendation, region_id="ambiguous-window"),
            final_decision=replace(region.final_decision, region_id="ambiguous-window"),
            fits=tuple(replace(fit, region_id="ambiguous-window") for fit in region.fits),
        )
        ag.region_results = (*ag.region_results, duplicate)
    selection = GallerySelection("region-one", "voltage", "voltage-set-mean")
    plain = AnalysisGalleryRegistry(au).build(selection)
    shared = AnalysisGalleryRegistry(au, shared_y_scales=SharedGalleryYScales([au, ag])).build(selection)
    try:
        assert [a.get_ylim() for a in plain.axes] == [a.get_ylim() for a in shared.axes]
    finally:
        plt.close(plain)
        plt.close(shared)


def test_center_legends_keep_only_estimates_and_preserve_duplicate_peak_entries():
    figure = build_voltage_mean_summary(metal_result("Au"), "region-one")
    try:
        absolute = figure.axes[1]
        labels = [text.get_text() for text in absolute.get_legend().get_texts()]
        assert labels == ["1.2 ± 0.0", "1.2 ± 0.0"]
        markers = [line.get_marker() for line in absolute.lines if line.get_gid() == "mean-absolute-center"]
        assert len(set(markers)) == 2
        assert [line.get_marker() for line in absolute.get_legend().legend_handles] == markers
        assert figure.axes[4].get_legend() is None
        assert figure.axes[5].get_legend() is None
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes[1:4]:
            assert not axis.get_legend().get_window_extent(renderer).overlaps(
                axis.title.get_window_extent(renderer))
    finally:
        plt.close(figure)


def test_folder_peer_replacement_invalidates_all_cached_scales(monkeypatch):
    from sers_panel.sections.folder_gallery import FolderPlotGallery

    monkeypatch.setattr(FolderPlotGallery, "render_preview", lambda self: None)
    gallery = FolderPlotGallery()
    au, ag = metal_result("Au"), metal_result("Ag")
    gallery.update({"au": au, "ag": ag}, {}, saved=False)
    old_registry = gallery.registry("au")
    selection = GallerySelection("region-one", "voltage", "voltage-set-mean")
    before = old_registry.build(selection)
    replacement = metal_result("Ag")
    for fit in replacement.region_results[0].fits:
        fit.components = tuple(replace(c, height=c.height * 3) for c in fit.components)
    gallery.update({"au": au, "ag": replacement}, {}, saved=False)
    after = gallery.registry("au").build(selection)
    try:
        assert gallery.registry("au") is not old_registry
        assert after.axes[5].get_ylim()[1] > before.axes[5].get_ylim()[1]
    finally:
        plt.close(before)
        plt.close(after)
