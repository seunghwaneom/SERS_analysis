from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, current_thread, main_thread
from time import monotonic, sleep
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest

from sers_core import plotting
from sers_core.gallery_rendering import (
    AnalysisGalleryRegistry, GalleryRenderWorker, GallerySelection, MATPLOTLIB_LOCK,
)
from sers_core.types import MANDATORY_GALLERY_FIGURE_NAMES, OPTIONAL_GALLERY_FIGURE_NAMES
import test_visual_workflow as fixtures


def scientific_result(*, correlated=True):
    factory = fixtures.VisualWorkflowTests()
    result = (factory._correlated_scientific_plot_result()[0] if correlated
              else factory._scientific_plot_result())
    for index, fit in enumerate(result.region_results[0].fits):
        x = fit.x_roi
        fit.fitted_y = sum(plotting.component_curve(fit, component, x) for component in fit.components)
        fit.y_roi = fit.fitted_y + (index + 1) * 0.01 * np.cos(np.arange(len(x)))
        fit.x_corrected = x
        fit.y_corrected = fit.y_roi
        fit.rmse = float(np.sqrt(np.mean((fit.y_roi - fit.fitted_y) ** 2)))
    return result


def wait_result(worker, timeout=5.0):
    until = monotonic() + timeout
    while monotonic() < until:
        results = worker.poll()
        if results:
            return results
        sleep(0.01)
    raise AssertionError(f"Renderer timed out in state {worker.state}")


def close_figure(figure):
    with MATPLOTLIB_LOCK:
        plt.close(figure)
        figure.clear()


@pytest.mark.parametrize(("units", "normalization", "drop_last", "expected"), [
    ((None,) * 6, "none", False, "units unknown"),
    (("counts",) * 6, "none", False, "counts"),
    (("photons",) * 6, "none", False, "photons"),
    (("None",) * 6, "none", False, "units unknown"),
    (("counts",) * 5 + (None,), "none", False, "units unknown"),
    (("counts",) * 5 + ("photons",), "none", False, "units unknown"),
    (("counts",) * 6, "none", True, "units unknown"),
    ((None,) * 6, "minmax", False, "normalized units"),
    (("photons",) * 6, "background_match", False, "normalized units"),
])
def test_f07_quality_units_require_shared_explicit_metadata(
        units, normalization, drop_last, expected):
    from sers_core.types import SpectralRecord

    base = scientific_result()
    fits = base.region_results[0].fits
    records = []
    for fit, unit in zip(fits, units):
        metadata = {"acquisition_header": {"normalized": {"data_type": "Counts"}}}
        if unit is not None:
            metadata["intensity_units"] = unit
        records.append(SpectralRecord(
            filepath=fit.filepath, datetime=None, voltage=fit.voltage, suffix=1,
            spot_folder=fit.spot_folder, spot_letter=fit.spot_letter,
            wavenumbers=fit.x_roi.copy(), intensities=fit.y_roi.copy(), metadata=metadata,
        ))
    if drop_last:
        records = records[:-1]
    plan = fixtures.VisualWorkflowTests()._intensity_plan(base, {"normalization": normalization})
    result = replace(base, records=tuple(records), raw_records=tuple(records), plan=plan)
    arrays = tuple((fit.x_roi.copy(), fit.y_roi.copy(), fit.fitted_y.copy()) for fit in fits)
    parameters = tuple((fit.components, fit.rmse) for fit in fits)
    representative = plotting.representative_fit(result)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection("region-one"))
    try:
        assert plotting._result_intensity_units(result) == expected
        if expected != "units unknown":
            assert all(axis.get_ylabel().endswith(f"({expected})") for axis in figure.axes)
        observed = next(line for line in figure.axes[0].lines if line.get_label() == "observed")
        np.testing.assert_array_equal(observed.get_xdata(), representative.x_roi)
        np.testing.assert_array_equal(observed.get_ydata(), representative.y_roi)
        np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(),
                                      representative.y_roi - representative.fitted_y)
        assert tuple((fit.components, fit.rmse) for fit in fits) == parameters
        for fit, (x, y, fitted) in zip(fits, arrays):
            np.testing.assert_array_equal(fit.x_roi, x)
            np.testing.assert_array_equal(fit.y_roi, y)
            np.testing.assert_array_equal(fit.fitted_y, fitted)
    finally:
        close_figure(figure)


def test_registry_is_lazy_and_retains_every_gallery_key():
    result = scientific_result()
    with patch.object(plotting, "_subplots", side_effect=AssertionError("eager figure")):
        registry = AnalysisGalleryRegistry(result)
        assert registry.region_ids == ("region-one",)
        assert registry.spots("region-one") == ("A", "B")
        assert registry.voltages("region-one", "B") == (-1.0, 0.0, 1.0)
        assert "cm⁻¹" in registry.region_labels["region-one"]
        assert registry.choices("quality", "region-one")[0][0] == "representative-fit-residual"
    expected = set(MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES)
    assert {entry.figure_name for entry in registry.ordered_manifest} == expected
    assert not any(entry.rendered for entry in registry.ordered_manifest)
    assert {entry.figure_name for entry in registry.ordered_manifest if entry.mandatory} == set(MANDATORY_GALLERY_FIGURE_NAMES)


def test_quality_selection_preserves_default_and_can_select_worst_residual():
    result = scientific_result()
    region = result.region_results[0]
    expected, reason = plotting._gallery_representative_fit(region)
    assert reason is None
    assert plotting.representative_fit(result) is expected
    assert plotting.representative_fit(result, mode="worst_residual") is region.fits[-1]
    selected = plotting.representative_fit(result, spot_id="B", voltage=-1.0)
    assert selected.spot_letter == "B" and selected.voltage == -1.0
    assert plotting.representative_fit(result, spot_id="missing") is None
    with pytest.raises(ValueError, match="Representative mode"):
        plotting.representative_fit(result, mode="unknown")


def test_quality_has_exact_native_curves_short_components_and_method_details():
    result = scientific_result()
    fit = plotting.representative_fit(result)
    registry = AnalysisGalleryRegistry(result)
    figure = registry.build(GallerySelection("region-one"))
    try:
        axis, residual = figure.axes
        lines = {line.get_label(): line for line in axis.lines}
        assert set(lines) == {"observed", "total fit", "P1", "P2"}
        np.testing.assert_array_equal(lines["observed"].get_xdata(), fit.x_roi)
        np.testing.assert_array_equal(lines["observed"].get_ydata(), fit.y_roi)
        np.testing.assert_array_equal(lines["total fit"].get_ydata(), fit.fitted_y)
        for index, component in enumerate(fit.components):
            line = lines[f"P{index + 1}"]
            np.testing.assert_array_equal(line.get_ydata(), plotting.component_curve(fit, component, fit.x_roi))
            assert line.get_color() == plotting.component_style(index)["color"]
            assert line.get_linestyle() == plotting.component_style(index)["ls"]
        np.testing.assert_allclose(residual.lines[0].get_ydata(), fit.y_roi - fit.fitted_y)
        details = "\n".join(text.get_text() for text in figure.texts)
        assert "centers fitted independently" in details and "GLS" in details
        assert "Peak height is not area" in details and "unavailable SE is not zero" in details
        assert "Converged" in axis.get_title(loc="left") and "RMSE" in axis.get_title(loc="left")
    finally:
        close_figure(figure)


def test_covariance_differences_include_cross_terms_and_reject_missing_scope():
    result = scientific_result()
    region = result.region_results[0]
    left, right = region.fits[:2]
    index = plotting.center_covariance_index(region)
    covariance = next(iter(index.values()))[0]
    expected = np.sqrt(covariance.values[0, 0] + covariance.values[2, 2] - 2 * covariance.values[0, 2])
    actual = plotting.center_difference_standard_error(index, left, left.components[0], right, right.components[0])
    assert actual == pytest.approx(expected, rel=1e-14)
    assert actual != pytest.approx(np.sqrt(covariance.values[0, 0] + covariance.values[2, 2]), rel=1e-4)
    assert plotting.center_difference_standard_error(index, left, left.components[0], left, left.components[0]) == 0.0
    assert plotting.center_difference_standard_error({}, left, left.components[0], right, right.components[0]) is None
    region.voltage_matrices = ()
    assert plotting.center_covariance_index(region) == {}


def test_voltage_summary_uses_spot_references_and_covariance_errorbars():
    result = scientific_result()
    figure = AnalysisGalleryRegistry(result).build(GallerySelection("region-one", "voltage", "global-fit-voltage-set"))
    try:
        shift = next(axis for axis in figure.axes if axis.get_title().startswith("Relative peak shift"))
        series = [line for line in shift.lines if line.get_label().startswith("P")]
        assert len(series) == 4
        for line in series:
            assert line.get_ydata()[list(line.get_xdata()).index(0.0)] == 0.0
        separation = next(axis for axis in figure.axes if axis.get_title().startswith("Adjacent peak separation"))
        assert len([item for item in separation.containers if isinstance(item, ErrorbarContainer)]) == 2
        first = next(item for item in separation.containers if isinstance(item, ErrorbarContainer))
        widths = [(segment[1, 1] - segment[0, 1]) / 2 for segment in first.lines[2][0].get_segments()]
        index = plotting.center_covariance_index(result.region_results[0])
        fits = [fit for fit in result.region_results[0].fits if fit.spot_letter == "A"]
        expected = [plotting.center_difference_standard_error(index, fit, fit.components[1], fit, fit.components[0]) for fit in fits]
        np.testing.assert_allclose(widths, expected, rtol=1e-12, atol=1e-12)
        stack = next(axis for axis in figure.axes if axis.get_title().startswith("Corrected stacked"))
        assert [text.get_text() for text in stack.get_legend().get_texts()] == ["observed", "fit"]
    finally:
        close_figure(figure)


def test_unavailable_covariance_is_named_and_not_drawn_as_zero():
    result = scientific_result(correlated=False)
    figure = AnalysisGalleryRegistry(result).build(GallerySelection("region-one", "voltage", "global-fit-voltage-set"))
    try:
        for axis in figure.axes:
            if "±1 SE" in axis.get_title():
                assert not any(isinstance(item, ErrorbarContainer) for item in axis.containers)
        assert any("SE unavailable" in text.get_text() for text in figure.texts)
    finally:
        close_figure(figure)


def test_voltage_map_interpolates_distinct_native_grids():
    result = scientific_result()
    changed = result.region_results[0].fits[1]
    changed.x_roi = changed.x_roi + 0.005
    changed.x_corrected = changed.x_roi
    figure = AnalysisGalleryRegistry(result).build(GallerySelection("region-one", "voltage", "global-fit-voltage-set"))
    try:
        map_axis = next(axis for axis in figure.axes if axis.get_title() == "fitted intensity map")
        ordered = sorted(result.region_results[0].fits, key=lambda fit: (fit.voltage, fit.filepath))
        expected = np.interp(ordered[0].x_roi, changed.x_roi, changed.fitted_y)
        row = next(index for index, fit in enumerate(ordered) if fit is changed)
        np.testing.assert_array_equal(map_axis.images[0].get_array()[row], expected)
        assert not np.array_equal(expected, changed.fitted_y)
    finally:
        close_figure(figure)


@pytest.mark.parametrize("category", ["quality", "voltage", "evidence"])
def test_selected_png_axis_labels_remain_inside_canvas(category):
    figure = AnalysisGalleryRegistry(scientific_result()).build(GallerySelection("region-one", category))
    try:
        with MATPLOTLIB_LOCK:
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            bounds = figure.bbox
            title_box = figure._suptitle.get_window_extent(canvas.get_renderer())
            for axis in figure.axes:
                if axis.get_title():
                    assert not title_box.overlaps(axis.title.get_window_extent(canvas.get_renderer()))
                for label in (axis.xaxis.label, axis.yaxis.label):
                    if label.get_text() and label.get_visible():
                        box = label.get_window_extent(canvas.get_renderer())
                        assert bounds.x0 <= box.x0 <= box.x1 <= bounds.x1
                        assert bounds.y0 <= box.y0 <= box.y1 <= bounds.y1
    finally:
        close_figure(figure)


@pytest.mark.parametrize("nonuniform", [False, True])
def test_chi_square_lines_never_join_spots_and_map_rows_keep_voltage_identity(nonuniform):
    result = scientific_result()
    for fit in result.region_results[0].fits:
        fit.sigma = np.full_like(fit.y_roi, 0.02)
    if nonuniform:
        for fit in result.region_results[0].fits:
            fit.voltage = {-1.0: -0.8, 0.0: 0.1, 1.0: 0.5}[fit.voltage]
    figure = AnalysisGalleryRegistry(result).build(GallerySelection("region-one", "voltage", "global-fit-voltage-set"))
    try:
        axis = next(axis for axis in figure.axes if axis.get_title() == "Fit quality")
        assert {line.get_label() for line in axis.lines} == {"Spot A", "Spot B"}
        for line in axis.lines:
            fits = [fit for fit in result.region_results[0].fits if fit.spot_letter == line.get_label()[-1]]
            np.testing.assert_array_equal(line.get_xdata(), [fit.voltage for fit in fits])
            np.testing.assert_allclose(line.get_ydata(), [
                np.sum(((fit.y_roi - fit.fitted_y) / 0.02) ** 2) for fit in fits
            ])
        map_axis = next(axis for axis in figure.axes if axis.get_title() == "fitted intensity map")
        ordered = sorted(result.region_results[0].fits, key=lambda fit: (fit.voltage, fit.filepath))
        np.testing.assert_array_equal(map_axis.images[0].get_array(), np.vstack([fit.fitted_y for fit in ordered]))
        assert map_axis.get_ylabel() == "Spectrum (spot · voltage)"
        assert [tick.get_text() for tick in map_axis.get_yticklabels()] == [f"{fit.spot_letter} · {fit.voltage:g} V" for fit in ordered]
        np.testing.assert_array_equal(map_axis.images[0].get_extent()[2:], (-0.5, 5.5))
    finally:
        close_figure(figure)


def test_forest_bars_are_one_standard_error_and_unavailable_has_no_bar():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    figure = plotting.build_aggregate_slope_forest_figure(region)
    try:
        axis = figure.axes[0]
        errors = [item for item in axis.containers if isinstance(item, ErrorbarContainer)]
        assert len(errors) == 2
        for container, spot in zip(errors, region.spot_slopes[:2]):
            segment = container.lines[2][0].get_segments()[0]
            np.testing.assert_allclose(segment[:, 0], [spot.slope - spot.standard_error, spot.slope + spot.standard_error])
        aggregate = region.aggregate_slopes[0]
        span = axis.collections[-1].get_segments()[0]
        np.testing.assert_allclose(span[:, 0], [aggregate.mean_slope - aggregate.standard_error, aggregate.mean_slope + aggregate.standard_error])
        assert not figure.axes[1].containers
        assert any("uncertainty unavailable" in item.get_text() for item in figure.axes[1].get_legend().get_texts())
    finally:
        close_figure(figure)


def test_registry_spot_filter_can_skip_empty_voltage_sets():
    registry = AnalysisGalleryRegistry(scientific_result())
    figure = registry.build(GallerySelection("region-one", "voltage", "global-fit-voltage-set", spot_id="missing"))
    try:
        assert not any(axis.has_data() for axis in figure.axes)
        assert any(text.get_text() for axis in figure.axes for text in axis.texts)
    finally:
        close_figure(figure)


class TinyRegistry:
    def __init__(self):
        self.calls = []
        self.figures = []
        self.entered = Event()
        self.release = Event()

    def build(self, selection):
        self.calls.append((selection, current_thread()))
        if selection.figure_name == "blocked":
            self.entered.set()
            if not self.release.wait(5):
                raise RuntimeError("test release timed out")
        if selection.figure_name == "failed":
            raise ValueError("Synthetic render failure")
        figure, axis = plotting._subplots(figsize=(2, 1))
        axis.plot([0, 1], [0, 1])
        axis.set_title(selection.figure_name or "quality")
        self.figures.append(figure)
        return figure


def test_worker_encodes_png_off_ui_thread_and_cache_is_bounded():
    registry = TinyRegistry()
    before = set(plt.get_fignums())
    worker = GalleryRenderWorker(registry, max_cache_bytes=12_000)
    selection = GallerySelection("region-one")
    try:
        with patch.object(plt, "figure", side_effect=AssertionError("GUI figure factory called")):
            generation = worker.request(selection)
            image, = wait_result(worker)
            assert (image.generation, image.state) == (generation, "ready")
            assert image.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            assert image.render_seconds > 0
            assert registry.calls[0][1] is not main_thread()
            assert worker.active_figures == 0 and not registry.figures[0].axes
            worker.request(selection)
            cached, = wait_result(worker)
            assert cached.png_bytes == image.png_bytes
            assert len(registry.calls) == 1
            for index in range(5):
                worker.request(replace(selection, figure_name=f"figure {index}"))
                assert wait_result(worker)[0].state == "ready"
                assert worker.cache_bytes <= 12_000
            worker.request(selection)
            assert wait_result(worker)[0].state == "ready"
            assert len(registry.calls) == 7
        assert set(plt.get_fignums()) == before
    finally:
        worker.close(wait=True)
    assert not worker.alive and worker.state == "closed" and worker.cache_bytes == 0


def test_worker_discards_late_selection_and_invalidated_results():
    registry = TinyRegistry()
    worker = GalleryRenderWorker(registry)
    try:
        worker.request(GallerySelection("region-one", figure_name="blocked"))
        assert registry.entered.wait(2)
        assert worker.active_figures == 1
        selection = GallerySelection("region-one", figure_name="latest")
        generation = worker.request(selection)
        registry.release.set()
        image, = wait_result(worker)
        assert (image.generation, image.selection, image.state) == (generation, selection, "ready")
        assert worker.poll() == ()
        worker.invalidate()
        assert worker.poll() == () and worker.state == "idle"
        assert all(not figure.axes for figure in registry.figures)
    finally:
        registry.release.set()
        worker.close(wait=True)


def test_worker_error_and_nonblocking_close_do_not_publish_stale_output():
    registry = TinyRegistry()
    worker = GalleryRenderWorker(registry)
    try:
        worker.request(GallerySelection("region-one", figure_name="failed"))
        failure, = wait_result(worker)
        assert failure.state == "error" and "Synthetic render failure" in failure.error
        assert failure.png_bytes == b"" and worker.active_figures == 0
        worker.request(GallerySelection("region-one", figure_name="blocked"))
        assert registry.entered.wait(2)
        start = monotonic()
        worker.close()
        assert monotonic() - start < 0.2
        assert worker.state == "closed" and worker.poll() == ()
        registry.release.set()
        worker.close(wait=True)
        assert not worker.alive and worker.poll() == ()
        assert all(not figure.axes for figure in registry.figures)
        with pytest.raises(RuntimeError, match="closed"):
            worker.request(GallerySelection("region-one"))
    finally:
        registry.release.set()
        worker.close(wait=True)


def test_worker_lock_wait_does_not_block_requesting_ui_thread():
    registry = TinyRegistry()
    worker = GalleryRenderWorker(registry)
    try:
        with MATPLOTLIB_LOCK:
            start = monotonic()
            worker.request(GallerySelection("region-one"))
            assert monotonic() - start < 0.2
            assert worker.state == "pending" and worker.poll() == ()
            assert not registry.calls
        assert wait_result(worker)[0].state == "ready"
    finally:
        worker.close(wait=True)


def test_streamed_export_releases_previous_figure_before_creating_next(tmp_path: Path):
    result = scientific_result()
    original = plotting.iter_staged_center_voltage_figures
    produced = []

    def tracked(*args, **kwargs):
        for key, figure in original(*args, **kwargs):
            assert all(not previous.axes for previous in produced)
            produced.append(figure)
            yield key, figure

    with patch.object(plotting, "iter_staged_center_voltage_figures", tracked):
        paths = plotting.export_staged_center_voltage_plots(result, tmp_path / "plots")
    assert len(paths) == len(produced) == 2
    assert all(not figure.axes for figure in produced)
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths.values())
    assert (tmp_path / "plots" / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME).is_file()


def test_export_filesystem_callbacks_do_not_hold_matplotlib_lock(tmp_path: Path):
    result = scientific_result()
    destination = tmp_path / "plots"
    destination.mkdir()
    (destination / "keep.txt").write_text("keep", encoding="utf-8")
    checked = []

    def lock_available():
        acquired = MATPLOTLIB_LOCK.acquire(blocking=False)
        if acquired:
            MATPLOTLIB_LOCK.release()
        return acquired

    with ThreadPoolExecutor(max_workers=1) as probe:
        def checked_operation(name, function):
            def invoke(*args, **kwargs):
                assert probe.submit(lock_available).result(timeout=2), name
                checked.append(name)
                return function(*args, **kwargs)
            return invoke

        with (
            patch.object(plotting.shutil, "copytree", checked_operation("copy", plotting.shutil.copytree)),
            patch.object(plotting, "_sha256_file", checked_operation("hash", plotting._sha256_file)),
            patch.object(plotting.os, "replace", checked_operation("promote", plotting.os.replace)),
        ):
            plotting.export_staged_center_voltage_plots(result, destination)
    assert {"copy", "hash", "promote"} <= set(checked)
    assert (destination / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_low_r2_rule_flags_only_robust_outliers():
    flags = plotting.flag_low_r2_spots({"A": 0.95, "B": 0.93, "C": 0.96, "D": 0.94, "E": 0.40})
    assert flags["status"] == "applied" and flags["excluded"] == ("E",)
    assert flags["threshold"] == pytest.approx(0.94 - 3 * 1.4826 * 0.01)
    assert plotting.flag_low_r2_spots({"A": 0.9, "B": 0.1, "C": 0.8})["status"] == "too_few_spots"
    zero = plotting.flag_low_r2_spots({"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.2})
    assert zero["status"] == "zero_spread" and zero["excluded"] == ()
    assert plotting.flag_low_r2_spots({"A": 0.9, "B": None, "C": 0.8, "D": 0.85})["evaluated_spots"] == 3


def _mean_marker_x(figure):
    axis = figure.axes[0]
    marker = next(line for line in axis.lines if line.get_marker() == "D")
    return float(marker.get_xdata()[0])


def test_spot_mean_slope_highlights_low_r2_without_changing_the_mean():
    region = scientific_result(correlated=False).region_results[0]
    template = next(item for item in region.spot_slopes if item.slope is not None)
    slopes = {"A": 1.0, "B": 1.2, "C": 0.9, "D": 1.1, "E": 5.0}
    spots = tuple(replace(template, spot_id=spot, slope=value) for spot, value in slopes.items())
    r2 = {"A": 0.95, "B": 0.93, "C": 0.96, "D": 0.94, "E": 0.40}
    region = replace(region, spot_slopes=spots)
    voltages = np.array([-1.0, 0.0, 1.0])
    trends = {}
    for item in spots:
        noise = np.sqrt((1.0 / r2[item.spot_id] - 1.0) / 3.0)
        centers = 2000.0 + voltages + noise * np.array([1.0, -2.0, 1.0])
        trends[item.identity] = {
            "voltages": voltages, "centers": centers,
            "residuals": centers - (2000.0 + voltages),
        }
    with patch.object(plotting, "_region_center_trends", return_value=trends):
        plain = plotting.build_spot_mean_slope_figure(region)
        highlighted = plotting.build_spot_mean_slope_figure(region, highlight_low_r2_spots=True)
    try:
        for figure in (plain, highlighted):
            assert _mean_marker_x(figure) == pytest.approx(np.mean(list(slopes.values())))
        assert any("low R²" in text.get_text() for text in highlighted.axes[0].texts)
        assert not any("low R²" in text.get_text() for text in plain.axes[0].texts)
    finally:
        close_figure(plain)
        close_figure(highlighted)


def test_registry_passes_low_r2_option_to_mean_slope_figure():
    registry = AnalysisGalleryRegistry(scientific_result())
    assert "spot-mean-slope" in dict(registry.choices("voltage", "region-one"))
    for flag in (False, True):
        figure = registry.build(GallerySelection("region-one", "voltage", "spot-mean-slope",
                                                 highlight_low_r2_spots=flag))
        try:
            assert ("highlighted" in figure._suptitle.get_text()) is flag
        finally:
            close_figure(figure)


def test_spot_mean_slope_merges_candidates_sharing_a_component():
    region = scientific_result(correlated=False).region_results[0]
    template = next(item for item in region.spot_slopes if item.slope is not None)
    spots = tuple(replace(template, spot_id=spot, slope=value,
                          candidate_id=template.candidate_id if spot in "ABC" else "candidate-other")
                  for spot, value in {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}.items())
    region = replace(region, spot_slopes=spots)
    with patch.object(plotting, "_region_center_trends", return_value={}), \
            patch.object(plotting, "_component_position", return_value=1):
        figure = plotting.build_spot_mean_slope_figure(region)
    try:
        assert len(figure.axes) == 3
        assert _mean_marker_x(figure) == pytest.approx(2.5)
        assert "2 candidates, assignments kept" in figure.axes[0].get_title()
    finally:
        close_figure(figure)


@pytest.mark.parametrize(("centers", "expected_r2", "expected_ratio"), [
    ([10.0, 11.0, 13.0], 27.0 / 28.0, 9.0 / 7.0),
    ([10.0, 10.0, 10.0], None, None),
    ([2214.8] * 7, None, None),
    ([10.0, 12.0, 10.0], 0.0, 39.0 / 4.0),
    ([10.0, 11.0], 1.0, 4.0),
])
def test_spot_mean_slope_separates_ols_r2_from_existing_trend_error(
        centers, expected_r2, expected_ratio):
    region = scientific_result(correlated=False).region_results[0]
    template = next(item for item in region.spot_slopes if item.slope is not None)
    spot = replace(template, spot_id="A", slope=3.0)
    region = replace(region, spot_slopes=(spot,))
    centers = np.asarray(centers)
    voltages = np.arange(len(centers), dtype=float) - 1.0
    trends = {spot.identity: {
        "voltages": voltages, "centers": centers,
        "residuals": centers - (12.0 + 3.0 * voltages),
    }}
    with patch.object(plotting, "_region_center_trends", return_value=trends):
        figure = plotting.build_spot_mean_slope_figure(region)
    try:
        assert len(figure.axes) == 3
        assert _mean_marker_x(figure) == 3.0
        for axis, expected in zip(figure.axes[1:], (expected_r2, expected_ratio)):
            if expected is None:
                assert any("undefined" in text.get_text() for text in axis.texts)
            else:
                assert axis.patches[0].get_width() == pytest.approx(expected, abs=1e-12)
                assert axis.get_xlim()[1] > expected
    finally:
        close_figure(figure)


def test_spot_mean_voltage_view_is_an_equal_weight_mean_of_records():
    result = scientific_result()
    region_id = result.region_results[0].region.region_id
    view = plotting.spot_mean_voltage_view(result, region_id)
    rows = [row for row in view["rows"] if row["reason"] is None]
    assert rows and view["display_only"] and view["registered_aggregation_unchanged"]
    for row in rows:
        np.testing.assert_allclose(row["mean_residual"], row["mean_observed"] - row["mean_fitted"])
        fits = [fit for fit in result.region_results[0].fits if fit.voltage == row["voltage"]]
        scales = [view["spot_scales"][plotting._fit_spot_identity(fit)] for fit in fits]
        curves = [plotting._fit_curve_xy(fit) for fit in fits]
        np.testing.assert_allclose(row["mean_fitted"], np.mean([c[2] / s for c, s in zip(curves, scales)], axis=0))
        if row["spot_count"] > 1:
            np.testing.assert_allclose(row["spot_sd"],
                                       np.std([c[1] / s for c, s in zip(curves, scales)], axis=0, ddof=1))


def test_checked_spot_mean_averages_only_the_checked_spots_with_their_own_scales():
    result = scientific_result()
    region_id = result.region_results[0].region.region_id
    every = plotting.spot_mean_voltage_view(result, region_id)
    assert len(every["eligible_spots"]) > 1
    assert every["common_spots"] == every["eligible_spots"]
    same = plotting.spot_mean_voltage_view(result, region_id, every["eligible_spots"])
    for left, right in zip(every["rows"], same["rows"]):
        if left["reason"] is None:
            np.testing.assert_array_equal(left["mean_observed"], right["mean_observed"])
    checked = every["eligible_spots"][:1]
    view = plotting.spot_mean_voltage_view(result, region_id, checked)
    assert view["common_spots"] == checked and view["spot_scales"] == every["spot_scales"]
    for row in (row for row in view["rows"] if row["reason"] is None):
        assert row["spot_count"] == 1 and row["spot_sd"] is None
        fits = [fit for fit in result.region_results[0].fits
                if fit.voltage == row["voltage"] and plotting._fit_spot_identity(fit) == checked[0]]
        expected = np.mean([plotting._fit_curve_xy(fit)[1] for fit in fits], axis=0)
        np.testing.assert_allclose(row["mean_observed"], expected / every["spot_scales"][checked[0]])


def test_checked_vs_all_spot_mean_figure_builds_and_explains_an_empty_check():
    registry = AnalysisGalleryRegistry(scientific_result())
    spots = registry.spots("region-one")
    for spot_ids, text in ((spots[:1], "Checked SPOTs vs all SPOTs"), ((), "no SPOT checked")):
        figure = registry.build(GallerySelection("region-one", "voltage", "spot-mean-selection",
                                                 spot_ids=tuple(spot_ids)))
        try:
            shown = figure._suptitle.get_text() if figure._suptitle else figure.axes[0].texts[0].get_text()
            assert text in shown
        finally:
            close_figure(figure)


def test_all_spots_fits_by_potential_shows_the_spot_mean_and_residual_map_builds():
    registry = AnalysisGalleryRegistry(scientific_result())
    assert dict(registry.choices("quality", "region-one"))["residual-atlas"]
    for selection, title in (
        (GallerySelection("region-one", "voltage", "spot-mean-voltage-fit"), "mean over SPOTs"),
        (GallerySelection("region-one", "quality", "residual-atlas"), "Residual map"),
    ):
        figure = registry.build(selection)
        try:
            assert title in figure._suptitle.get_text()
        finally:
            close_figure(figure)


@pytest.mark.parametrize("voltage_count", [1, 3])
def test_spot_mean_spectra_use_discrete_colors_without_shading_or_curve_labels(voltage_count):
    result = scientific_result()
    region = result.region_results[0]
    voltages = sorted({fit.voltage for fit in region.fits})[:voltage_count]
    region = replace(region, fits=tuple(fit for fit in region.fits if fit.voltage in voltages))
    result = replace(result, region_results=(region,))
    figure = AnalysisGalleryRegistry(result).build(
        GallerySelection(region.region.region_id, "voltage", "spot-mean-voltage-fit"))
    try:
        FigureCanvasAgg(figure).draw()
        stack, residual = figure.axes[:2]
        colorbar = figure.axes[-1]
        assert not stack.collections
        assert not stack.texts
        assert len(stack.get_legend().get_texts()) == 2
        np.testing.assert_allclose(colorbar.get_yticks(), voltages)
        blocks = colorbar.collections[-1]
        assert len(blocks.get_facecolors()) == len(voltages)
        for index, color in enumerate(blocks.get_facecolors()):
            np.testing.assert_allclose(stack.lines[2 * index].get_color(), color)
            np.testing.assert_allclose(residual.lines[2 * index + 1].get_color(), color)
    finally:
        close_figure(figure)


@pytest.mark.parametrize("spot_count", [1, 2])
def test_spot_mean_peak_heights_show_equal_spot_means_and_sample_sd(spot_count):
    result = scientific_result()
    region = result.region_results[0]
    spots = sorted({plotting._fit_spot_identity(fit) for fit in region.fits})[:spot_count]
    fits = [fit for fit in region.fits if plotting._fit_spot_identity(fit) in spots]
    repeated = replace(
        fits[0], filepath=fits[0].filepath + "-repeat",
        components=tuple(replace(component, height=component.height * 3) for component in fits[0].components),
        fitted_y=fits[0].fitted_y * 3, y_roi=fits[0].y_roi * 3,
    )
    fits.append(repeated)
    fits = [replace(fit, components=tuple(reversed(fit.components))) if index % 2 else fit
            for index, fit in enumerate(fits)]
    result = replace(result, region_results=(replace(region, fits=tuple(fits)),))
    voltages = sorted({fit.voltage for fit in fits})
    scales = {
        spot: np.mean([
            np.mean([np.max(fit.fitted_y) for fit in fits
                     if plotting._fit_spot_identity(fit) == spot and fit.voltage == voltage])
            for voltage in voltages])
        for spot in spots
    }
    figure = AnalysisGalleryRegistry(result).build(
        GallerySelection(region.region.region_id, "voltage", "spot-mean-voltage-fit"))
    try:
        axis = next(axis for axis in figure.axes if axis.get_xlabel() == "Potential (V)")
        points = [line for line in axis.lines if line.get_gid() == "mean-component-height"]
        assert len(points) == len(region.fits[0].components)
        for index, component in enumerate(region.fits[0].components):
            values = np.asarray([
                [np.mean([item.height for fit in fits
                          if plotting._fit_spot_identity(fit) == spot and fit.voltage == voltage
                          for item in fit.components if item.candidate_id == component.candidate_id
                          and item.component_id == component.component_id]) / scales[spot]
                 for voltage in voltages]
                for spot in spots
            ])
            np.testing.assert_allclose(points[index].get_xdata(), voltages)
            np.testing.assert_allclose(points[index].get_ydata(), values.mean(axis=0))
            assert points[index].get_linestyle() == "None"
            if spot_count > 1:
                segments = axis.containers[index].lines[2][0].get_segments()
                expected = values.mean(axis=0)
                sd = values.std(axis=0, ddof=1)
                np.testing.assert_allclose(
                    np.asarray(segments)[:, :, 1], np.column_stack((expected - sd, expected + sd)))
        if spot_count == 1:
            assert not axis.containers
            assert any("SD unavailable" in text.get_text() for text in axis.texts)
    finally:
        close_figure(figure)


def test_final_status_rows_count_fits_and_quantification():
    result = scientific_result()
    rows = plotting.final_status_rows(result)
    region = result.region_results[0]
    assert len(rows) == len(result.region_results)
    row = rows[0]
    assert row["region_id"] == region.region.region_id
    assert row["fitted"] == sum(1 for fit in region.fits if fit.success)
    assert row["failed"] == sum(1 for fit in region.fits if not fit.success)
    assert row["center_quantification"] in {"allowed", "withheld", "unavailable"}
    assert row["qc_fully_normal"] == (row["failed"] == 0 and row["duplicates"] == 0
                                      and row["baseline_criterion_unmet"] == 0
                                      and row["center_quantification"] == "allowed"
                                      and bool(row["trend_permissions"])
                                      and all(item.trend_quantification == "allowed"
                                              for item in row["trend_permissions"])
                                      and not any(fit.warnings for fit in region.fits)
                                      and not any(item.warning_codes for item in region.recommendation.assessments
                                                  if item.choice == region.final_decision.choice))


def test_protocol_observables_and_shape_summary_build_without_touching_results():
    registry = AnalysisGalleryRegistry(scientific_result())
    for category, name, expected in (("voltage", "protocol-observables", ("C(V) and A(V)", "not computed")),
                                     ("evidence", "shape-summary", ("Shape summary",))):
        assert name in dict(registry.choices(category, "region-one"))
        figure = registry.build(GallerySelection("region-one", category, name))
        try:
            texts = [figure._suptitle.get_text() if figure._suptitle is not None else ""]
            texts += [text.get_text() for axis in figure.axes for text in axis.texts]
            assert any(word in text for word in expected for text in texts)
        finally:
            close_figure(figure)


def test_within_spot_scales_make_spot_means_independent_of_each_spot_intensity():
    x = np.linspace(0.0, 1.0, 5)
    peak = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    curves = {(volt, spot): [(x, factor * (1 + volt) * peak, factor * (1 + volt) * peak)]
              for volt in (0.0, 1.0) for spot, factor in (("A", 1.0), ("B", 10.0))}
    scales = plotting.within_spot_scales(curves, ["A", "B"], [0.0, 1.0])
    assert scales["B"] == pytest.approx(10.0 * scales["A"])
    for volt in (0.0, 1.0):
        a, b = (curves[(volt, spot)][0][2] / scales[spot] for spot in ("A", "B"))
        np.testing.assert_allclose(a, b)


def test_peak_vs_potential_uses_the_registered_slope_and_marks_withheld_centres():
    region = scientific_result(correlated=False).region_results[0]
    summary = plotting.peak_vs_potential_summary(region)
    aggregates = {(item.candidate_id, item.component_id): item.mean_slope for item in region.aggregate_slopes}
    assert summary["components"] and summary["display_only"] is True
    for item in summary["components"]:
        assert item["aggregate_slope"] == aggregates.get((item["candidate_id"], item["component_id"]))
        assert {spot["spot_id"] for spot in item["spots"]} == {
            slope.spot_id for slope in region.spot_slopes
            if (slope.candidate_id, slope.component_id) == (item["candidate_id"], item["component_id"])}
        slopes = [spot["slope"] for spot in item["spots"] if spot["slope"] is not None]
        assert item["spot_slope_n"] == len(slopes)
        assert item["spot_slope_mean"] == pytest.approx(np.mean(slopes))
        if len(slopes) > 1:
            assert item["spot_slope_se"] == pytest.approx(np.std(slopes, ddof=1) / np.sqrt(len(slopes)))
        fit = item["spot_mean_centre_fit"]
        if fit["slope"] is not None:
            expected = np.polyfit(fit["voltages"], fit["centers"], 1)[0]
            assert fit["slope"] == pytest.approx(expected) and fit["standard_error"] >= 0
    registry = AnalysisGalleryRegistry(scientific_result(correlated=False))
    assert "peak-vs-potential" in dict(registry.choices("voltage", "region-one"))
    figure = registry.build(GallerySelection("region-one", "voltage", "peak-vs-potential"))
    try:
        assert "Peak centre vs potential" in figure._suptitle.get_text()
        boxes = "\n".join(text.get_text() for axis in figure.axes for text in axis.texts)
        assert all(tag in boxes for tag in ("(a) mean of per-SPOT OLS slopes", "(b) SPOT-mean joint refit", "(b′) mean of SPOT fitted centres",
                                       "(c) registered"))
    finally:
        close_figure(figure)
    choice = region.final_decision.choice
    withheld = replace(region, recommendation=replace(region.recommendation, assessments=tuple(
        replace(item, warning_codes=(*item.warning_codes, "component_identity_ambiguous"))
        if item.choice == choice else item for item in region.recommendation.assessments)))
    assert plotting.peak_vs_potential_summary(withheld)["center_quantification"] == "withheld"
    figure = plotting.build_peak_vs_potential_figure(withheld)
    try:
        assert "Centres withheld" in figure._suptitle.get_text()
    finally:
        close_figure(figure)


def test_spot_mean_centres_sd_uses_equal_weight_spots_after_averaging_repeats():
    # Given unequal repeats and a potential missing from one SPOT.
    spots = [
        {"voltages": np.array([-0.2, -0.2, 0.0, 0.1, 0.2]),
         "centers": np.array([2200.0, 2202.0, 2203.0, 2205.0, 2210.0])},
        {"voltages": np.array([-0.2, 0.0, 0.1, 0.2]),
         "centers": np.array([2205.0, 2209.0, 2205.0, np.nan])},
    ]
    # When the same summary used by the figure is built.
    fit = plotting._spot_mean_centre_fit(spots)
    # Then repeats do not overweight a SPOT, and bars are sample SD, not SE.
    np.testing.assert_array_equal(fit["voltages"], [-0.2, 0.0, 0.1])
    np.testing.assert_allclose(fit["centers"], [2203.0, 2206.0, 2205.0])
    np.testing.assert_allclose(fit["center_sd"], [np.sqrt(8), np.sqrt(18), 0.0])
    assert fit["spot_count"] == 2


@pytest.mark.parametrize("spots, expected_size", [
    ([], 0),
    ([{"voltages": np.array([0.0]), "centers": np.array([2201.0])}], 1),
    ([{"voltages": np.array([0.0]), "centers": np.array([2201.0])},
      {"voltages": np.array([0.1]), "centers": np.array([2203.0])}], 0),
])
def test_spot_mean_sd_is_unavailable_without_replicate_spots(spots, expected_size):
    # Given empty, singleton, or disjoint SPOT observations.
    # When their mean-centre summary is built.
    fit = plotting._spot_mean_centre_fit(spots)
    # Then unavailable dispersion is never reported as zero.
    assert fit["center_sd"].size == expected_size
    assert np.all(np.isnan(fit["center_sd"]))


def test_peak_vs_potential_places_mean_sd_bars_below_each_component():
    # Given the real gallery result with distinct component/SPOT centres.
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    summary = plotting.peak_vs_potential_summary(region)
    # When the gallery builds the peak-centre figure.
    figure = AnalysisGalleryRegistry(result).build(
        GallerySelection("region-one", "voltage", "peak-vs-potential"))
    try:
        FigureCanvasAgg(figure).draw()
        # Then each component has a separate lower panel with correct bar endpoints.
        assert len(figure.axes) == 2 * len(summary["components"])
        for index, item in enumerate(summary["components"]):
            upper, lower = figure.axes[2 * index:2 * index + 2]
            fit = item["spot_mean_centre_fit"]
            bars = next(container for container in lower.containers
                        if isinstance(container, ErrorbarContainer))
            np.testing.assert_allclose(bars.lines[0].get_xdata(), fit["voltages"])
            np.testing.assert_allclose(bars.lines[0].get_ydata(), fit["centers"])
            segments = bars.lines[2][0].get_segments()
            for voltage, mean, sd, segment in zip(
                    fit["voltages"], fit["centers"], fit["center_sd"], segments, strict=True):
                if np.isfinite(sd):
                    np.testing.assert_allclose(segment, [[voltage, mean - sd], [voltage, mean + sd]])
                else:
                    assert segment.size == 0
            assert lower.get_position().y1 < upper.get_position().y0
            assert lower.get_shared_x_axes().joined(upper, lower)
            # Means are not joined point-to-point; the trend is the (b′) OLS line.
            assert bars.lines[0].get_linestyle() == "None"
            fit_lines = [line for line in lower.get_lines()
                         if line.get_label() == "(b′) OLS line of SPOT-mean centres"]
            if fit["slope"] is None:
                assert not fit_lines
            else:
                (fit_line,) = fit_lines
                grid = np.asarray(fit_line.get_xdata(), dtype=float)
                np.testing.assert_allclose(grid[[0, -1]], [fit["voltages"].min(), fit["voltages"].max()])
                np.testing.assert_allclose(fit_line.get_ydata(), fit["intercept"] + fit["slope"] * grid)
                assert f"{fit['slope']:.3g}" in lower.get_title()
    finally:
        close_figure(figure)


def test_spot_mean_spectrum_refit_recovers_the_centre_slope():
    from sers_core.models import pseudo_voigt

    result = scientific_result(correlated=False)
    region = result.region_results[0]
    x = np.linspace(2190.0, 2245.0, 221)
    noise = np.random.default_rng(0).normal(0.0, 0.05, x.size)
    fits = tuple(
        replace(fit, x_corrected=x, fit_mask=(x >= 2200.0) & (x <= 2235.0),
                y_corrected=sum(pseudo_voigt(x, c.height, c.center_cm1, c.sigma_cm1, c.eta)
                                for c in fit.components) + noise)
        for fit in region.fits)
    region = replace(region, fits=fits)
    result = replace(result, region_results=(region, *result.region_results[1:]))
    refit = plotting.spot_mean_refit_centres(result, region)
    assert refit["reason"] is None and len(refit["rows"]) == 3
    assert all(row["success"] for row in refit["rows"])
    assert refit["shared_shape"] is True and len(refit["free_rows"]) == 3
    assert refit["residual_ratio_max"] is not None
    totals = refit["residual_totals"]
    assert totals["n_points"] == sum(row["shared_n"] for row in refit["residual_rows"])
    assert totals["joint"]["parameters"] < totals["free"]["parameters"]
    assert max(row["rmse_ratio"] for row in refit["residual_rows"]) == pytest.approx(refit["residual_ratio_max"])
    assert refit["shape_sharing_warning"] == (refit["residual_ratio_max"] > plotting.SHARED_SHAPE_RESIDUAL_LIMIT)
    summary = plotting.peak_vs_potential_summary(region, result)
    slopes = [item["spot_mean_refit"]["slope"] for item in summary["components"]]
    assert slopes == pytest.approx([0.8, 0.55], abs=0.05)
    free = [item["spot_mean_refit_free"]["slope"] for item in summary["components"]]
    assert free == pytest.approx([0.8, 0.55], abs=0.05)
    assert all(item["spot_mean_centroid"] is None for item in summary["components"])
    figure = plotting.build_peak_vs_potential_figure(region, result=result)
    try:
        boxes = "\n".join(text.get_text() for axis in figure.axes for text in axis.texts)
        assert "(b) SPOT-mean joint refit, shape shared" in boxes and "free-shape refit" in boxes and "(b′) mean of SPOT fitted centres" in boxes
    finally:
        close_figure(figure)


def test_exclude_outlier_drops_the_farthest_spot_and_uses_min_max_bars():
    voltages = np.array([-0.2, 0.0, 0.2])
    offsets = {"A": 0.0, "B": 0.4, "C": -0.3, "D": 5.0}
    spots = [{"spot_id": spot, "voltages": voltages, "centers": 2224.0 + offset + 4.0 * voltages}
             for spot, offset in offsets.items()]
    base = {"region_id": "region-one", "model": "pV · K=1", "center_quantification": "allowed",
            "withheld_reasons": (), "components": [{"candidate_id": "c", "component_id": "k",
                                                   "label": "Peak ≈ 2224 cm⁻¹", "spots": spots}]}
    region = scientific_result(correlated=False).region_results[0]
    with patch.object(plotting, "peak_vs_potential_summary", return_value=base):
        summary = plotting.peak_vs_potential_outlier_summary(region)
        figure = plotting.build_peak_vs_potential_exclude_outlier_figure(region)
    try:
        item = summary["components"][0]
        assert item["excluded_spot"] == "D" and item["kept_spots"] == ["A", "B", "C"]
        assert item["kept"]["slope"] == pytest.approx(4.0)
        np.testing.assert_allclose(item["minimum"], 2224.0 - 0.3 + 4.0 * voltages)
        np.testing.assert_allclose(item["maximum"], 2224.0 + 0.4 + 4.0 * voltages)
        assert "SPOT D excluded" in figure.axes[0].get_title()
        assert "excluded: SPOT D" in figure._suptitle.get_text()
    finally:
        close_figure(figure)
