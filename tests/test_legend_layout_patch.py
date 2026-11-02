from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting
from test_plot_quality_rendering import scientific_result


def _assert_inside_figure(figure, bounds):
    # Subpixel rendering differences are harmless; cropped legend content is not.
    assert bounds.x0 >= figure.bbox.x0 - 0.5
    assert bounds.y0 >= figure.bbox.y0 - 0.5
    assert bounds.x1 <= figure.bbox.x1 + 0.5
    assert bounds.y1 <= figure.bbox.y1 + 0.5


@pytest.mark.parametrize("slope_count", [1, 2, 4])
def test_spot_slope_legend_fits_single_and_multiple_panel_canvases(slope_count):
    region = scientific_result().region_results[0]
    region = replace(region, spot_slopes=region.spot_slopes[:slope_count])
    figure = plotting.build_spot_slope_small_multiples_figure(region)
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        legend = figure.legends[0]
        bounds = legend.get_window_extent(renderer)
        _assert_inside_figure(figure, bounds)
        for axis in figure.axes:
            if axis.has_data():
                assert not bounds.overlaps(axis.get_window_extent(renderer))
            for annotation in axis.texts:
                assert not bounds.overlaps(annotation.get_window_extent(renderer))
        for text in legend.get_texts():
            _assert_inside_figure(figure, text.get_window_extent(renderer))
    finally:
        plt.close(figure)


def test_spot_mean_fit_legend_is_outside_curves_and_inside_canvas():
    result = scientific_result()
    fits = result.region_results[0].fits
    original = tuple((fit.y_roi.copy(), fit.fitted_y.copy()) for fit in fits)
    figure = plotting.build_spot_mean_voltage_fit_figure(result, "region-one")
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        stack_axis = figure.axes[0]
        legend = stack_axis.get_legend()
        bounds = legend.get_window_extent(renderer)
        _assert_inside_figure(figure, bounds)
        for axis in figure.axes:
            assert not bounds.overlaps(axis.get_window_extent(renderer))
            assert not bounds.overlaps(axis.title.get_window_extent(renderer))
        assert not bounds.overlaps(figure._suptitle.get_window_extent(renderer))
        for fit, (observed, fitted) in zip(fits, original):
            np.testing.assert_array_equal(fit.y_roi, observed)
            np.testing.assert_array_equal(fit.fitted_y, fitted)
    finally:
        plt.close(figure)
