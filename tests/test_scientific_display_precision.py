from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from test_plot_quality_rendering import scientific_result


def test_voltage_summary_slope_and_spot_sd_use_one_decimal_without_rounding_data():
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        slope = 12.34567 + (0.23456 if fit.spot_letter == "B" else 0.0)
        fit.components = tuple(
            replace(component, center_cm1=2215 + 7 * index
                    + slope * fit.voltage + 0.1234 * fit.voltage**2)
            for index, component in enumerate(fit.components)
        )
    before = tuple(fit.components for fit in result.region_results[0].fits)

    figure = AnalysisGalleryRegistry(result).build(
        GallerySelection("region-one", "voltage", "voltage-set-mean")
    )
    try:
        lines = [line for axis in figure.axes for line in axis.lines
                 if line.get_gid() == "mean-center-ols"]
        # Mean slope 12.46295; sample SD 0.23456 / sqrt(2) = 0.1658599...
        assert lines and all(line.get_label().startswith("OLS 12.5 ± 0.2 ") for line in lines)
        for line in lines:
            np.testing.assert_allclose(np.diff(line.get_ydata()), [12.46295, 12.46295])
        assert tuple(fit.components for fit in result.region_results[0].fits) == before
    finally:
        plt.close(figure)


def test_component_shift_panels_share_scale_and_retain_extreme_observations():
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        fit.components = tuple(
            replace(component, center_cm1=2215 + 7 * index
                    + (20 if index == 0 else 0.2) * fit.voltage)
            for index, component in enumerate(fit.components)
        )

    figure = AnalysisGalleryRegistry(result).build(
        GallerySelection("region-one", "voltage", "component-trajectories")
    )
    try:
        first, second = figure.axes[1], figure.axes[3]
        figure.canvas.draw()
        np.testing.assert_allclose(first.get_ylim(), second.get_ylim())
        assert first.get_ylim()[0] < -20 and first.get_ylim()[1] > 20
        small = next(line for line in second.lines if line.get_gid() == "trajectory-mean")
        np.testing.assert_allclose(small.get_ydata(), [-0.2, 0.2])
    finally:
        plt.close(figure)
