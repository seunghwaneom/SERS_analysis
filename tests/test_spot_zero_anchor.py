from dataclasses import replace
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from test_plot_quality_rendering import scientific_result


@pytest.mark.parametrize("voltages", [(-0.6, -0.3), (0.0,), (-0.6, -1e-12)])
def test_missing_exact_zero_or_nonzero_voltage_withholds_display_fit(voltages):
    region = scientific_result().region_results[0]
    region = replace(region, spot_slopes=region.spot_slopes[:1])
    points = tuple((v, 2220.0 + v) for v in voltages)
    with (
        patch.object(plotting, "_region_center_trends", return_value={}),
        patch.object(plotting, "_globally_fitted_center_points", return_value=points),
    ):
        figure = plotting.build_spot_slope_small_multiples_figure(region)
    try:
        assert not any(
            line.get_label() == "0 V-fixed OLS (display-only)"
            for axis in figure.axes for line in axis.lines
        )
        assert any(
            "requires one exact 0 V center and a nonzero voltage" in text.get_text()
            for axis in figure.axes for text in axis.texts
        )
        measured = next(line for line in figure.axes[0].lines
                        if line.get_label() == "globally fitted center")
        np.testing.assert_array_equal(measured.get_xdata(), voltages)
    finally:
        plt.close(figure)


def test_display_fit_preserves_registered_slopes_and_center_arrays():
    region = scientific_result().region_results[0]
    slopes = region.spot_slopes
    aggregates = region.aggregate_slopes
    diagnostics = plotting._region_center_trends(region)
    before = {key: value["centers"].copy() for key, value in diagnostics.items()}
    with patch.object(plotting, "_region_center_trends", return_value=diagnostics):
        figure = plotting.build_spot_slope_small_multiples_figure(region)
    try:
        assert region.spot_slopes == slopes
        assert region.aggregate_slopes == aggregates
        for key, centers in before.items():
            np.testing.assert_array_equal(diagnostics[key]["centers"], centers)
    finally:
        plt.close(figure)
