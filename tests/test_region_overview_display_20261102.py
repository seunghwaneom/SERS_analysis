"""Regional center overview keeps small shifts visible without changing observations."""
from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting
from tests.test_joint_peak_plotting import joint_result


def separated_center_result():
    """Synthetic display data resembling the separated 1597/2226 cm-1 bands."""
    result = joint_result()
    regions = []
    for region, center in zip(result.region_results, (1597.0, 2226.0)):
        bounds = (center - 4, center + 4)
        fits = tuple(replace(
            fit, region_bounds_cm1=bounds, x_roi=np.linspace(*bounds, len(fit.x_roi)),
            components=tuple(replace(
                component,
                component_id=f"component-{index + 1}-" + "abcdef0123456789" * 4,
                center_cm1=center + 0.4 * index + 0.2 * fit.voltage
                + (fit.spot_letter == "B") * 0.03,
            ) for index, component in enumerate(fit.components)),
        ) for fit in region.fits)
        regions.append(replace(region, region=replace(region.region, bounds_cm1=bounds), fits=fits))
    return replace(result, region_results=tuple(regions))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_distant_regions_have_independent_absolute_axes_and_readable_legends():
    result = separated_center_result()
    figure = plotting.build_joint_center_voltage_figure(result)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()

    assert len(figure.axes) == 2
    assert not figure.axes[0].get_shared_y_axes().joined(*figure.axes)
    for axis, region in zip(figure.axes, result.region_results):
        # Small applied-voltage shifts occupy visible space on their own region's scale.
        assert np.ptp(axis.get_ylim()) < 2.0
        assert not axis.yaxis.get_major_formatter().get_useOffset()
        assert axis.get_shared_x_axes().joined(*figure.axes)
        lines = {line.get_gid(): line for line in axis.lines if line.get_gid()}
        for index, component in enumerate(region.fits[0].components):
            identity = f"{region.region.region_id}/{component.component_id}"
            line = lines[identity]
            np.testing.assert_array_equal(line.get_xdata(), [fit.voltage for fit in region.fits])
            np.testing.assert_array_equal(
                line.get_ydata(), [fit.components[index].center_cm1 for fit in region.fits])
            assert line.get_linestyle() == "None"
            assert component.component_id not in line.get_label()
            assert len(line.get_label()) < 80
        assert len(axis.get_legend().get_texts()) == len(lines)
        legend = axis.get_legend().get_window_extent(renderer)
        assert legend.x0 >= axis.get_window_extent(renderer).x1
        assert figure.bbox.contains(legend.x0, legend.y0)
        assert figure.bbox.contains(legend.x1, legend.y1)

    actual = sorted(
        (segment[0, 0], (segment[0, 1] + segment[1, 1]) / 2,
         (segment[1, 1] - segment[0, 1]) / 2)
        for axis in figure.axes for collection in axis.collections
        for segment in collection.get_segments()
    )
    expected = sorted(
        (fit.voltage, component.center_cm1, component.standard_errors[0].standard_error)
        for region in result.region_results for fit in region.fits
        for component in fit.components if component.standard_errors
    )
    np.testing.assert_allclose(actual, expected)


def test_region_legends_and_colors_are_stable_when_filtering_spots():
    result = separated_center_result()
    full = plotting.build_joint_center_voltage_figure(result)
    filtered = plotting.build_joint_center_voltage_figure(result, spot_id="B")
    missing = plotting.build_joint_center_voltage_figure(result, spot_id="absent")
    full_lines = {
        line.get_gid(): line for axis in full.axes for line in axis.lines if line.get_gid()
    }
    for axis in filtered.axes:
        for line in axis.lines:
            if line.get_gid():
                original = full_lines[line.get_gid()]
                assert line.get_label() == original.get_label()
                assert line.get_color() == original.get_color()
                np.testing.assert_array_equal(line.get_xdata(), [0.0, 1.0])
                np.testing.assert_array_equal(line.get_ydata(), original.get_ydata()[2:])
    assert missing.get_gid() == "unavailable:no_eligible_centers"
    assert len(missing.axes) == 1
    assert not missing.axes[0].lines
