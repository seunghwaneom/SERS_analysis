from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from test_plot_quality_rendering import scientific_result


def test_trajectories_show_equal_spot_means_and_paired_change_sd():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    for fit in region.fits:
        baseline, slope = (2215, 1) if fit.spot_letter == "A" else (2219, 3)
        fit.components = tuple(replace(c, center_cm1=baseline + 7 * i + slope * fit.voltage)
                               for i, c in enumerate(fit.components))
    repeated = next(f for f in region.fits if f.spot_letter == "A" and f.voltage == 1)
    region.fits = (*region.fits, replace(repeated, filepath="C:/synthetic/repeat.asc"))
    before = tuple(f.components for f in region.fits)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "component-trajectories",
    ))
    try:
        absolute, relative = figure.axes[:2]
        mean = next(line for line in absolute.lines if line.get_gid() == "trajectory-mean")
        np.testing.assert_allclose(mean.get_ydata(), [2215, 2217, 2219])
        mean_shift = next(line for line in relative.lines if line.get_gid() == "trajectory-mean")
        np.testing.assert_allclose(mean_shift.get_xdata(), [-1, 1])
        np.testing.assert_allclose(mean_shift.get_ydata(), [-2, 2])
        bars = next(c for c in relative.containers if isinstance(c, ErrorbarContainer))
        errors = [(s[1, 1] - s[0, 1]) / 2 for s in bars.lines[2][0].get_segments()]
        np.testing.assert_allclose(errors, [np.sqrt(2), np.sqrt(2)])
        reference = next(line for line in relative.lines if line.get_gid() == "trajectory-reference")
        np.testing.assert_array_equal(reference.get_ydata(), [0])
        assert reference.get_markerfacecolor() == mean_shift.get_color()
        assert len([line for line in relative.lines
                    if line.get_gid() in {"trajectory-A", "trajectory-B"}]) == 2
        for axis in figure.axes:
            for line in axis.lines:
                if line.get_gid() in {"trajectory-A", "trajectory-B"}:
                    assert line.get_linestyle() == "None"
                    assert line.get_marker() == "o"
        assert not any("ols" in (line.get_gid() or "") for axis in figure.axes for line in axis.lines)
        assert tuple(f.components for f in region.fits) == before
    finally:
        plt.close(figure)


@pytest.mark.parametrize("condition", ["missing-zero", "reference-only-zero", "one-spot", "missing-identity"])
def test_trajectory_gaps_do_not_invent_reference_or_spatial_spread(condition):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    if condition == "missing-zero":
        region.fits = tuple(f for f in region.fits if f.voltage != 0)
    elif condition == "reference-only-zero":
        region.fits = tuple(replace(f, is_voltage_applied=False) if f.voltage == 0 else f
                            for f in region.fits)
    elif condition == "one-spot":
        region.fits = tuple(f for f in region.fits if f.spot_letter == "A")
    else:
        damaged = next(f for f in region.fits if f.spot_letter == "B" and f.voltage == 1)
        damaged.components = damaged.components[1:]

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "component-trajectories",
    ))
    try:
        absolute, relative = figure.axes[:2]
        assert any(line.get_gid() == "trajectory-mean" for line in absolute.lines)
        if condition in {"missing-zero", "reference-only-zero"}:
            assert not relative.lines
            assert any("reference unavailable" in text.get_text() for text in relative.texts)
        else:
            assert not absolute.containers and not relative.containers
            assert any("SD unavailable" in text.get_text() for text in relative.texts)
            if condition == "missing-identity":
                assert any("P1: 1" in text.get_text() for text in figure.texts)
                assert figure.axes[2].containers
    finally:
        plt.close(figure)


@pytest.mark.parametrize("field,value", [("compound", "other"), ("metal_group", "other"),
                                        ("model_family", "other")])
def test_trajectory_view_refuses_mixed_cohorts_and_model_families(field, value):
    result = scientific_result(correlated=False)
    setattr(result.region_results[0].fits[-1], field, value)
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "component-trajectories",
    ))
    try:
        assert not any(axis.lines for axis in figure.axes)
        assert "Separate cohorts" in figure.axes[0].texts[0].get_text()
    finally:
        plt.close(figure)
