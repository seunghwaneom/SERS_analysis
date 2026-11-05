from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.io import extract_spot_letter
from test_plot_quality_rendering import scientific_result


def repeated_spot_result(counts=(3, 3, 3)):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    fits = []
    for fit in region.fits:
        if fit.spot_letter != "A":
            continue
        voltage_index = {-1.0: 0, 0.0: 1, 1.0: 2}[fit.voltage]
        for repeat in range(counts[voltage_index]):
            folder = f"SPOT A{repeat + 1}"
            filename = f"{fit.voltage:g}V.asc"
            fits.append(replace(
                fit, filepath=f"C:/synthetic/{folder}/{filename}",
                spot_folder=folder, spot_letter=extract_spot_letter(folder, filename),
                components=tuple(replace(
                    component,
                    center_cm1=2215 + 7 * index + fit.voltage
                    + repeat * (voltage_index + 1),
                ) for index, component in enumerate(fit.components)),
            ))
    region.fits = tuple(fits)
    return result


@pytest.mark.parametrize(("counts", "expected_sd"), [
    ((3, 3, 3), (1.0, 2.0, 3.0)),
    ((3, 1, 2), (1.0, np.nan, 3 / np.sqrt(2))),
])
def test_single_spot_repeats_show_original_center_sd_in_all_center_panels(counts, expected_sd):
    result = repeated_spot_result(counts)
    original = tuple(fit.components for fit in result.region_results[0].fits)
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        sd_lines = [line for line in figure.axes[4].lines
                    if line.get_gid() == "absolute-center-sd"]
        assert len(sd_lines) == 2
        for line in sd_lines:
            np.testing.assert_allclose(line.get_ydata(), expected_sd)
        expected = np.asarray(expected_sd)
        for axis in figure.axes[1:4]:
            bars = [c for c in axis.containers if isinstance(c, ErrorbarContainer)]
            assert len(bars) == (2 if axis is figure.axes[1] else 1)
            for bar in bars:
                segments = [s for s in bar.lines[2][0].get_segments() if len(s)]
                np.testing.assert_allclose(
                    [(s[1, 1] - s[0, 1]) / 2 for s in segments],
                    expected[np.isfinite(expected)],
                )
        means = [line for line in figure.axes[1].lines
                 if line.get_gid() == "mean-absolute-center"]
        expected_mean = np.array([2214, 2215, 2216]) + (
            np.asarray(counts) - 1
        ) * np.array([1, 2, 3]) / 2
        for index, line in enumerate(means):
            np.testing.assert_allclose(line.get_ydata(), expected_mean + 7 * index)
        assert tuple(fit.components for fit in result.region_results[0].fits) == original
    finally:
        plt.close(figure)
