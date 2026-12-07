from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core import voltage_mean_plotting
from test_plot_quality_rendering import scientific_result


def _chi_square_result(*, spots=("A", "B"), repeats=True):
    result = scientific_result(correlated=False)
    fits = []
    for fit in result.region_results[0].fits:
        if fit.spot_letter not in spots:
            continue
        scale = fit.voltage + 2
        chi_square = (4 if fit.spot_letter == "A" else 16) * scale
        fit.sigma = np.ones_like(fit.y_roi)
        fit.y_roi = fit.fitted_y + np.sqrt(chi_square / len(fit.y_roi))
        fit.reduced_chi2 = 999.0  # A pooled/reduced metric is not per-record chi-square.
        fits.append(fit)
        if repeats and fit.spot_letter == "A":
            fits.append(replace(
                fit, filepath=f"C:/synthetic/A/repeat-{fit.voltage}.asc",
                y_roi=fit.fitted_y + np.sqrt(12 * scale / len(fit.y_roi)),
            ))
    result.region_results[0].fits = tuple(fits)
    return result


def _summary(result, *, voltage_domain=None):
    return AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean", voltage_domain=voltage_domain,
    ))


@pytest.mark.parametrize(("spots", "repeats", "mean", "sd"), [
    (("A", "B"), True, 12.0, np.sqrt(32.0)),
    (("A",), True, 8.0, np.sqrt(32.0)),
    (("A",), False, 4.0, None),
])
def test_chi_square_panel_averages_individual_fits_then_spots_equally(spots, repeats, mean, sd):
    result = _chi_square_result(spots=spots, repeats=repeats)
    before = [(fit.y_roi.copy(), fit.fitted_y.copy(), fit.sigma.copy(), fit.components)
              for fit in result.region_results[0].fits]
    figure = _summary(result)
    try:
        axis = next(axis for axis in figure.axes if axis.get_gid() == "mean-chi-square")
        line = next(line for line in axis.lines if line.get_gid() == "mean-fit-chi-square")
        np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
        np.testing.assert_allclose(line.get_ydata(), mean * np.array([1, 2, 3]))
        assert line.get_linestyle() == "None"
        bars = [c for c in axis.containers if isinstance(c, ErrorbarContainer)]
        assert len(bars) == (0 if sd is None else 1)
        if sd is not None:
            errors = [(segment[1, 1] - segment[0, 1]) / 2
                      for segment in bars[0].lines[2][0].get_segments()]
            np.testing.assert_allclose(errors, sd * np.array([1, 2, 3]))
        for fit, (observed, fitted, sigma, components) in zip(result.region_results[0].fits, before):
            np.testing.assert_array_equal(fit.y_roi, observed)
            np.testing.assert_array_equal(fit.fitted_y, fitted)
            np.testing.assert_array_equal(fit.sigma, sigma)
            assert fit.components == components
    finally:
        plt.close(figure)


def test_chi_square_counts_missing_noise_without_zero_filling_or_switching_sd_unit():
    result = _chi_square_result()
    fits = result.region_results[0].fits
    for fit in fits:
        if ((fit.voltage == -1 and fit.spot_letter == "A")
                or (fit.voltage == 0 and fit.spot_letter == "B") or fit.voltage == 1):
            fit.sigma = None
    rows = voltage_mean_plotting.chi_square_mean_rows(fits, ("A", "B"), [-1, 0, 1])
    np.testing.assert_allclose([row["mean"] for row in rows], [16, 16, np.nan])
    assert all(np.isnan(row["sd"]) for row in rows)
    assert [row["spot_count"] for row in rows] == [1, 1, 0]
    assert [row["fit_count"] for row in rows] == [1, 2, 0]
    assert [row["unavailable_count"] for row in rows] == [2, 1, 3]
    assert {row["sd_unit"] for row in rows} == {"SPOT"}
    figure = _summary(result)
    try:
        axis = next(axis for axis in figure.axes if axis.get_gid() == "mean-chi-square")
        line = next(line for line in axis.lines if line.get_gid() == "mean-fit-chi-square")
        np.testing.assert_allclose(line.get_ydata(), [16, 16, np.nan])
        assert not axis.containers
        assert any("6" in text.get_text() and "unavailable" in text.get_text()
                   for text in axis.texts)
    finally:
        plt.close(figure)


def test_chi_square_summary_without_noise_keeps_other_panels_and_has_no_fake_values():
    result = _chi_square_result()
    for fit in result.region_results[0].fits:
        fit.sigma = None
    figure = _summary(result)
    try:
        axis = next(axis for axis in figure.axes if axis.get_gid() == "mean-chi-square")
        assert not axis.has_data()
        assert any("unavailable" in text.get_text() for text in axis.texts)
        assert any(line.get_gid() == "mean-observed" for line in figure.axes[0].lines)
    finally:
        plt.close(figure)


def test_chi_square_summary_uses_shared_voltage_domain_without_changing_native_values():
    result = _chi_square_result()
    figure = _summary(result, voltage_domain=(-1, 1))
    try:
        axis = next(axis for axis in figure.axes if axis.get_gid() == "mean-chi-square")
        assert axis.get_xlabel() == "Voltage (mV)"
        assert axis.get_xlim() == figure.axes[1].get_xlim()
        line = next(line for line in axis.lines if line.get_gid() == "mean-fit-chi-square")
        np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
        np.testing.assert_allclose(line.get_ydata(), [12, 24, 36])
    finally:
        plt.close(figure)
