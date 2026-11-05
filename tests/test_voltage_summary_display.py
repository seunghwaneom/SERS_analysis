from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core import plotting
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.voltage_mean_plotting import component_center_series, component_mean_groups
from test_plot_quality_rendering import scientific_result


def test_chi_square_uses_native_residuals_and_stored_noise_not_global_metric():
    fit = scientific_result().region_results[0].fits[0]
    fit.x_roi = np.arange(3.0)
    fit.y_roi = np.array([3.0, 6.0, 10.0])
    fit.fitted_y = np.array([1.0, 2.0, 4.0])
    fit.sigma = np.array([2.0, 2.0, 3.0])
    fit.reduced_chi2 = 999.0
    fit.rmse = 100.0

    actual = plotting._fit_chi_square(fit)

    assert actual == pytest.approx(9.0)


@pytest.mark.parametrize("sigma", [
    None, np.ones(2), np.array([1.0, 0.0, 1.0]),
    np.array([1.0, -1.0, 1.0]), np.array([1.0, np.nan, 1.0]),
    np.array([1.0, np.inf, 1.0]),
])
def test_chi_square_is_unavailable_without_complete_positive_native_noise(sigma):
    fit = scientific_result().region_results[0].fits[0]
    fit.x_roi = np.arange(3.0)
    fit.y_roi = np.ones(3)
    fit.fitted_y = np.zeros(3)
    fit.sigma = sigma

    actual = plotting._fit_chi_square(fit)

    assert actual is None


def test_shift_trend_averages_repeats_and_does_not_force_reference_through_origin():
    figure, axis = plt.subplots()
    # Potential means are 0, 0, 4: slope 2, intercept 4/3.
    voltages = np.array([-1.0, 0.0, 1.0, 1.0])
    shifts = np.array([0.0, 0.0, 3.0, 5.0])
    try:
        plotting._plot_shift_trend(axis, voltages, shifts, color="blue", label="P1")

        line = next(line for line in axis.lines if line.get_gid() == "relative-shift-ols")
        np.testing.assert_allclose(line.get_xdata(), [-1.0, 1.0])
        np.testing.assert_allclose(line.get_ydata(), [-2 / 3, 10 / 3])
    finally:
        plt.close(figure)


def test_shift_trend_requires_two_distinct_finite_potentials():
    figure, axis = plt.subplots()
    try:
        plotting._plot_shift_trend(
            axis, np.array([0.0, 0.0, np.nan]), np.array([1.0, 2.0, 3.0]),
            color="blue", label="P1",
        )

        assert not axis.lines
    finally:
        plt.close(figure)


def test_voltage_quality_plots_chi_square_instead_of_rmse():
    result = scientific_result()
    fits = result.region_results[0].fits
    for fit in fits:
        fit.sigma = np.full_like(fit.y_roi, 0.02)
    expected = [np.sum(((fit.y_roi - fit.fitted_y) / 0.02) ** 2)
                for fit in fits if fit.spot_letter == "A"]

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "global-fit-voltage-set", spot_id="A",
    ))
    try:
        line = next(line for axis in figure.axes for line in axis.lines
                    if line.get_gid() == "fit-chi-square")
        np.testing.assert_allclose(line.get_ydata(), expected)
    finally:
        plt.close(figure)


def test_overall_mean_weights_spots_equally_and_relative_bars_use_original_center_sd():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    # SPOT A slope 1; SPOT B slope 3 and baseline offset 4. Unequal repeats.
    for fit in region.fits:
        slope = 1.0 if fit.spot_letter == "A" else 3.0
        baseline = 0.0 if fit.spot_letter == "A" else 4.0
        fit.components = tuple(replace(c, center_cm1=2215 + baseline + 7 * i + slope * fit.voltage)
                               for i, c in enumerate(fit.components))
        fit.sigma = np.ones_like(fit.y_roi)
    repeated = next(fit for fit in region.fits if fit.spot_letter == "A" and fit.voltage == 1.0)
    region.fits = (*region.fits, replace(repeated, filepath="C:/synthetic/A/repeat.asc"))
    original = tuple(fit.y_roi.copy() for fit in region.fits)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        shift = figure.axes[2]
        lines = [line for axis in figure.axes[2:4] for line in axis.lines
                 if line.get_gid() == "mean-relative-shift"]
        assert len(lines) == 2
        np.testing.assert_allclose(lines[0].get_ydata(), [-2.0, 0.0, 2.0])
        np.testing.assert_allclose(lines[1].get_ydata(), [-2.0, 0.0, 2.0])
        errorbars = next(c for c in shift.containers if isinstance(c, ErrorbarContainer))
        errors = [(segment[1, 1] - segment[0, 1]) / 2
                  for segment in errorbars.lines[2][0].get_segments()]
        np.testing.assert_allclose(errors, np.array([2, 4, 6]) / np.sqrt(2))
        for fit, observed in zip(region.fits, original):
            np.testing.assert_array_equal(fit.y_roi, observed)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("peak_count", [1, 2])
def test_overall_mean_separates_peak_relative_panels_and_aligns_their_zeros(peak_count):
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        slopes = (1.0, 2.0) if fit.spot_letter == "A" else (3.0, -1.0)
        fit.components = tuple(replace(c, center_cm1=2215 + 7 * i + slopes[i] * fit.voltage)
                               for i, c in enumerate(fit.components[:peak_count]))

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert len(figure.axes) == 4 + peak_count + (peak_count % 2 == 0)
        absolute = figure.axes[1]
        relative_axes = figure.axes[2:2 + peak_count]
        lines = [line for line in absolute.lines if line.get_gid() == "mean-absolute-center"]
        expected_absolute = ([2213, 2215, 2217], [2221.5, 2222, 2222.5])[:peak_count]
        for line, expected in zip(lines, expected_absolute, strict=True):
            np.testing.assert_allclose(line.get_ydata(), expected)
        for axis, expected in zip(relative_axes, ([-2, 0, 2], [-0.5, 0, 0.5])[:peak_count], strict=True):
            lines = [line for line in axis.lines if line.get_gid() == "mean-relative-shift"]
            assert len(lines) == 1
            np.testing.assert_allclose(lines[0].get_ydata(), expected)
            references = [line for line in axis.lines if line.get_gid() == "reference-relative-shift"]
            assert len(references) == 1
            np.testing.assert_allclose(references[0].get_xdata(), [0])
            np.testing.assert_allclose(references[0].get_ydata(), [0])
            assert references[0].get_markerfacecolor() == references[0].get_color()
        if peak_count == 2:
            figure.canvas.draw()
            np.testing.assert_allclose(relative_axes[0].get_ylim(), relative_axes[1].get_ylim())
            assert relative_axes[0].transData.transform((0, 0))[1] == pytest.approx(
                relative_axes[1].transData.transform((0, 0))[1])
        removed = {"spot-ols-slope", "paired-spot-slope", "mean-spot-slope",
                   "spot-relative-shift", "mean-relative-height", "spot-relative-height"}
        assert not any(line.get_gid() in removed for axis in figure.axes for line in axis.lines)
    finally:
        plt.close(figure)


def test_all_spots_overview_renders_mean_across_separate_voltage_groups():
    result = scientific_result()
    for fit in result.region_results[0].fits:
        fit.global_fit_id = f"matrix-{fit.spot_letter}"

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "global-fit-voltage-set",
    ))
    try:
        assert any(line.get_gid() == "mean-relative-shift"
                   for axis in figure.axes for line in axis.lines)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("field", ["metal_group", "compound", "model_family"])
def test_overall_mean_refuses_incompatible_cohorts_or_models(field):
    result = scientific_result()
    for fit in result.region_results[0].fits:
        if fit.spot_letter == "B":
            setattr(fit, field, "different")

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert all(not axis.has_data() for axis in figure.axes)
    finally:
        plt.close(figure)


def test_overall_mean_does_not_combine_incompatible_native_grids():
    result = scientific_result()
    for fit in result.region_results[0].fits:
        if fit.spot_letter == "B":
            fit.x_roi = fit.x_roi + 0.1

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert all(not axis.has_data() for axis in figure.axes)
    finally:
        plt.close(figure)


def test_overall_mean_matches_shared_components_and_separates_other_candidates():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    for fit in region.fits:
        slope = 1.0 if fit.spot_letter == "A" else 3.0
        shared, other = fit.components
        shared = replace(shared, center_cm1=2215 + slope * fit.voltage)
        other = replace(other, center_cm1=2225 + 2 * slope * fit.voltage)
        if fit.spot_letter == "B":
            # Same ordinal, different candidate: must stay a separate group.
            other = replace(other, candidate_id="different-candidate")
            fit.components = (other, shared)  # Tuple order must not control matching.
        else:
            fit.components = (shared, other)
    repeated = next(f for f in region.fits if f.spot_letter == "A" and f.voltage == 1)
    region.fits = (*region.fits, replace(repeated, filepath="C:/synthetic/A/repeat.asc"))
    original = tuple(fit.components for fit in region.fits)

    groups = component_mean_groups(region.fits, ("A", "B"), (-1.0, 0.0, 1.0))
    assert [group["spots"] for group in groups] == [("A", "B"), ("A",), ("B",)]
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        lines = [line for axis in figure.axes[2:5] for line in axis.lines
                 if line.get_gid() == "mean-relative-shift"]
        assert len(lines) == 3
        for line, expected in zip(lines, ([-2, 0, 2], [-2, 0, 2], [-6, 0, 6])):
            np.testing.assert_allclose(line.get_ydata(), expected)
        assert len([c for c in figure.axes[2].containers
                    if isinstance(c, ErrorbarContainer)]) == 1
        absolute = [line for line in figure.axes[1].lines
                    if line.get_gid() == "mean-absolute-center"]
        for line, group in zip(absolute, groups, strict=True):
            np.testing.assert_allclose(line.get_ydata(), group["centers"].mean(axis=0))
        assert any(line.get_gid() == "mean-observed" for line in figure.axes[0].lines)
        assert tuple(fit.components for fit in region.fits) == original
    finally:
        plt.close(figure)


@pytest.mark.parametrize("mismatch", ["component", "candidate", "duplicate", "missing", "nonfinite"])
def test_component_membership_is_fixed_across_potentials_and_repeats(mismatch):
    result = scientific_result()
    region = result.region_results[0]
    changed = replace(region.fits[-1], filepath="C:/synthetic/B/repeat.asc")
    first, second = changed.components
    if mismatch == "component":
        changed.components = (replace(first, component_id="different"), second)
    elif mismatch == "candidate":
        changed.components = (replace(first, candidate_id=None), second)
    elif mismatch == "duplicate":
        changed.components = (first, first, second)
    elif mismatch == "missing":
        changed.components = (second,)
    else:
        changed.components = (replace(first, center_cm1=float("nan")), second)
    region.fits = (*region.fits, changed)

    groups = component_mean_groups(region.fits, ("A", "B"), (-1.0, 0.0, 1.0))

    assert len(groups) == 2
    assert groups[0]["spots"] == ("A",)
    assert "B" in groups[0]["excluded_spots"]
    assert groups[1]["spots"] == ("A", "B")
    assert groups[0]["centers"].shape == (1, 3)


def test_unassigned_components_preserve_spectra_without_fabricating_centers():
    result = scientific_result()
    for fit in result.region_results[0].fits:
        fit.components = tuple(replace(c, candidate_id=None) for c in fit.components)
        fit.sigma = np.ones_like(fit.y_roi)
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert any(line.get_gid() == "mean-observed" for line in figure.axes[0].lines)
        assert not any(line.get_gid() == "mean-absolute-center" for line in figure.axes[1].lines)
        assert not any(line.get_gid() == "mean-relative-shift" for line in figure.axes[2].lines)
    finally:
        plt.close(figure)


def test_single_spot_mean_keeps_curve_without_inventing_sd():
    result = scientific_result()
    region = result.region_results[0]
    region.fits = tuple(fit for fit in region.fits if fit.spot_letter == "A")

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        shift = figure.axes[2]
        assert any(line.get_gid() == "mean-relative-shift" for line in shift.lines)
        assert not any(isinstance(c, ErrorbarContainer) for c in shift.containers)
        assert not any(isinstance(c, ErrorbarContainer) for axis in figure.axes[1:4]
                       for c in axis.containers)
        assert not figure.axes[0].collections
    finally:
        plt.close(figure)


@pytest.mark.parametrize("voltages", [(-0.2, 0.0, 0.5), (0.0,)])
def test_spectra_keep_native_means_with_discrete_voltage_colors_and_no_grid(voltages):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    if len(voltages) == 1:
        region.fits = tuple(fit for fit in region.fits if fit.voltage == 0.0)
    else:
        for fit in region.fits:
            fit.voltage = dict(zip((-1.0, 0.0, 1.0), voltages))[fit.voltage]
    view = plotting.spot_mean_voltage_view(result, "region-one")
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        stack = figure.axes[0]
        assert not stack.collections
        assert not stack.texts
        assert not stack.yaxis.get_visible()
        for axis in figure.axes[:-1]:
            assert not any(line.get_visible() for line in (*axis.get_xgridlines(), *axis.get_ygridlines()))
        observed = [line for line in stack.lines if line.get_gid() == "mean-observed"]
        fitted = [line for line in stack.lines if line.get_gid() == "mean-fitted"]
        offset = max(np.ptp(row["mean_observed"]) for row in view["rows"]) * 0.35
        for i, (line, model, row) in enumerate(zip(observed, fitted, view["rows"], strict=True)):
            np.testing.assert_array_equal(line.get_xdata(), row["x"])
            np.testing.assert_allclose(line.get_ydata(), row["mean_observed"] + i * offset)
            np.testing.assert_allclose(model.get_ydata(), row["mean_fitted"] + i * offset)
        colorbar = figure.axes[-1]._colorbar
        assert isinstance(colorbar.norm, BoundaryNorm)
        assert colorbar.cmap.N == len(voltages)
        assert colorbar.spacing == "uniform"
        np.testing.assert_array_equal(colorbar.get_ticks(), voltages)
        for voltage, line in zip(voltages, observed, strict=True):
            np.testing.assert_allclose(line.get_color(), colorbar.cmap(colorbar.norm(voltage)))
    finally:
        plt.close(figure)


def test_each_peak_uses_its_own_reference_and_keeps_its_spot_membership():
    voltages = np.array([-1.0, 0.0, 1.0])
    groups = [
        {"spots": ("A", "B", "C"), "centers": np.array([[10, 12, 16], [20, 23, 28], [30, 34, 40]])},
        {"spots": ("B", "A", "D"), "centers": np.array([[50, 51, 52], [60, 62, 66], [70, 80, 90]])},
    ]
    series = component_center_series(groups, voltages)
    np.testing.assert_array_equal(series[0]["relative_centers"], [[-2, 0, 4], [-3, 0, 5], [-4, 0, 6]])
    assert series[1]["relative_spots"] == ("B", "A", "D")
    np.testing.assert_array_equal(series[1]["relative_centers"], [[-1, 0, 1], [-2, 0, 4], [-10, 0, 10]])
    for item, group in zip(series, groups, strict=True):
        np.testing.assert_array_equal(item["centers"], group["centers"])
        assert item["spots"] == group["spots"]
    for item in component_center_series(groups, np.array([0.2, 0.4, 0.6])):
        assert item["relative_spots"] == ()
        assert item["relative_centers"].shape == (0, 3)


def test_missing_zero_preserves_absolute_centers_without_substituting_a_reference():
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        fit.voltage = (fit.voltage + 2) * 0.2
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert len([line for line in figure.axes[1].lines
                    if line.get_gid() == "mean-absolute-center"]) == 2
        assert not figure.axes[2].has_data()
        assert not figure.axes[3].has_data()
        assert not any(line.get_gid() == "zero-anchored-ols"
                       for axis in figure.axes for line in axis.lines)
    finally:
        plt.close(figure)


def test_overall_mean_regression_passes_through_observed_zero_reference():
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        fit.components = tuple(
            replace(c, center_cm1=2215 + 7 * i + {-1.0: -2, 0.0: 0, 1.0: 4}[fit.voltage])
            for i, c in enumerate(fit.components)
        )
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        absolute = [line for line in figure.axes[1].lines
                    if line.get_gid() == "zero-anchored-ols"]
        assert len(absolute) == 2
        for i, line in enumerate(absolute):
            np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
            np.testing.assert_allclose(line.get_ydata(), np.array([2212, 2215, 2218]) + 7 * i)
        for axis in figure.axes[2:4]:
            line = next(line for line in axis.lines if line.get_gid() == "zero-anchored-ols")
            np.testing.assert_allclose(line.get_ydata(), [-3, 0, 3])
    finally:
        plt.close(figure)


def test_voltage_sd_panel_shows_sample_spread_without_refitting():
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        spread = {-1.0: 1, 0.0: 2, 1.0: 4}[fit.voltage]
        fit.components = tuple(
            replace(c, center_cm1=2215 + 7 * i + (spread if fit.spot_letter == "B" else 0))
            for i, c in enumerate(fit.components)
        )
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        lines = [line for axis in figure.axes for line in axis.lines
                 if line.get_gid() == "absolute-center-sd"]
        assert len(lines) == 2
        for line in lines:
            np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
            np.testing.assert_allclose(line.get_ydata(), np.array([1, 2, 4]) / np.sqrt(2))
    finally:
        plt.close(figure)


def test_overall_mean_retains_descriptive_centers_despite_numerical_warnings():
    result = scientific_result()
    region = result.region_results[0]
    assessment = next(item for item in region.recommendation.assessments
                      if item.choice == region.final_decision.choice)
    region.recommendation = replace(region.recommendation, assessments=tuple(
        replace(item, warning_codes=(*item.warning_codes, "multi_start_no_common_basin"))
        if item is assessment else item for item in region.recommendation.assessments))
    region.fits[0].warnings = (*region.fits[0].warnings, "active_parameter_bound")
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        status = next(text for text in figure.texts if text.get_gid() == "center-quantification-status")
        assert "Descriptive display only" in status.get_text()
        assert "repeat convergence not confirmed" in status.get_text()
        selected = next(item for item in region.recommendation.assessments
                        if item.choice == region.final_decision.choice)
        assert "multi_start_no_common_basin" in selected.warning_codes
        assert "active_parameter_bound" in region.fits[0].warnings
        assert any(line.get_gid() == "mean-observed" for line in figure.axes[0].lines)
    finally:
        plt.close(figure)
