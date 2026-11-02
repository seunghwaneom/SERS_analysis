from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core import plotting
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.voltage_mean_plotting import component_mean_groups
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


def test_overall_mean_weights_spots_equally_and_sd_is_of_relative_shifts():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    # SPOT A slope 1; SPOT B slope 3. A has unequal repeat counts.
    for fit in region.fits:
        slope = 1.0 if fit.spot_letter == "A" else 3.0
        fit.components = tuple(replace(c, center_cm1=2215 + 7 * i + slope * fit.voltage)
                               for i, c in enumerate(fit.components))
        fit.sigma = np.ones_like(fit.y_roi)
    repeated = next(fit for fit in region.fits if fit.spot_letter == "A" and fit.voltage == 1.0)
    region.fits = (*region.fits, replace(repeated, filepath="C:/synthetic/A/repeat.asc"))
    original = tuple(fit.y_roi.copy() for fit in region.fits)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        shift = figure.axes[1]
        lines = [line for line in shift.lines if line.get_gid() == "mean-relative-shift"]
        assert len(lines) == 2
        np.testing.assert_allclose(lines[0].get_ydata(), [-2.0, 0.0, 2.0])
        errorbars = next(c for c in shift.containers if isinstance(c, ErrorbarContainer))
        errors = [(segment[1, 1] - segment[0, 1]) / 2
                  for segment in errorbars.lines[2][0].get_segments()]
        np.testing.assert_allclose(errors, [np.sqrt(2), 0.0, np.sqrt(2)])
        for fit, observed in zip(region.fits, original):
            np.testing.assert_array_equal(fit.y_roi, observed)
    finally:
        plt.close(figure)


def test_overall_mean_chi_square_preserves_missing_noise_instead_of_dropping_spot():
    result = scientific_result()
    for fit in result.region_results[0].fits:
        fit.sigma = np.ones_like(fit.y_roi)
    result.region_results[0].fits[0].sigma = None

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        line = next(line for axis in figure.axes for line in axis.lines
                    if line.get_gid() == "mean-chi-square")
        assert np.isnan(line.get_ydata()[0])
        assert np.all(np.isfinite(line.get_ydata()[1:]))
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
        lines = [line for line in figure.axes[1].lines
                 if line.get_gid() == "mean-relative-shift"]
        assert len(lines) == 3
        for line, expected in zip(lines, ([-2, 0, 2], [-2, 0, 2], [-6, 0, 6])):
            np.testing.assert_allclose(line.get_ydata(), expected)
        assert len([c for c in figure.axes[1].containers
                    if isinstance(c, ErrorbarContainer)]) == 1
        heights = [line for line in figure.axes[2].lines
                   if line.get_gid() == "mean-relative-height"]
        scales = plotting.spot_mean_voltage_view(result, "region-one")["spot_scales"]
        for line, group in zip(heights, groups):
            expected = np.mean(group["heights"] / np.asarray(
                [scales[spot] for spot in group["spots"]])[:, None], axis=0)
            np.testing.assert_allclose(line.get_ydata(), expected)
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


def test_unassigned_components_do_not_hide_spectra_or_quality():
    result = scientific_result()
    for fit in result.region_results[0].fits:
        fit.components = tuple(replace(c, candidate_id=None) for c in fit.components)
        fit.sigma = np.ones_like(fit.y_roi)
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        assert any(line.get_gid() == "mean-observed" for line in figure.axes[0].lines)
        assert any(line.get_gid() == "mean-chi-square" for line in figure.axes[3].lines)
        assert not any(line.get_gid() == "mean-relative-shift" for line in figure.axes[1].lines)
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
        shift = figure.axes[1]
        assert any(line.get_gid() == "mean-relative-shift" for line in shift.lines)
        assert not any(isinstance(c, ErrorbarContainer) for c in shift.containers)
        assert not figure.axes[0].collections
    finally:
        plt.close(figure)
