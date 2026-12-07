from dataclasses import replace
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, to_rgba
from matplotlib.container import ErrorbarContainer
import numpy as np
import pytest

from sers_core import plotting
from sers_core.display_formatting import format_millivolt
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.voltage_mean_plotting import (
    build_voltage_mean_summary,
    component_center_series,
    component_mean_groups,
)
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
        assert len(figure.axes) == 6 + peak_count + (peak_count % 2 == 0)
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


@pytest.mark.parametrize("broken", [False, True])
def test_single_selected_peak_combines_spot_candidates_without_merging_unstable_repeats(broken):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    region.final_decision = replace(
        region.final_decision,
        choice=replace(region.final_decision.choice, component_count=1),
        peak_names=("CC Stretch",),
    )
    for fit in region.fits:
        candidate = f"candidate-{fit.spot_letter}"
        center = 2215 + (4 if fit.spot_letter == "B" else 0) + 2 * fit.voltage
        fit.components = (replace(
            fit.components[0], candidate_id=candidate,
            component_id=f"component-0-{candidate}", center_cm1=center,
        ),)
    if broken:
        fit = region.fits[-1]
        changed = replace(fit.components[0], candidate_id="changed",
                          component_id="component-0-changed")
        region.fits = (*region.fits, replace(
            fit, filepath="C:/synthetic/B/repeat.asc", components=(changed,),
        ))
    original = tuple(fit.components for fit in region.fits)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        absolute = [line for line in figure.axes[1].lines
                    if line.get_gid() == "mean-absolute-center"]
        assert len(absolute) == 1
        assert absolute[0].get_label() == "CC Stretch"
        np.testing.assert_allclose(
            absolute[0].get_ydata(), [2213, 2215, 2217] if broken else [2215, 2217, 2219],
        )
        assert len([line for axis in figure.axes for line in axis.lines
                    if line.get_gid() == "mean-relative-shift"]) == 1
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
@pytest.mark.parametrize("domain_mode", ["none", "shared", "observed"])
def test_spectra_keep_native_means_with_discrete_voltage_colors_and_no_grid(voltages, domain_mode):
    domain = {"none": None, "shared": (-0.6, 0.5),
              "observed": (min(voltages), max(voltages))}[domain_mode]
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    if len(voltages) == 1:
        region.fits = tuple(fit for fit in region.fits if fit.voltage == 0.0)
    else:
        for fit in region.fits:
            fit.voltage = dict(zip((-1.0, 0.0, 1.0), voltages))[fit.voltage]
    view = plotting.spot_mean_voltage_view(result, "region-one")
    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean", voltage_domain=domain,
    ))
    try:
        FigureCanvasAgg(figure).draw()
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
        key_voltages = voltages if domain is None else np.arange(
            round(domain[0] * 20), round(domain[1] * 20) + 1) / 20
        assert colorbar.cmap.N == len(key_voltages)
        assert colorbar.spacing == "uniform"
        assert colorbar.drawedges
        np.testing.assert_array_equal(colorbar.get_ticks(), key_voltages)
        for voltage, line in zip(voltages, observed, strict=True):
            np.testing.assert_allclose(line.get_color(), colorbar.cmap(colorbar.norm(voltage)))
            if domain is not None:
                np.testing.assert_array_equal(line.get_color(), plotting.voltage_colour(voltage, domain))
        if domain is not None:
            assert _texts(colorbar.ax.get_yticklabels()) == [
                format_millivolt(voltage, unit=False) for voltage in key_voltages]
    finally:
        plt.close(figure)


SHARED_DOMAIN = (-0.6, 0.4)
# 0.0 V ranks first in one subset and last in the other, so rank colouring would differ.
EARLY_SUBSET = (0.0, 0.2, 0.4)
LATE_SUBSET = (-0.6, -0.3, 0.0)
WAVENUMBER_TICK = re.compile(r"^-?\d+\.\d$")
DOMAIN_BUILDERS = {
    "voltage-set-mean": lambda result, domain: build_voltage_mean_summary(
        result, "region-one", voltage_domain=domain),
    "spot-mean-voltage-fit": lambda result, domain: plotting.build_spot_mean_voltage_fit_figure(
        result, "region-one", voltage_domain=domain),
    "spot-mean-selection": lambda result, domain: plotting.build_spot_mean_selection_figure(
        result, "region-one", None, voltage_domain=domain),
    "staged-voltage-set": lambda result, domain: next(iter(
        plotting.build_staged_voltage_set_summary_figures(
            result, max_figures=1, voltage_domain=domain).values())),
}


def _result_at(voltages):
    result = scientific_result(correlated=False)
    for fit in result.region_results[0].fits:
        fit.voltage = dict(zip((-1.0, 0.0, 1.0), voltages, strict=True))[fit.voltage]
    return result


def _has_colour(axis, colour):
    return any(np.allclose(to_rgba(line.get_color()), colour) for line in axis.lines)


def _colorbar(figure):
    return next(axis._colorbar for axis in figure.axes if getattr(axis, "_colorbar", None) is not None)


def _texts(tick_labels):
    return [label.get_text() for label in tick_labels if label.get_text()]


@pytest.mark.parametrize("name,builder", DOMAIN_BUILDERS.items(), ids=DOMAIN_BUILDERS)
def test_equal_voltage_has_one_colour_across_different_subsets_on_a_shared_domain(name, builder):
    for voltages in (EARLY_SUBSET, LATE_SUBSET):
        figure = builder(_result_at(voltages), SHARED_DOMAIN)
        try:
            FigureCanvasAgg(figure).draw()
            stack = figure.axes[0]
            for voltage in voltages:
                assert _has_colour(stack, plotting.voltage_colour(voltage, SHARED_DOMAIN))
            colorbar = _colorbar(figure)
            key_voltages = (np.arange(-600, 401, 50) / 1000
                            if name == "voltage-set-mean" else voltages)
            assert _texts(colorbar.ax.get_yticklabels()) == [
                format_millivolt(voltage, unit=False) for voltage in key_voltages]
            assert colorbar.ax.get_ylabel().endswith("(mV)")
            for voltage in voltages:
                # One colormap step: the key and the lines round to the same table entry or its neighbour.
                np.testing.assert_allclose(
                    colorbar.cmap(colorbar.norm(voltage)),
                    plotting.voltage_colour(voltage, SHARED_DOMAIN), atol=0.01)
            shift_axes = [axis for axis in figure.axes if axis.get_xlabel().startswith("Raman shift")]
            assert shift_axes
            for axis in shift_axes:
                labels = _texts(axis.get_xticklabels())
                assert labels and all(WAVENUMBER_TICK.match(text) for text in labels)
        finally:
            plt.close(figure)


@pytest.mark.parametrize("name", [
    "voltage-set-mean", "spot-mean-voltage-fit", "spot-mean-selection", "global-fit-voltage-set",
])
def test_gallery_selection_carries_the_shared_domain_to_each_renderer(name):
    result = _result_at(LATE_SUBSET)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", name, voltage_domain=SHARED_DOMAIN,
    ))
    try:
        for voltage in LATE_SUBSET:
            assert _has_colour(figure.axes[0], plotting.voltage_colour(voltage, SHARED_DOMAIN))
    finally:
        plt.close(figure)


def test_shared_domain_changes_labels_only_and_keeps_native_values_and_line_styles():
    result = _result_at(LATE_SUBSET)
    fits = result.region_results[0].fits
    stored = [(fit.voltage, fit.y_roi.copy()) for fit in fits]
    view = plotting.spot_mean_voltage_view(result, "region-one")

    figure = build_voltage_mean_summary(result, "region-one", voltage_domain=SHARED_DOMAIN)
    try:
        FigureCanvasAgg(figure).draw()
        stack = figure.axes[0]
        observed = [line for line in stack.lines if line.get_gid() == "mean-observed"]
        fitted = [line for line in stack.lines if line.get_gid() == "mean-fitted"]
        offset = max(np.ptp(row["mean_observed"]) for row in view["rows"]) * 0.35
        for i, (line, model, row) in enumerate(zip(observed, fitted, view["rows"], strict=True)):
            assert line.get_linestyle() == "-"
            assert model.get_linestyle() == "--"
            np.testing.assert_array_equal(line.get_xdata(), row["x"])
            np.testing.assert_allclose(line.get_ydata(), row["mean_observed"] + i * offset)
            np.testing.assert_allclose(model.get_ydata(), row["mean_fitted"] + i * offset)
            np.testing.assert_allclose(to_rgba(line.get_color()), to_rgba(model.get_color()))
        voltage_axes = [axis for axis in figure.axes if axis.get_xlabel() == "Voltage (mV)"]
        assert voltage_axes
        for axis in voltage_axes:
            labels = _texts(axis.get_xticklabels())
            assert labels and all(re.fullmatch(r"-?\d+", text) for text in labels)
            assert all(-1.0 <= tick <= 1.0 for tick in axis.get_xticks())
    finally:
        plt.close(figure)
    for fit, (voltage, intensities) in zip(fits, stored, strict=True):
        assert fit.voltage == voltage
        np.testing.assert_array_equal(fit.y_roi, intensities)


def test_without_a_shared_domain_mean_spectra_keep_volts_and_fixed_colours():
    colours = []
    for voltages in (EARLY_SUBSET, LATE_SUBSET):
        figure = build_voltage_mean_summary(_result_at(voltages), "region-one")
        try:
            assert any(axis.get_xlabel() == "Voltage (V)" for axis in figure.axes)
            observed = [line for line in figure.axes[0].lines if line.get_gid() == "mean-observed"]
            colours.append(to_rgba(observed[voltages.index(0.0)].get_color()))
        finally:
            plt.close(figure)

    assert colours[0] == colours[1] == plotting.voltage_colour(0.0)


def test_mean_voltage_axes_share_the_complete_comparison_range():
    from sers_core.display_formatting import voltage_axis_limits

    keys = []
    for voltages in (EARLY_SUBSET, LATE_SUBSET):
        figure = build_voltage_mean_summary(_result_at(voltages), "region-one",
                                            voltage_domain=SHARED_DOMAIN)
        try:
            axes = [axis for axis in figure.axes if axis.get_xlabel() == "Voltage (mV)"]
            assert len(axes) == 6  # Two relative-peak panels plus the chi-square summary.
            assert all(axis.get_xlim() == voltage_axis_limits(SHARED_DOMAIN) for axis in axes)
            key = _colorbar(figure)
            keys.append((key.ax.get_ylim(), key.get_ticks(), key.cmap.colors))
            np.testing.assert_array_equal(key.get_ticks(), np.arange(-600, 401, 50) / 1000)
            assert len([line for line in figure.axes[0].lines
                        if line.get_gid() == "mean-observed"]) == len(voltages)
        finally:
            plt.close(figure)
    for first, second in zip(keys[0], keys[1], strict=True):
        np.testing.assert_array_equal(first, second)


def test_a_different_shared_domain_is_a_different_render_cache_key():
    plain = GallerySelection("region-one", "voltage", "voltage-set-mean")
    shared = replace(plain, voltage_domain=SHARED_DOMAIN)

    assert plain != shared
    assert len({plain, shared, replace(plain, voltage_domain=(-0.4, 0.4))}) == 3
    assert shared == replace(plain, voltage_domain=SHARED_DOMAIN)


@pytest.mark.parametrize("builder", DOMAIN_BUILDERS.values(), ids=DOMAIN_BUILDERS)
def test_voltage_outside_the_shared_domain_is_refused(builder):
    with pytest.raises(ValueError):
        builder(_result_at(LATE_SUBSET), (-0.3, 0.0))


@pytest.mark.parametrize("which", ["x", "y"])
def test_wavenumber_ticks_stay_distinct_at_one_decimal_on_a_narrow_axis(which):
    narrow = np.array([2226.31, 2226.33])
    figure, axis = plt.subplots()
    line, = axis.plot(narrow, (0.0, 1.0)) if which == "x" else axis.plot((0.0, 1.0), narrow)
    try:
        plotting.wavenumber_axis_labels(axis, which)
        figure.canvas.draw()

        labels = _texts(axis.get_xticklabels() if which == "x" else axis.get_yticklabels())
        assert len(labels) >= 2
        assert len(set(labels)) == len(labels)
        assert all(WAVENUMBER_TICK.match(text) for text in labels)
        np.testing.assert_array_equal(line.get_xdata() if which == "x" else line.get_ydata(), narrow)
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
        assert len([line for line in figure.axes[1].lines
                    if line.get_gid() == "mean-center-ols"]) == 2
    finally:
        plt.close(figure)


def test_overall_mean_ols_estimates_intercept_without_forcing_zero_reference():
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
                    if line.get_gid() == "mean-center-ols"]
        assert len(absolute) == 2
        for i, line in enumerate(absolute):
            np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
            np.testing.assert_allclose(line.get_ydata(),
                                       np.array([2212, 2215, 2218]) + 2 / 3 + 7 * i)
        for axis in figure.axes[2:4]:
            line = next(line for line in axis.lines if line.get_gid() == "mean-center-ols")
            np.testing.assert_allclose(line.get_ydata(), np.array([-3, 0, 3]) + 2 / 3)
            reference = next(line for line in axis.lines
                             if line.get_gid() == "reference-relative-shift")
            np.testing.assert_array_equal(reference.get_ydata(), [0.0])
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


@pytest.mark.parametrize(("voltages", "centers", "expected"), [
    ([-1.0, 0.0, 1.0], [[8, 10, 14], [17, 20, 25]], "3.5 ± 0.7"),
    ([-2.0, 0.0, 1.0], [[8, 10, 14], [17, 20, 25]], "2.2 ± 0.5"),
    ([-1.0, 0.0, 1.0], [[7, 10, 13], [17, 20, 23]], "3.0 ± 0.0"),
    ([0.0, 1.0], [[10, 13], [20, 25]], "4.0 ± 1.4"),
    ([-1.0, 0.0, 1.0], [[10, 10, 10], [20, 20, 20]], "0.0 ± 0.0"),
    ([-1.0, 0.0, 1.0], [[13, 10, 13], [23, 20, 23]], "0.0 ± 0.0"),
    ([0.0, 1.0, 2.0], [[10, 9, 8], [20, 17, 14]], "-2.0 ± 1.4"),
    ([-1.0, 0.0, 1.0], [[8, 10, 14]], "3.0 ± N/A"),
])
def test_mean_slope_uses_between_spot_sample_sd_instead_of_regression_se(
    voltages, centers, expected,
):
    from sers_core.voltage_mean_plotting import _draw_center_mean

    figure, axes = plt.subplots(1, 2)
    values = np.array(centers, dtype=float)
    before = values.copy()
    # Nonzero center bars must not become a one-SPOT slope SD fallback.
    group = {"centers": values, "center_sd": np.ones(len(voltages))}
    try:
        for axis, relative in zip(axes, (False, True), strict=True):
            _draw_center_mean(axis, np.array(voltages), group, index=0, relative=relative)
            line = next(line for line in axis.lines if line.get_gid() == "mean-center-ols")
            assert line.get_label() == expected
            design = np.column_stack([voltages, np.ones(len(voltages))])
            observations = values.mean(axis=0)
            if relative:
                observations = observations - observations[voltages.index(0.0)]
            coefficients = np.linalg.lstsq(design, observations, rcond=None)[0]
            np.testing.assert_allclose(line.get_ydata(), design @ coefficients, atol=1e-12)
        np.testing.assert_array_equal(values, before)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("voltages", [[0.0], [1.0, 1.0]])
def test_mean_slope_is_unavailable_without_distinct_voltages(voltages):
    from sers_core.voltage_mean_plotting import _draw_center_mean

    figure, axis = plt.subplots()
    group = {"centers": np.ones((2, len(voltages))), "center_sd": np.ones(len(voltages))}
    try:
        _draw_center_mean(axis, np.array(voltages), group, index=0)
        assert not any(line.get_gid() == "mean-center-ols" for line in axis.lines)
    finally:
        plt.close(figure)


def test_slope_summary_averages_repeats_before_equal_weight_spot_regressions():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    for fit in region.fits:
        slope = 1.0 if fit.spot_letter == "A" else 3.0
        fit.components = tuple(
            replace(c, center_cm1=2215 + 7 * i + slope * fit.voltage)
            for i, c in enumerate(fit.components)
        )
    repeated = next(fit for fit in region.fits if fit.spot_letter == "A" and fit.voltage == 1.0)
    region.fits = (*region.fits, replace(
        repeated, filepath="C:/synthetic/A/unequal-repeat.asc",
        components=tuple(replace(c, center_cm1=c.center_cm1 + 4) for c in repeated.components),
    ))
    before = tuple(fit.components for fit in region.fits)

    figure = build_voltage_mean_summary(result, "region-one")
    try:
        # A's repeat-averaged shifts are [-1, 0, 3] -> slope 2; B's slope is 3.
        # Thus mean = 2.5 and sample SD = sqrt(0.5), irrespective of repeat count.
        lines = [line for axis in figure.axes for line in axis.lines
                 if line.get_gid() == "mean-center-ols"]
        assert len(lines) == 4
        assert all(line.get_label() == "2.5 ± 0.7" for line in lines)
        for axis in figure.axes[2:4]:
            line = next(line for line in axis.lines if line.get_gid() == "mean-center-ols")
            np.testing.assert_allclose(line.get_ydata(), np.array([-2.5, 0, 2.5]) + 1 / 3)
        assert tuple(fit.components for fit in region.fits) == before
    finally:
        plt.close(figure)


@pytest.mark.parametrize(("missing", "expected_count", "expected_sd"), [
    (set(), 3, 2.0),
    ({(3, 1.0)}, 2, np.sqrt(2.0)),
    ({(2, 1.0), (3, 1.0)}, 1, None),
    ({(1, -1.0), (2, 0.0), (3, 1.0)}, 0, None),
])
def test_single_spot_slope_sd_uses_complete_named_repeat_sweeps(
    missing, expected_count, expected_sd,
):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    fits = []
    for fit in region.fits:
        if fit.spot_letter != "A":
            continue
        for repeat, slope in enumerate((1.0, 3.0, 5.0), start=1):
            if (repeat, fit.voltage) in missing:
                continue
            fits.append(replace(
                fit, spot_folder=f"SPOT A{repeat}",
                filepath=f"C:/synthetic/SPOT A{repeat}/{fit.voltage}.asc",
                components=tuple(replace(
                    c, center_cm1=2200 + 7 * i + 10 * repeat + slope * fit.voltage,
                ) for i, c in enumerate(fit.components)),
            ))
    # Changing order must not silently pair A1 at one voltage with A3 at another.
    region.fits = tuple(reversed(fits[::2])) + tuple(fits[1::2])
    before = tuple(fit.components for fit in region.fits)
    voltages = np.array([-1.0, 0.0, 1.0])
    groups = component_mean_groups(region.fits, ["A"], voltages)
    assert len(groups) == 2
    for group in groups:
        assert group["slope_centers"].shape == (expected_count, 3)
        assert group["slope_incomplete_repeat_count"] == 3 - expected_count
        # Existing per-voltage mean and sample SD still use every observed repeat.
        for j, voltage in enumerate(voltages):
            values = [c.center_cm1 for fit in fits if fit.voltage == voltage
                      for c in fit.components if c.component_id == group["component_id"]]
            assert group["centers"][0, j] == pytest.approx(np.mean(values))
            if len(values) > 1:
                assert group["center_sd"][j] == pytest.approx(np.std(values, ddof=1))
            else:
                assert np.isnan(group["center_sd"][j])

    figure = build_voltage_mean_summary(result, "region-one")
    try:
        lines = [line for axis in figure.axes for line in axis.lines
                 if line.get_gid() == "mean-center-ols"]
        assert len(lines) == 4
        expected = f"{expected_sd:.1f}" if expected_sd is not None else "N/A"
        assert all(line.get_label().endswith(f" ± {expected}") for line in lines)
        design = np.column_stack([voltages, np.ones(3)])
        for group, line in zip(groups, lines[:2], strict=True):
            means = group["centers"][0]
            coefficients = np.linalg.lstsq(design, means, rcond=None)[0]
            np.testing.assert_allclose(line.get_ydata(), design @ coefficients)
        assert tuple(fit.components for fit in region.fits) == before
    finally:
        plt.close(figure)


@pytest.mark.parametrize("source_folders", [True, False])
def test_slope_sd_does_not_invent_repeat_sweeps_from_record_order(source_folders):
    result = scientific_result(correlated=False)
    fits = []
    for fit in result.region_results[0].fits:
        if fit.spot_letter != "A":
            continue
        for duplicate in range(3):
            # Three records per voltage in one folder remain one known sweep.
            # With no folder evidence, each record is an unpaired observation.
            prefix = "C:\\synthetic\\SPOT A1\\" if source_folders else ""
            fits.append(replace(
                fit, spot_folder="SPOT A1" if source_folders else "",
                filepath=f"{prefix}{fit.voltage}-{duplicate}.asc",
                components=tuple(replace(c, center_cm1=c.center_cm1 + duplicate)
                                 for c in fit.components),
            ))
    groups = component_mean_groups(fits, ["A"], [-1.0, 0.0, 1.0])
    assert len(groups) == 2
    for group in groups:
        assert group["slope_centers"].shape == (int(source_folders), 3)
        assert np.all(group["center_sd"] > 0)


@pytest.mark.parametrize(("spots", "repeats", "offset", "sd"), [
    (("A", "B"), True, 3.0, np.sqrt(8.0)),
    (("A",), True, 1.0, np.sqrt(2.0)),
    (("A",), False, 0.0, None),
])
def test_peak_height_panel_uses_equal_spot_means_and_sample_sd(spots, repeats, offset, sd):
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    fits = []
    for fit in region.fits:
        if fit.spot_letter not in spots:
            continue
        base = 10 + 2 * fit.voltage
        fit.components = tuple(replace(c, height=base + 10 * i + (5 if fit.spot_letter == "B" else 0))
                               for i, c in enumerate(fit.components))
        fits.append(fit)
        if repeats and fit.spot_letter == "A":
            fits.append(replace(
                fit, filepath=f"C:/synthetic/A/repeat-{fit.voltage}.asc",
                components=tuple(replace(c, height=c.height + 2) for c in fit.components),
            ))
    region.fits = tuple(fits)

    figure = AnalysisGalleryRegistry(result).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean",
    ))
    try:
        axis = next(axis for axis in figure.axes
                    if any(line.get_gid() == "mean-peak-height" for line in axis.lines))
        points = [line for line in axis.lines if line.get_gid() == "mean-peak-height"]
        assert len(points) == 2
        for i, line in enumerate(points):
            np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
            np.testing.assert_allclose(line.get_ydata(), np.array([8, 10, 12]) + 10 * i + offset)
            assert line.get_linestyle() == "None"
        bars = [c for c in axis.containers if isinstance(c, ErrorbarContainer)]
        assert len(bars) == (0 if sd is None else 2)
        for bar in bars:
            errors = [(segment[1, 1] - segment[0, 1]) / 2
                      for segment in bar.lines[2][0].get_segments()]
            np.testing.assert_allclose(errors, [sd] * 3)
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


@pytest.mark.parametrize("voltages", [EARLY_SUBSET, LATE_SUBSET])
def test_summary_permission_header_and_near_zero_se_legends_stay_in_bounds(voltages):
    figure = AnalysisGalleryRegistry(_result_at(voltages)).build(GallerySelection(
        "region-one", "voltage", "voltage-set-mean", voltage_domain=SHARED_DOMAIN,
    ))
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        title = figure._suptitle.get_window_extent(renderer)
        status = next(text for text in figure.texts
                      if text.get_gid() == "center-quantification-status").get_window_extent(renderer)
        assert status.y1 < title.y0
        for axis in figure.axes:
            assert axis.get_window_extent(renderer).y1 < status.y0
            legend = axis.get_legend()
            if legend is not None:
                box = legend.get_window_extent(renderer)
                assert 0 <= box.x0 < box.x1 <= figure.bbox.width
                assert 0 <= box.y0 < box.y1 <= figure.bbox.height
    finally:
        plt.close(figure)
