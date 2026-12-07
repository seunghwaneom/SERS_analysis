"""Common-interval response uses native observations and recomputes descriptive OLS."""

from dataclasses import replace
from statistics import stdev

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import comparison_peak_options
from sers_core.display_formatting import voltage_axis_limits
from test_comparison_multipeak import multipeak_fixture
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_repeat_sd import mixed_repeat_fixture, selected_rows
from test_comparison_response_plotting import draw, response_fixture


PANEL = "response_precision_common_range"


def scope(ledger):
    return next(row for row in ledger if row["kind"] == "common_voltage_range")


def test_common_interval_keeps_native_steps_and_recomputes_ols_and_sd():
    potentials = [[-.4, -.2, -.1, 0., .1, .3], [-.2, -.15, -.1, -.05, 0., .05, .1]]
    comparison, results = response_fixture(potentials)
    for result in results.values():
        region = result.region_results[0]
        region.fits = tuple(replace(fit, components=(replace(
            fit.components[0], center_cm1=fit.components[0].center_cm1
            + (1 + "ABC".index(fit.spot_letter))
            * (25 * fit.voltage**2 + 30 * max(fit.voltage - .1, 0))),)) for fit in region.fits)
    before = _overview_snapshot(results)
    _, full_before = draw("response_precision", comparison, results)
    fig, ledger = draw(PANEL, comparison, results, show_spots=True)
    FigureCanvasAgg(fig).draw()
    assert scope(ledger)["range_v"] == (-.2, .1)
    for index, key in enumerate(results):
        volts = [v for v in potentials[index] if -.2 <= v <= .1]
        rows = [r for r in ledger if r["kind"] == "mean" and r["cohort"] == key]
        assert [r["potential_v"] for r in rows] == volts
        original = [r for r in full_before if r["kind"] == "mean" and r["cohort"] == key
                    and -.2 <= r["potential_v"] <= .1]
        assert rows == original  # Same points, SD, source counts and fixed own-zero baseline.
        fits = results[key].region_results[0].fits
        spot_values = [[np.mean([f.components[0].center_cm1 for f in fits
                                if f.spot_letter == spot and f.voltage == v]) for v in volts]
                       for spot in "ABC"]
        slopes = [np.polyfit(volts, np.asarray(values) - values[0], 1)[0] for values in spot_values]
        mean_values = np.mean(spot_values, axis=0)
        mean_slope, offset = np.polyfit(volts, mean_values - mean_values[0], 1)
        intercept = offset + mean_values[0]
        row, = [r for r in ledger if r["kind"] == "response_fit" and r["cohort"] == key]
        assert row["mean_fit"]["slope_cm1_per_v"] == pytest.approx(mean_slope)
        assert row["mean_fit"]["intercept_cm1"] == pytest.approx(intercept)
        assert row["slope_summary"]["sd"] == pytest.approx(stdev(slopes))
        assert row["slope_summary"]["count"] == 3
        assert all(r["potentials_v"] == volts for r in row["spot_fits"])
    for ax in fig.axes:
        assert ax.get_xlim() == pytest.approx(voltage_axis_limits((-.2, .1)))
        # Exclude the axes-coordinate horizontal zero guide.
        for line in ax.lines:
            if line.get_transform() == ax.transData:
                assert all(-.2 <= float(v) <= .1 for v in line.get_xdata())
    full_fit, = selected_rows(full_before, "response_fit")
    cropped_fit, = selected_rows(ledger, "response_fit")
    assert cropped_fit["mean_fit"]["slope_cm1_per_v"] != pytest.approx(full_fit["mean_fit"]["slope_cm1_per_v"])
    assert cropped_fit["slope_summary"]["sd"] != pytest.approx(full_fit["slope_summary"]["sd"])
    _, full_after = draw("response_precision", comparison, results)
    assert full_after == full_before
    assert _overview_snapshot(results) == before


def test_hidden_datasets_do_not_constrain_common_range():
    comparison, results = response_fixture([[-.4, -.2, 0., .1, .3], [-.2, -.1, 0., .1]])
    _, ledger = draw(PANEL, comparison, results, visible_cohort_ids=("dataset-0",))
    assert scope(ledger)["range_v"] == (-.4, .3)
    assert [r["potential_v"] for r in selected_rows(ledger, "mean")] == [-.4, -.2, 0., .1, .3]


def test_each_selected_peak_constrains_common_range():
    comparison, results = multipeak_fixture()
    extra_region = results["dataset-0"].region_results[1]
    extra_region.fits = tuple(f for f in extra_region.fits if -.1 <= f.voltage <= .05)
    choices = _selected_overview(comparison, results)["selected_peaks"]
    options = comparison_peak_options(comparison, results)
    choices["dataset-0"] = (options["dataset-0"][0][0], options["dataset-0"][3][0])
    _, ledger = draw(PANEL, comparison, results, selected_peaks=choices)
    assert scope(ledger)["range_v"] == (-.1, .05)
    assert len(scope(ledger)["series"]) == 3
    sources = [r for r in ledger if r["kind"] == "source_summary"]
    assert len(sources) == 3
    assert all(all(-.1 <= v <= .05 for v in row["potentials"]) for row in sources)


@pytest.mark.parametrize("missing_voltage,expected_slopes", [(-.6, [2, 4, 6, 10, 14]), (.1, [2, 4, 6, 10])])
def test_repeat_completeness_and_sample_sd_are_checked_inside_common_range(missing_voltage, expected_slopes):
    comparison, results = mixed_repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(f for f in region.fits
                        if not (f.spot_folder == "SPOT B3" and f.voltage == missing_voltage))
    _, ledger = draw(PANEL, comparison, results)
    row, = selected_rows(ledger, "response_fit")
    assert scope(ledger)["range_v"] == (-.2, .1)
    assert row["sd_basis"] == "repeat_sweep"
    assert len(row["spot_fits"]) == 2
    assert row["slope_summary"]["count"] == len(expected_slopes)
    assert row["slope_summary"]["sd"] == pytest.approx(stdev(expected_slopes))
    assert all(r["potentials_v"] == [-.2, 0., .1] for r in row["sample_fits"] if r["fit"])
    zero, = [r for r in selected_rows(ledger, "mean") if r["potential_v"] == 0]
    assert zero["count"] == 2 and zero["sd_count"] == 5
    assert zero["sd"] == pytest.approx(stdev([2200, 2204, 2210, 2220, 2230]))
    assert zero["shift_cm1"] == 0


@pytest.mark.parametrize("missing_selection", [False, True])
def test_unavailable_member_or_disjoint_ranges_cannot_be_silently_omitted(missing_selection):
    comparison, results = response_fixture([[-.5, -.4, -.3], [0., .1, .2]])
    kwargs = {}
    if missing_selection:
        kwargs["selected_peaks"] = _selected_overview(comparison, results)["selected_peaks"]
        kwargs["selected_peaks"]["dataset-0"] = None
    _, ledger = draw(PANEL, comparison, results, **kwargs)
    assert scope(ledger)["range_v"] is None
    assert scope(ledger)["reason"]
    assert not any(r["kind"] in ("mean", "response_fit") for r in ledger)
    assert len([r for r in ledger if r["kind"] == "unavailable"]) == 2


def test_single_common_potential_has_points_but_no_fabricated_slope():
    comparison, results = response_fixture([[-.2, -.1, 0.], [0., .1, .2]])
    _, ledger = draw(PANEL, comparison, results)
    assert scope(ledger)["range_v"] == (0., 0.)
    assert all(r["potential_v"] == 0 for r in ledger if r["kind"] == "mean")
    fits = [r for r in ledger if r["kind"] == "response_fit"]
    assert len(fits) == 2
    assert all(r["mean_fit"] is None and r["slope_summary"]["sd"] is None for r in fits)


def test_missing_exact_zero_baseline_is_not_invented_by_cropping():
    comparison, results = response_fixture([[-.2, -.1, .1], [-.2, -.1, 0., .1]])
    _, ledger = draw(PANEL, comparison, results)
    assert scope(ledger)["range_v"] == (-.2, .1)
    assert selected_rows(ledger, "unavailable")
    assert not selected_rows(ledger, "mean")
    assert any(r["kind"] == "mean" and r["cohort"] == "dataset-1" for r in ledger)
