"""Au/Ag slope comparison: full measured ranges, free-intercept OLS and sample SD."""

from dataclasses import replace

import numpy as np
import pytest

from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import draw, response_fixture
from test_multicohort_summary import _region


def slope_rows(ledger):
    return [row for row in ledger if row["kind"] == "slope_comparison"]


def test_au_ag_mean_curve_ols_and_sample_spot_sd_preserve_stored_evidence():
    comparison, results = response_fixture()
    before = _overview_snapshot(results)
    fig, ledger = draw("slope_spot_sd", comparison, results)
    rows = slope_rows(ledger)
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in rows] == pytest.approx([4, 5])
    assert [row["slope_summary"]["sd"] for row in rows] == pytest.approx([1, 1])
    assert [row["slope_summary"]["count"] for row in rows] == [3, 3]
    for index, row in enumerate(rows):
        assert row["potentials_v"] == ([-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1] if index == 0
                                       else [-0.2, -0.1, 0, 0.1])
        assert row["scope"] == "full" and row["omitted_potentials_v"] == []
        assert row["mean_fit"]["slope_cm1_per_v"] == pytest.approx(row["slope_summary"]["mean"])
    source = next(row for row in ledger if row["kind"] == "source_summary")
    assert source["repeats"]["A"][0] == 2  # Repeats cannot overweight SPOT A.
    assert [text.get_text() for text in fig.axes[0].texts] == ["4.0 ± 1.0", "5.0 ± 1.0"]
    assert fig.axes[0].get_ylabel() == "cm⁻¹ V⁻¹"
    assert _overview_snapshot(results) == before


def test_nonlinear_centres_use_each_full_range_and_retain_full_precision():
    ranges = [[-0.2, -0.03, 0.1], [-0.4, -0.2, -0.03, 0.1, 0.2, 0.4]]
    comparison, results = response_fixture(ranges)
    expected = []
    for index, (key, result) in enumerate(results.items()):
        volts = ranges[index]
        design = np.column_stack((volts, np.ones(len(volts))))
        spot_centres = []
        for spot_index, spot in enumerate("ABC"):
            slope = 4.26 + index + (spot_index-1)*0.37
            centres = 2240 + spot_index*0.1 + slope*np.array(volts) + 7*np.square(volts)
            spot_centres.append(centres)
            for fit in result.region_results[0].fits:
                if fit.spot_letter == spot:
                    fit.components = (replace(fit.components[0], center_cm1=centres[volts.index(fit.voltage)]),)
        expected.append(np.linalg.lstsq(design, np.mean(spot_centres, axis=0), rcond=None)[0][0])
    fig, ledger = draw("slope_spot_sd", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    rows = slope_rows(ledger)
    assert [row["potentials_v"] for row in rows] == ranges
    assert all(spot["potentials_v"] == row["potentials_v"] for row in rows for spot in row["spot_fits"])
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in rows] == pytest.approx(expected)
    assert [row["slope_summary"]["sd"] for row in rows] == pytest.approx([0.37, 0.37])
    assert [text.get_text() for text in fig.axes[0].texts] == [f"{v:.1f} ± 0.4" for v in expected]
    assert all(row["slope_summary"]["sd"] != 0.4 for row in rows)


def test_partial_spot_coverage_retains_every_available_potential():
    comparison, results = response_fixture()
    expected = []
    for key, result in results.items():
        fits = []
        for fit in result.region_results[0].fits:
            if key == "dataset-0" and fit.spot_letter == "C" and fit.voltage == -0.2:
                continue
            if fit.voltage < -0.1:
                fit.components = (replace(fit.components[0], center_cm1=9000),)
            fits.append(fit)
        results[key] = replace(result, region_results=(_region(fits),))
        groups = {}
        for fit in fits:
            groups.setdefault(fit.spot_letter, {}).setdefault(fit.voltage, []).append(fit.components[0].center_cm1)
        groups = {spot: {v: np.mean(values) for v, values in observations.items()}
                  for spot, observations in groups.items()}
        volts = sorted({v for values in groups.values() for v in values})
        means = [np.mean([values[v] for values in groups.values() if v in values]) for v in volts]
        slope = np.linalg.lstsq(np.column_stack((volts, np.ones(len(volts)))), means, rcond=None)[0][0]
        spot_slopes = []
        for values in groups.values():
            grid = sorted(values)
            spot_slopes.append(np.linalg.lstsq(np.column_stack((grid, np.ones(len(grid)))),
                                              [values[v] for v in grid], rcond=None)[0][0])
        expected.append((slope, np.std(spot_slopes, ddof=1)))
    _, ledger = draw("slope_spot_sd", comparison, results)
    rows = slope_rows(ledger)
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in rows] == pytest.approx([v[0] for v in expected])
    assert [row["slope_summary"]["sd"] for row in rows] == pytest.approx([v[1] for v in expected])
    assert all(-0.2 in row["potentials_v"] for row in rows)
    assert all(row["slope_summary"]["count"] == 3 for row in rows)
    assert all(row["omitted_potentials_v"] == [] for row in rows)
    assert rows[0]["mean_spot_counts"][0] == 2
    assert -0.2 not in rows[0]["spot_fits"][2]["potentials_v"]
    assert -0.2 in rows[1]["spot_fits"][2]["potentials_v"]


@pytest.mark.parametrize("potentials", [
    [[-0.2, 0], [-0.1, 0]],
    [[-0.2, -0.1], [0, 0.1]],
])
def test_full_ranges_do_not_require_common_potentials(potentials):
    comparison, results = response_fixture(potentials)
    _, ledger = draw("slope_spot_sd", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    rows = slope_rows(ledger)
    assert [row["potentials_v"] for row in rows] == potentials
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in rows] == pytest.approx([4, 5])
    assert [row["slope_summary"]["sd"] for row in rows] == pytest.approx([1, 1])


def test_one_spot_two_nonzero_potentials_has_slope_but_no_sd():
    comparison, results = response_fixture([[-0.2, -0.1], [-0.2, -0.1]])
    for key, result in results.items():
        fits = [fit for fit in result.region_results[0].fits if fit.spot_letter == "A"]
        results[key] = replace(result, region_results=(_region(fits),))
    fig, ledger = draw("slope_spot_sd", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    rows = slope_rows(ledger)
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in rows] == pytest.approx([3, 4])
    assert all(row["slope_summary"]["sd"] is None for row in rows)
    assert all(not errorbar.has_yerr for errorbar in fig.axes[0].containers)


@pytest.mark.parametrize("kwargs,potentials", [
    ({"visible_cohort_ids": ("dataset-0",)}, None),
    ({"selected_peaks": {}}, None),
    ({}, [[0], [-0.2, -0.1]]),
])
def test_incomplete_comparisons_do_not_silently_drop_a_member(kwargs, potentials):
    comparison, results = response_fixture(potentials)
    _, ledger = draw("slope_spot_sd", comparison, results, **kwargs)
    assert not slope_rows(ledger)
    assert any(row["kind"] == "unavailable" for row in ledger)


@pytest.mark.parametrize("single_potential_spots", ["C", "ABC"])
def test_unestimable_spot_slopes_are_reported_without_losing_mean_data(single_potential_spots):
    comparison, results = response_fixture()
    result = results["dataset-0"]
    keep_voltage = dict(A=-0.2, B=0, C=0.1)
    fits = [fit for fit in result.region_results[0].fits
            if fit.spot_letter not in single_potential_spots or fit.voltage == keep_voltage[fit.spot_letter]]
    results["dataset-0"] = replace(result, region_results=(_region(fits),))
    fig, ledger = draw("slope_spot_sd", comparison, results)
    row = slope_rows(ledger)[0]
    assert row["potentials_v"] == sorted({fit.voltage for fit in fits})
    assert row["mean_fit"] is not None
    assert row["slope_summary"]["count"] == 3-len(single_potential_spots)
    assert {r["spot"] for r in ledger if r["kind"] == "unavailable"} == set(single_potential_spots)
    if single_potential_spots == "ABC":
        assert row["slope_summary"]["sd"] is None
        assert not fig.axes[0].containers[0].has_yerr


def test_spot_toggle_does_not_add_individual_slope_markers():
    hidden, hidden_ledger = draw("slope_spot_sd", show_spots=False)
    shown, shown_ledger = draw("slope_spot_sd", show_spots=True)
    assert slope_rows(hidden_ledger) == slope_rows(shown_ledger)
    assert hidden.axes[0].get_ylim() == shown.axes[0].get_ylim()
    for figure in (hidden, shown):
        assert not any(collection.__class__.__name__ == "PathCollection"
                       for collection in figure.axes[0].collections)


def test_small_slopes_do_not_create_duplicate_one_decimal_axis_labels():
    comparison, results = response_fixture()
    for result in results.values():
        for fit in result.region_results[0].fits:
            centre = 2240 + (fit.components[0].center_cm1-2240)*0.001
            fit.components = (replace(fit.components[0], center_cm1=centre),)
    fig, _ = draw("slope_spot_sd", comparison, results)
    axis = fig.axes[0]
    low, high = axis.get_ylim()
    ticks = [value for value in axis.get_yticks() if low <= value <= high]
    labels = [axis.yaxis.get_major_formatter()(value, index) for index, value in enumerate(ticks)]
    assert len(set(labels)) == len(labels)
    assert [float(label) for label in labels] == pytest.approx(ticks)
