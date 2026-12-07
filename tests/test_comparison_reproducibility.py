"""Separate acquisition slope SD and pooled-position SD over each full measured range."""

from dataclasses import replace
from statistics import stdev

import numpy as np
import pytest

from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import draw, response_fixture
from test_multicohort_summary import _region


def metric_rows(ledger):
    return [row for row in ledger if row["kind"] == "reproducibility"]


def fixture_position_sds(potentials):
    # A has two distinct measurements at zero; B and C have one each.
    return [stdev([-.2, .2, .1, .2]) if v == 0 else abs(v+.1) for v in potentials]


def test_full_grid_mean_sample_sd_and_repeat_first_means_preserve_sources():
    comparison, results = response_fixture()
    before = _overview_snapshot(results)
    figure, ledger = draw("slope_position_sd", comparison, results,
                          baseline_cohort_id=None, baseline_peak=None)
    rows = metric_rows(ledger)
    assert len(rows) == 2
    assert [row["slope_summary"]["mean"] for row in rows] == pytest.approx([4, 5])
    potentials = [[-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1], [-0.2, -0.1, 0, 0.1]]
    for row, volts in zip(rows, potentials):
        expected_sd = fixture_position_sds(volts)
        assert row["potentials_v"] == volts
        assert row["slope_summary"]["sd"] == pytest.approx(1)
        assert row["slope_summary"]["count"] == 3
        assert [v["sd"] for v in row["position_rows"]] == pytest.approx(expected_sd, abs=1e-10)
        assert row["position_sd_mean_cm1"] == pytest.approx(np.mean(expected_sd))
        assert row["potential_count"] == row["position_valid_potential_count"] == len(volts)
        assert all(v["count"] == 3 for v in row["position_rows"])
        assert [v["sd_count"] for v in row["position_rows"]] == [4 if v == 0 else 3 for v in volts]
        assert row["scope"] == "full"
        assert row["omitted_potentials_v"] == []
        assert all(spot["potentials_v"] == volts for spot in row["spot_fits"])
    source = next(row for row in ledger if row["kind"] == "source_summary")
    assert source["repeats"]["A"][0] == 2
    assert figure.axes[0].get_xlabel() == "Slope SD (cm⁻¹ V⁻¹)"
    assert figure.axes[0].get_ylabel() == "Mean Position SD (cm⁻¹)"
    assert len(figure.axes[0].lines) == 2
    for line, row in zip(figure.axes[0].lines, rows):
        assert line.get_xdata() == pytest.approx([1])
        assert line.get_ydata() == pytest.approx([row["position_sd_mean_cm1"]])
        assert line.get_linestyle() == "None"
    assert _overview_snapshot(results) == before


def test_spot_offsets_change_position_sd_without_changing_slope_sd():
    comparison, results = response_fixture()
    _, initial = draw("slope_position_sd", comparison, results)
    for result in results.values():
        for fit in result.region_results[0].fits:
            component = fit.components[0]
            fit.components = (replace(component, center_cm1=component.center_cm1+2*"ABC".index(fit.spot_letter)),)
    _, shifted = draw("slope_position_sd", comparison, results)
    for old, new in zip(metric_rows(initial), metric_rows(shifted)):
        assert new["slope_summary"]["mean"] == pytest.approx(old["slope_summary"]["mean"])
        assert new["slope_summary"]["sd"] == pytest.approx(old["slope_summary"]["sd"])
        assert new["position_sd_mean_cm1"] > 10*old["position_sd_mean_cm1"]


def test_identical_slopes_can_have_nonzero_position_sd():
    comparison, results = response_fixture()
    for result in results.values():
        for fit in result.region_results[0].fits:
            centre = 2240 + "ABC".index(fit.spot_letter) + 4*fit.voltage
            fit.components = (replace(fit.components[0], center_cm1=centre),)
    _, ledger = draw("slope_position_sd", comparison, results)
    for row in metric_rows(ledger):
        assert row["slope_summary"]["sd"] == pytest.approx(0, abs=1e-10)
        expected = [stdev([0, 0, 1, 2]) if v == 0 else 1 for v in row["potentials_v"]]
        assert row["position_sd_mean_cm1"] == pytest.approx(np.mean(expected))


def test_variable_coverage_uses_unweighted_voltage_mean_sd_and_mean_of_spot_slopes():
    comparison, results = response_fixture()
    expected = []
    for key, result in results.items():
        fits = [fit for fit in result.region_results[0].fits
                if not (fit.spot_letter == "C" and fit.voltage == -0.2)]
        groups = {}
        for fit in fits:
            index = "ABC".index(fit.spot_letter)
            centre = 2240 + index + (3+index)*fit.voltage + 10*(index+1)*fit.voltage**2
            fit.components = (replace(fit.components[0], center_cm1=centre),)
            groups.setdefault(fit.spot_letter, {})[fit.voltage] = centre
        results[key] = replace(result, region_results=(_region(fits),))
        slopes = [np.linalg.lstsq(np.column_stack((list(values), np.ones(len(values)))),
                                  list(values.values()), rcond=None)[0][0] for values in groups.values()]
        potentials = sorted({v for values in groups.values() for v in values})
        sd = [stdev([fit.components[0].center_cm1 for fit in fits if fit.voltage == v]) for v in potentials]
        expected.append((np.mean(slopes), np.std(slopes, ddof=1), np.mean(sd), potentials))
    _, ledger = draw("slope_position_sd", comparison, results)
    for row, (mean, slope_sd, position_sd, potentials) in zip(metric_rows(ledger), expected):
        assert row["slope_summary"]["mean"] == pytest.approx(mean)
        assert row["slope_summary"]["sd"] == pytest.approx(slope_sd)
        assert row["position_sd_mean_cm1"] == pytest.approx(position_sd)
        assert [v["count"] for v in row["position_rows"]] == [2, *([3]*(len(potentials)-1))]
        assert row["spot_fits"][2]["potentials_v"] == potentials[1:]
        assert row["slope_summary"]["count"] == 3


@pytest.mark.parametrize("potentials", [
    [[-0.2, 0], [0, 0.1]],
    [[-0.2, -0.1], [0, 0.1]],
])
def test_one_or_no_common_potential_does_not_limit_independent_metrics(potentials):
    comparison, results = response_fixture(potentials)
    figure, ledger = draw("slope_position_sd", comparison, results)
    for row, volts in zip(metric_rows(ledger), potentials):
        assert row["slope_summary"]["sd"] == pytest.approx(1)
        assert row["slope_summary"]["count"] == 3
        assert row["potentials_v"] == volts
        assert row["position_sd_mean_cm1"] == pytest.approx(np.mean(fixture_position_sds(volts)))
    assert len(figure.axes[0].lines) == 2


def test_single_measured_potential_keeps_position_metric_but_withholds_slope_sd():
    comparison, results = response_fixture([[0], [0]])
    figure, ledger = draw("slope_position_sd", comparison, results)
    for row in metric_rows(ledger):
        assert row["slope_summary"]["mean"] is None and row["slope_summary"]["sd"] is None
        assert row["slope_summary"]["count"] == 0
        assert row["position_sd_mean_cm1"] == pytest.approx(stdev([-.2, .2, .1, .2]))
        assert row["potential_count"] == 1
    assert not figure.axes[0].lines


def test_missing_position_sd_is_not_zero_or_removed_from_mean():
    comparison, results = response_fixture()
    result = results["dataset-0"]
    fits = [fit for fit in result.region_results[0].fits
            if fit.voltage != -0.2 or fit.spot_letter == "A"]
    results["dataset-0"] = replace(result, region_results=(_region(fits),))
    figure, ledger = draw("slope_position_sd", comparison, results)
    row = metric_rows(ledger)[0]
    assert row["position_rows"][0]["count"] == 1
    assert row["position_rows"][0]["sd"] is None
    assert row["position_sd_mean_cm1"] is None
    assert row["position_valid_potential_count"] == 6
    assert row["potential_count"] == 7
    assert row["slope_summary"]["sd"] == pytest.approx(1)
    assert len(figure.axes[0].lines) == 1
    assert any(r.get("metric") == "position_sd" for r in ledger if r["kind"] == "unavailable")


def test_single_spot_has_no_sd_and_no_fake_origin_point():
    comparison, results = response_fixture()
    for key, result in results.items():
        results[key] = replace(result, region_results=(_region(
            [fit for fit in result.region_results[0].fits if fit.spot_letter == "A"]),))
    figure, ledger = draw("slope_position_sd", comparison, results)
    for row in metric_rows(ledger):
        assert row["slope_summary"]["mean"] is not None
        assert row["slope_summary"]["sd"] is None and row["position_sd_mean_cm1"] is None
    assert not figure.axes[0].lines


def test_missing_selected_peak_remains_explicit():
    comparison, results = response_fixture()
    _, ledger = draw("slope_position_sd", comparison, results, selected_peaks={})
    assert not metric_rows(ledger)
    assert any(row["kind"] == "unavailable" for row in ledger)


def test_single_dataset_uses_its_measured_grid_and_baseline_toggle_has_no_effect():
    options = dict(visible_cohort_ids=("dataset-0",))
    _, original = draw("slope_position_sd", **options)
    _, toggled = draw("slope_position_sd", **options, show_spots=True,
                       baseline_cohort_id=None, baseline_peak=None)
    assert metric_rows(original) == metric_rows(toggled)
    row, = metric_rows(original)
    assert row["potentials_v"] == [-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1]
    _, together = draw("slope_position_sd")
    assert metric_rows(together)[0] == row


def test_unshared_endpoints_change_both_metrics_and_use_entire_range():
    potentials = [[-0.2, -0.1, 0, 0.1], [-0.4, -0.2, -0.1, 0, 0.1, 0.4]]
    comparison, results = response_fixture(potentials)
    _, initial = draw("slope_position_sd", comparison, results)
    for fit in results["dataset-1"].region_results[0].fits:
        if fit.voltage == 0.4:
            fit.components = (replace(fit.components[0],
                                      center_cm1=fit.components[0].center_cm1 + "ABC".index(fit.spot_letter)),)
    _, updated = draw("slope_position_sd", comparison, results)
    first, second = metric_rows(updated)
    assert first == metric_rows(initial)[0]
    assert second["slope_summary"]["sd"] > metric_rows(initial)[1]["slope_summary"]["sd"]
    assert second["position_sd_mean_cm1"] > metric_rows(initial)[1]["position_sd_mean_cm1"]
    assert second["potentials_v"] == potentials[1]
    assert all(row["potentials_v"] == potentials[1] for row in second["spot_fits"])


def test_unestimable_spot_is_counted_and_explained_separately():
    comparison, results = response_fixture()
    result = results["dataset-0"]
    results["dataset-0"] = replace(result, region_results=(_region(
        [fit for fit in result.region_results[0].fits if fit.spot_letter != "C" or fit.voltage == 0]),))
    _, ledger = draw("slope_position_sd", comparison, results)
    row = metric_rows(ledger)[0]
    assert row["slope_summary"]["count"] == 2 and row["total_spot_count"] == 3
    assert row["position_sd_mean_cm1"] is not None
    assert any(r.get("spot") == "C" for r in ledger if r["kind"] == "unavailable")


def test_mean_position_sd_uses_arithmetic_mean_for_unequal_voltage_sds():
    comparison, results = response_fixture([[-0.2, 0, 0.1]] * 2)
    sd_by_voltage = {-0.2: 1.0, 0: 1.0, 0.1: 3.0}
    for result in results.values():
        for fit in result.region_results[0].fits:
            centre = 2240 + ("ABC".index(fit.spot_letter)-1)*sd_by_voltage[fit.voltage]
            fit.components = (replace(fit.components[0], center_cm1=centre),)
    figure, ledger = draw("slope_position_sd", comparison, results)
    for line, row in zip(figure.axes[0].lines, metric_rows(ledger)):
        expected = [1, stdev([-1, -1, 0, 1]), 3]
        assert [position["sd"] for position in row["position_rows"]] == pytest.approx(expected)
        assert row["position_sd_mean_cm1"] == pytest.approx(np.mean(expected))
        assert row["position_sd_mean_cm1"] != pytest.approx(np.sqrt(np.mean(np.square(expected))))
        assert "position_sd_rms_cm1" not in row
        assert line.get_ydata() == pytest.approx([np.mean(expected)])
