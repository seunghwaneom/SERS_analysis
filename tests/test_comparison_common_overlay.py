"""Exact common-potential overlay of independent stored Au/Ag means."""

from dataclasses import replace
from statistics import stdev

import numpy as np
import pytest
from matplotlib.collections import PathCollection

from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import draw, response_fixture
from test_multicohort_summary import _region


PANEL = "response_common_overlay"


def test_overlay_preserves_means_sd_baseline_and_uses_one_axis_at_common_potentials():
    comparison, results = response_fixture([
        [-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
        [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4],
    ])
    before = _overview_snapshot(results)
    fig, ledger = draw(PANEL, comparison, results)
    reference, full = draw("response_precision", comparison, results)
    common = [-0.2, -0.1, 0, 0.1]
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    low, high = ax.get_xlim()
    ticks = [v for v in ax.get_xticks() if low <= v <= high]
    np.testing.assert_allclose(ticks, np.linspace(-0.4, 0.4, 17), atol=1e-12)
    assert all(ax.get_xlim() == original.get_xlim() for original in reference.axes)
    means = [row for row in ledger if row["kind"] == "mean"]
    expected = [row for row in full if row["kind"] == "mean" and row["potential_v"] in common]
    assert means == expected and len(means) == 8
    for row in means:
        slope = 4 if row["cohort"] == "dataset-0" else 5
        assert row["shift_cm1"] == pytest.approx(slope*row["potential_v"], abs=1e-10)
        expected_sd = stdev([-.2, .2, .1, .2]) if row["potential_v"] == 0 else abs(0.1+row["potential_v"])
        assert row["sd"] == pytest.approx(expected_sd, abs=1e-10)
        assert row["count"] == 3
        assert row["baseline_cm1"] == pytest.approx(2240.1)
    lines = [line for line in ax.lines if line.get_label().startswith("D")]
    assert len(lines) == 2
    assert len({line.get_marker() for line in lines}) == 2
    assert len({line.get_color() for line in lines}) == 2
    for line in lines:
        np.testing.assert_array_equal(line.get_xdata(), common)
        assert line.get_linestyle() == "None"
    fits = [row for row in ledger if row["kind"] == "response_fit"]
    assert [row["mean_fit"]["slope_cm1_per_v"] for row in fits] == pytest.approx([4, 5])
    assert all(row["potentials_v"] == common and row["scope"] == "common" for row in fits)
    ols = [line for line in ax.lines if line.get_label().startswith("OLS")]
    assert len(ols) == 2
    for line, slope in zip(ols, [4, 5]):
        np.testing.assert_array_equal(line.get_xdata(), [common[0], common[-1]])
        np.testing.assert_allclose(line.get_ydata(), slope*np.asarray([common[0], common[-1]]))
    assert _overview_snapshot(results) == before


def test_relative_overlay_zeros_each_selected_peak_independently():
    from test_comparison_multipeak import multi_choices, multipeak_fixture

    comparison, results = multipeak_fixture()
    _, ledger = draw(PANEL, comparison, results, **multi_choices(comparison, results))
    zero_rows = [row for row in ledger if row["kind"] == "mean" and row["potential_v"] == 0]
    assert len(zero_rows) == 6
    assert all(row["shift_cm1"] == 0.0 for row in zero_rows)
    for row in zero_rows:
        slot = int(row["selected_peak"][2].split("-")[-1])
        assert row["baseline_cm1"] == pytest.approx(2240.1 + slot * 10)


@pytest.mark.parametrize("case, reason", [
    ("disjoint", "No common measured potentials"),
    ("missing_peak", "Every displayed dataset needs an available selected peak"),
    ("missing_evidence", "Every displayed dataset needs an available selected peak"),
    ("unresolved", "Every displayed dataset needs an available selected peak"),
    ("missing_baseline", "baseline_missing_measured_exact_zero"),
    ("only_ag", "Select Au and Ag datasets only"),
    ("unknown_metal", "Select Au and Ag datasets only"),
])
def test_unavailable_overlay_never_silently_drops_a_member(case, reason):
    comparison, results = response_fixture(
        [[-0.2, -0.1], [0, 0.1]] if case == "disjoint" else None)
    kwargs = {}
    if case == "missing_peak":
        kwargs["selected_peaks"] = {"dataset-1": ("region", "cn", "component-0")}
    elif case == "missing_evidence":
        results.pop("dataset-0")
    elif case == "unresolved":
        comparison = replace(comparison, statuses=(
            replace(comparison.statuses[0], state="failed", reasons=("synthetic failure",)),
            comparison.statuses[1]))
    elif case == "missing_baseline":
        region = results["dataset-0"].region_results[0]
        region.fits = tuple(fit for fit in region.fits if fit.voltage != 0)
    elif case == "only_ag":
        kwargs["visible_cohort_ids"] = ("dataset-0",)
    elif case == "unknown_metal":
        comparison = replace(comparison, request=replace(comparison.request, cohorts=(
            replace(comparison.request.cohorts[0], metal_folder_label=None),
            comparison.request.cohorts[1])))
    fig, ledger = draw(PANEL, comparison, results, **kwargs)
    assert not [row for row in ledger if row["kind"] == "mean"]
    assert not [line for line in fig.axes[0].lines if line.get_label().startswith("D")]
    assert any(row["kind"] == "unavailable" and reason in row["reason"] for row in ledger)


def test_common_voltages_use_exact_values_without_rounding_or_interpolation():
    comparison, results = response_fixture([
        [-0.2, -0.1, 0, 0.1], [-0.2, -0.1+1e-10, 0, 0.1]])
    _, ledger = draw(PANEL, comparison, results)
    assert next(row for row in ledger if row["kind"] == "common_potentials")["potentials_v"] == [-0.2, 0, 0.1]


def test_all_visible_members_define_common_set_with_independent_own_baselines():
    comparison, results = response_fixture()
    third = replace(comparison.request.cohorts[1], cohort_id="dataset-2",
                    member_paths=("dataset-2/0.asc",))
    results[third.cohort_id] = replace(results["dataset-1"], region_results=(_region([
        fit for fit in results["dataset-1"].region_results[0].fits if fit.voltage in (-0.1, 0, 0.1)
    ]),))
    comparison = replace(comparison, request=replace(comparison.request,
                         cohorts=(*comparison.request.cohorts, third)), folder_results=results)
    _, visible = draw(PANEL, comparison, results)
    _, hidden = draw(PANEL, comparison, results, visible_cohort_ids=("dataset-0", "dataset-2"))
    for ledger, count in ((visible, 9), (hidden, 6)):
        means = [row for row in ledger if row["kind"] == "mean"]
        assert len(means) == count
        assert {row["potential_v"] for row in means} == {-0.1, 0, 0.1}
        assert all(row["baseline_cm1"] == pytest.approx(2240.1) for row in means)
    assert [r for r in visible if r["kind"] == "mean" and r["cohort"] != "dataset-1"] == [
        r for r in hidden if r["kind"] == "mean"]


@pytest.mark.parametrize("single_measurement", [False, True])
def test_single_common_voltage_uses_repeat_sd_but_still_withholds_ols(single_measurement):
    comparison, results = response_fixture([[-0.1, 0], [0, 0.1]])
    for key, result in results.items():
        fits = [fit for fit in result.region_results[0].fits if fit.spot_letter == "A"]
        if single_measurement:
            fits = list({fit.voltage: fit for fit in fits}.values())
        results[key] = replace(result, region_results=(_region(fits),))
    fig, ledger = draw(PANEL, comparison, results)
    means = [row for row in ledger if row["kind"] == "mean"]
    assert len(means) == 2
    assert all(row["potential_v"] == 0 and row["count"] == 1 for row in means)
    if single_measurement:
        assert all(row["sd"] is None and row["sd_count"] == 1 for row in means)
        assert not fig.axes[0].containers
    else:
        assert all(row["sd"] == pytest.approx(stdev([-.2, .2])) and row["sd_count"] == 2 for row in means)
        assert len(fig.axes[0].containers) == 2
    assert not [line for line in fig.axes[0].lines if line.get_label().startswith("OLS")]
    assert all(row["mean_fit"] is None for row in ledger if row["kind"] == "response_fit")
    assert any("OLS requires" in (row.get("reason") or "") for row in ledger)
    ax = fig.axes[0]
    low, high = ax.get_xlim()
    ticks = [v for v in ax.get_xticks() if low <= v <= high]
    np.testing.assert_allclose(ticks, [-0.1, -0.05, 0, 0.05, 0.1], atol=1e-12)


def test_spot_toggle_only_shows_common_potentials_and_preserves_axes():
    plain, _ = draw(PANEL)
    spots, _ = draw(PANEL, show_spots=True)
    assert plain.axes[0].get_xlim() == spots.axes[0].get_xlim()
    assert plain.axes[0].get_ylim() == spots.axes[0].get_ylim()
    artists = [artist for artist in spots.axes[0].collections if isinstance(artist, PathCollection)]
    assert len(artists) == 6
    for artist in artists:
        assert set(artist.get_offsets()[:, 0]) == {-0.2, -0.1, 0, 0.1}
    empty, ledger = draw(PANEL, visible_cohort_ids=())
    assert ledger == []
    assert any("No datasets selected" in text.get_text() for text in empty.axes[0].texts)


def test_full_and_common_ols_fit_their_own_displayed_means_without_changing_evidence():
    grids = [[-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
             [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]]
    comparison, results = response_fixture(grids)
    # Nonlinear centres make the all-data and common-grid slopes different.
    for result in results.values():
        for fit in result.region_results[0].fits:
            fit.components[0].center_cm1 += 20*fit.voltage**2
    before = _overview_snapshot(results)
    slopes = {}
    for panel in ("response_full_overlay", PANEL):
        figure, ledger = draw(panel, comparison, results)
        assert len(figure.axes) == 1
        ax = figure.axes[0]
        low, high = ax.get_xlim()
        ticks = [v for v in ax.get_xticks() if low <= v <= high]
        np.testing.assert_allclose(ticks, np.linspace(-0.4, 0.4, 17), atol=1e-12)
        labels = [ax.xaxis.get_major_formatter()(v, i) for i, v in enumerate(ticks)]
        assert list(map(float, labels)) == list(range(-400, 401, 50))
        lines = [line for line in figure.axes[0].lines if line.get_label().startswith("D")]
        fit_lines = [line for line in figure.axes[0].lines if line.get_label().startswith("OLS")]
        for index, (line, fit_line) in enumerate(zip(lines, fit_lines, strict=True)):
            key = f"dataset-{index}"
            means = [row for row in ledger if row.get("cohort") == key and row["kind"] == "mean"]
            fit = next(row for row in ledger if row.get("cohort") == key and row["kind"] == "response_fit")
            expected_grid = grids[index] if panel == "response_full_overlay" else [-0.2, -0.1, 0, 0.1]
            assert fit["potentials_v"] == expected_grid
            slope, intercept = np.polyfit(expected_grid, [row["shift_cm1"] for row in means], 1)
            assert fit["mean_fit"]["slope_cm1_per_v"] == pytest.approx(slope)
            np.testing.assert_allclose(fit_line.get_ydata(), slope*fit_line.get_xdata()+intercept)
            np.testing.assert_array_equal(line.get_xdata(), expected_grid)
            assert line.get_linestyle() == "None"
            slopes[panel, key] = slope
    assert slopes["response_full_overlay", "dataset-1"] != pytest.approx(slopes[PANEL, "dataset-1"])
    assert _overview_snapshot(results) == before


def test_absolute_full_overlay_keeps_disjoint_ranges_without_zero():
    comparison, results = response_fixture([[-0.3, -0.2, -0.1], [0, 0.1, 0.2]])
    fig, ledger = draw("response_absolute_full_overlay", comparison, results)
    assert len([row for row in ledger if row["kind"] == "mean"]) == 6
    assert len([row for row in ledger if row["kind"] == "response_fit"]) == 2
    assert fig.axes[0].get_ylim()[0] > 2200
    _, relative = draw("response_full_overlay", comparison, results)
    assert not [row for row in relative if row["kind"] == "mean"]
    assert any(row.get("reason") == "baseline_missing_measured_exact_zero" for row in relative)


@pytest.mark.parametrize("common_only", [False, True])
def test_absolute_and_relative_overlays_use_distinct_own_zero_means_and_preserve_sd(common_only):
    comparison, results = response_fixture()
    # Different starting centres expose accidental use of a shared Au baseline.
    for fit in results["dataset-1"].region_results[0].fits:
        fit.components = tuple(replace(component, center_cm1=component.center_cm1 + 17)
                               for component in fit.components)
    before = _overview_snapshot(results)
    suffix = "common_overlay" if common_only else "full_overlay"
    absolute_fig, absolute = draw("response_absolute_" + suffix, comparison, results)
    relative_fig, relative = draw("response_" + suffix, comparison, results,
                                  baseline_cohort_id=None, baseline_peak=None)
    absolute_means = [row for row in absolute if row["kind"] == "mean"]
    relative_means = [row for row in relative if row["kind"] == "mean"]
    assert len(absolute_means) == len(relative_means) > 0
    for absolute_row, relative_row in zip(absolute_means, relative_means, strict=True):
        baseline = 2240.1 if absolute_row["cohort"] == "dataset-0" else 2257.1
        assert absolute_row["position_cm1"] == absolute_row["mean"]
        assert relative_row["baseline_cm1"] == pytest.approx(baseline)
        assert relative_row["shift_cm1"] == pytest.approx(absolute_row["mean"] - baseline, abs=1e-10)
        assert relative_row["sd"] == absolute_row["sd"]
        assert relative_row["count"] == absolute_row["count"] == 3
        if relative_row["potential_v"] == 0:
            assert relative_row["shift_cm1"] == 0.0
    assert absolute_fig.axes[0].get_ylim()[0] > 2200
    assert relative_fig.axes[0].get_ylim()[0] < 0 < relative_fig.axes[0].get_ylim()[1]
    for absolute_fit, relative_fit in zip(
        [row for row in absolute if row["kind"] == "response_fit"],
        [row for row in relative if row["kind"] == "response_fit"], strict=True,
    ):
        assert absolute_fit["mean_fit"] == relative_fit["mean_fit"]
        assert absolute_fit["baseline_cm1"] is None
    assert _overview_snapshot(results) == before
