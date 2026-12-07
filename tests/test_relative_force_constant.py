"""Relative effective mode stiffness uses the stored mean's own exact-zero ratio."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.collections import PathCollection

from test_comparison_multipeak import multi_choices, multipeak_fixture
from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import draw, response_fixture


PANEL = "relative_force_constant"


def test_square_of_repeat_first_mean_ratio_with_independent_peak_baselines():
    comparison, results = response_fixture()
    for fit in results["dataset-1"].region_results[0].fits:
        fit.components = (replace(fit.components[0], center_cm1=fit.components[0].center_cm1 + 100),)
    before = _overview_snapshot(results)
    figure, ledger = draw(PANEL, comparison, results)
    rows = [row for row in ledger if row["kind"] == PANEL]
    assert len(rows) == 11
    for row in rows:
        slope, zero = (4, 2240.1) if row["cohort"] == "dataset-0" else (5, 2340.1)
        assert row["baseline_cm1"] == pytest.approx(zero)
        assert row["position_cm1"] == pytest.approx(zero + slope*row["potential_v"])
        assert row["kappa"] == pytest.approx(((zero + slope*row["potential_v"])/zero)**2, abs=1e-14)
        assert row["spot_count"] == 3
        assert row["kappa_uncertainty"] is None
        assert row["baseline"]["repeat_counts"]["A"] == 2
        if row["potential_v"] == 0:
            assert row["kappa"] == 1.0
        else:
            assert (row["kappa"] > 1) == (row["potential_v"] > 0)
    assert len(figure.axes) == 1
    assert len(figure.axes[0].containers) == len(rows)
    for row in rows:
        zero = row["baseline_cm1"]
        offset = 100 if row["cohort"] == "dataset-1" else 0
        index = int(row["cohort"][-1])
        values = [((2240+offset+spot*.1+(3+spot+index)*row["potential_v"])/zero)**2 for spot in range(3)]
        assert row["kappa_sd"] == pytest.approx(np.std(values, ddof=1))
        assert row["sd_basis"] == "spatial_spot" and row["sample_count"] == 3
    assert not any(row["kind"] == "response_fit" for row in ledger)
    assert _overview_snapshot(results) == before


def test_large_change_uses_exact_square_not_linear_approximation_or_mean_of_squares():
    comparison, results = response_fixture([[0, 1], [0, 1]])
    for result in results.values():
        for fit in result.region_results[0].fits:
            spot_index = "ABC".index(fit.spot_letter)
            fit.components = (replace(fit.components[0], center_cm1=(100 + 10*spot_index)*(1+fit.voltage)),)
    _, ledger = draw(PANEL, comparison, results)
    rows = [row for row in ledger if row["kind"] == PANEL]
    assert [row["kappa"] for row in rows] == [1.0, 4.0, 1.0, 4.0]
    assert all(row["baseline_cm1"] == 110 for row in rows)


@pytest.mark.parametrize("case", ["missing", "near_zero", "ocv_only", "failed_zero", "zero", "negative"])
def test_invalid_baseline_withholds_only_affected_dataset(case):
    comparison, results = response_fixture()
    region = results["dataset-0"].region_results[0]
    if case == "missing":
        region.fits = tuple(fit for fit in region.fits if fit.voltage != 0)
    for fit in region.fits:
        if fit.voltage == 0:
            if case == "near_zero":
                fit.voltage = 1e-12
            elif case == "ocv_only":
                fit.is_voltage_applied = False
            elif case == "failed_zero":
                fit.success = False
            elif case in ("zero", "negative"):
                fit.components = (replace(fit.components[0], center_cm1=0 if case == "zero" else -10),)
    before = _overview_snapshot(results)
    _, ledger = draw(PANEL, comparison, results)
    assert {row["cohort"] for row in ledger if row["kind"] == PANEL} == {"dataset-1"}
    assert any(row["kind"] == "unavailable" and row["cohort"] == "dataset-0" for row in ledger)
    assert _overview_snapshot(results) == before


def test_single_spot_single_potential_and_unknown_metal_are_supported():
    comparison, results = response_fixture([[0], [0]])
    entry = comparison.request.cohorts[0]
    comparison = replace(comparison, request=replace(comparison.request, cohorts=(
        replace(entry, metal_folder_label=None), comparison.request.cohorts[1])))
    result = results[entry.cohort_id]
    result.region_results[0].fits = tuple(fit for fit in result.region_results[0].fits if fit.spot_letter == "A")
    figure, ledger = draw(PANEL, comparison, results, visible_cohort_ids=(entry.cohort_id,))
    row, = [row for row in ledger if row["kind"] == PANEL]
    assert row["spot_count"] == 1 and row["position_sd_cm1"] is None
    assert row["kappa"] == 1 and row["kappa_uncertainty"] is None
    assert figure.axes[0].get_ylim()[0] < 1 < figure.axes[0].get_ylim()[1]
    assert not any(row["kind"] == "unavailable" for row in ledger)


def test_each_selected_mode_has_its_own_unity_reference():
    comparison, results = multipeak_fixture()
    _, ledger = draw(PANEL, comparison, results, **multi_choices(comparison, results))
    zeros = [row for row in ledger if row["kind"] == PANEL and row["potential_v"] == 0]
    assert len(zeros) == 6
    for row in zeros:
        slot = int(row["selected_peak"][2].split("-")[-1])
        assert row["baseline_cm1"] == pytest.approx(2240.1+slot*10)
        assert row["kappa"] == 1.0


def test_spot_toggle_preserves_means_ledger_and_axes_on_full_measured_range():
    comparison, results = response_fixture([[-0.2, 0, 0.1], [-0.6, 0, 0.4]])
    plain, ledger = draw(PANEL, comparison, results, visible_cohort_ids=("dataset-0",))
    details, other = draw(PANEL, comparison, results, visible_cohort_ids=("dataset-0",), show_spots=True)
    assert ledger == other
    assert plain.axes[0].get_xlim() == details.axes[0].get_xlim() == pytest.approx((-0.65, 0.45))
    assert plain.axes[0].get_ylim() == details.axes[0].get_ylim()
    dots = [artist for artist in details.axes[0].collections if isinstance(artist, PathCollection)]
    assert len(dots) == 3
    for dot in dots:
        np.testing.assert_array_equal(dot.get_offsets()[:, 0], [-0.2, 0, 0.1])
    _, empty = draw(PANEL, comparison, results, visible_cohort_ids=())
    assert empty == []
