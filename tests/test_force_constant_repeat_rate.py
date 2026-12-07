"""Repeat SD, independent own-zero rates, coverage and dimensionless invariants."""
from dataclasses import replace

import numpy as np
import pytest

from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import draw, response_fixture
from test_multicohort_summary import _fit, _region


RATE = "relative_force_constant_rate"
KAPPA = "relative_force_constant"


def repeat_fixture():
    comparison, results = response_fixture()
    fits = []
    for index, (zero, slope) in enumerate(((2200., 2.), (2210., 5.), (2220., 8.)), 1):
        folder = f"SPOT A{index}"
        for voltage in (-.6, -.2, 0., .1):
            fit = _fit(f"measured/{folder}/{voltage}V.asc", voltage, spot_folder=folder)
            fits.append(replace(fit, spot_letter="A", components=(
                replace(fit.components[0], center_cm1=zero+slope*voltage),)))
    results["dataset-0"] = replace(results["dataset-0"], region_results=(_region(fits),))
    return comparison, results


def rows_for(panel, comparison, results, **kwargs):
    fig, ledger = draw(panel, comparison, results, visible_cohort_ids=("dataset-0",), **kwargs)
    return fig, [row for row in ledger if row["kind"] == panel], ledger


def test_single_spot_repeat_sd_and_own_repeat_zero_rates_are_not_spatial_sd():
    comparison, results = repeat_fixture()
    before = _overview_snapshot(results)
    fig, rows, _ = rows_for(KAPPA, comparison, results)
    for row in rows:
        v = row["potential_v"]
        samples = [((zero+slope*v)/2210)**2 for zero, slope in ((2200, 2), (2210, 5), (2220, 8))]
        assert row["kappa"] == pytest.approx(((2210+5*v)/2210)**2)
        assert row["kappa_sd"] == pytest.approx(np.std(samples, ddof=1))
        assert row["spot_count"] == 1 and row["sample_count"] == 3
        assert row["sd_basis"] == "repeat_sweep"
        assert row["sd_reference"] == "fixed_dataset_peak_0V"
    assert len(fig.axes[0].containers) == 4
    rate_fig, rate_rows, _ = rows_for(RATE, comparison, results)
    rate, = rate_rows
    assert rate["mean_fit"]["slope_cm1_per_v"] == pytest.approx(5)
    assert rate["rate_per_v"] == pytest.approx(10/2210)
    assert rate["rate_percent_per_v"] == pytest.approx(1000/2210)
    assert rate["rate_sd_per_v"] == pytest.approx(np.std([4/2200, 10/2210, 16/2220], ddof=1))
    assert rate["sd_basis"] == "repeat_sweep" and rate["sample_count"] == 3
    assert len(rate_fig.axes[0].containers) == 1
    assert _overview_snapshot(results) == before


def test_repeat_samples_average_sources_and_never_count_duplicates_as_repeats():
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    a = next(fit for fit in region.fits if fit.spot_folder == "SPOT A1" and fit.voltage == -.2)
    extra = replace(a, filepath="measured/SPOT A1/extra.asc",
                    components=(replace(a.components[0], center_cm1=a.components[0].center_cm1+2),))
    region.fits += (extra, extra)
    _, rows, _ = rows_for(KAPPA, comparison, results)
    row = next(row for row in rows if row["potential_v"] == -.2)
    assert row["sample_count"] == 3
    assert row["kappa_sd"] == pytest.approx(np.std([(2200-.4+1)**2/2210**2,
                                                   (2210-1)**2/2210**2, (2220-1.6)**2/2210**2], ddof=1))


@pytest.mark.parametrize("case", ["missing_zero", "near_zero", "ocv_zero", "failed_zero", "one_potential", "one_repeat", "missing_identity"])
def test_missing_repeat_evidence_never_creates_zero_sd(case):
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    if case == "one_repeat":
        region.fits = tuple(f for f in region.fits if f.spot_folder == "SPOT A1")
    elif case == "one_potential":
        region.fits = tuple(f for f in region.fits if f.spot_folder == "SPOT A1" or f.voltage == 0)
    else:
        for f in region.fits:
            if f.spot_folder == "SPOT A1":
                continue
            if case == "missing_identity":
                f.spot_folder = ""
            elif f.voltage == 0:
                if case in ("missing_zero", "near_zero"):
                    f.voltage = 1e-12 if case == "near_zero" else -.5
                elif case == "ocv_zero":
                    f.is_voltage_applied = False
                elif case == "failed_zero":
                    f.success = False
    _, rows, _ = rows_for(RATE, comparison, results)
    row, = rows
    assert row["sample_count"] == 1 and row["rate_sd_per_v"] is None
    assert row["sd_unavailable"]


def test_spatial_basis_is_fixed_and_all_samples_use_their_own_measured_range():
    comparison, results = response_fixture([[-.7, -.3, 0, .2], [-.1, 0, .1]])
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(f for f in region.fits if not (f.voltage == -.7 and f.spot_letter != "A"))
    _, rows, _ = rows_for(KAPPA, comparison, results)
    low = next(r for r in rows if r["potential_v"] == -.7)
    assert low["sd_basis"] == "spatial_spot" and low["kappa_sd"] is None
    _, ledger = draw(RATE, comparison, results)
    rates = [r for r in ledger if r["kind"] == RATE]
    assert [r["potentials_v"] for r in rates] == [[-.7, -.3, 0, .2], [-.1, 0, .1]]
    assert rates[0]["scope"] == "full" and rates[0]["sd_basis"] == "spatial_spot"
    assert rates[0]["sample_rates"][0]["potentials_v"] == [-.7, -.3, 0, .2]
    assert rates[0]["sample_rates"][1]["potentials_v"] == [-.3, 0, .2]
    assert rates[0]["rate_sd_per_v"] == pytest.approx(np.std([6/2240, 8/2240.1, 10/2240.2], ddof=1))


def test_rate_sign_constant_correction_invariance_and_display_toggle():
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    for f in region.fits:
        f.components = (replace(f.components[0], center_cm1=4420-f.components[0].center_cm1),)
    fig, rows, ledger = rows_for(RATE, comparison, results)
    assert rows[0]["rate_per_v"] < 0
    detailed, _, other = rows_for(RATE, comparison, results, show_spots=True)
    assert ledger == other
    assert fig.axes[0].get_xlim() == detailed.axes[0].get_xlim()
    for f in region.fits:
        f.components = (replace(f.components[0], center_cm1=f.components[0].center_cm1*.95831),)
    _, scaled, _ = rows_for(RATE, comparison, results)
    for field in ("rate_per_v", "rate_sd_per_v"):
        assert scaled[0][field] == pytest.approx(rows[0][field], abs=1e-14)


@pytest.mark.parametrize("case", ["missing_zero", "nonpositive_zero", "single_potential", "unpaired"])
def test_unavailable_rate_withholds_only_affected_series(case):
    comparison, results = response_fixture()
    region = results["dataset-0"].region_results[0]
    kwargs = {}
    if case == "missing_zero":
        region.fits = tuple(f for f in region.fits if f.voltage != 0)
    elif case == "nonpositive_zero":
        for f in region.fits:
            if f.voltage == 0:
                f.components = (replace(f.components[0], center_cm1=0.),)
    elif case == "single_potential":
        region.fits = tuple(f for f in region.fits if f.voltage == 0)
    else:
        from test_comparison_plotting import _selected_overview
        kwargs = _selected_overview(comparison, results)
        kwargs["selected_peaks"]["dataset-0"] = None
    _, ledger = draw(RATE, comparison, results, **kwargs)
    assert {r["cohort"] for r in ledger if r["kind"] == RATE} == {"dataset-1"}
    assert any(r["kind"] == "unavailable" and r["cohort"] == "dataset-0" for r in ledger)
