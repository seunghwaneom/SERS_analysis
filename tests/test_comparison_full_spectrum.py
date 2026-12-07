"""Full spectra use stored observations and explicit repeat/SPOT/potential weights."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core import comparison_response_plotting as plotting
from sers_core.comparison_response_plotting import build_comparison_response_panel
from sers_core.types import BaselineSpec, SpectralRecord, freeze_json_mapping
from test_comparison_plotting import _overview_fixture, _overview_snapshot


def full_spectrum_fixture():
    saved, results = _overview_fixture(2)
    x = np.array([1400., 1600., 2000., 2230., 2400.])
    shape = np.array([0., 1., 0.3, 0.5, 0.])
    for index, result in enumerate(results.values()):
        # Exact endpoint correction makes unequal-weight assertions independent
        # of iterative baseline solver convergence on the five-point fixture.
        profile = result.plan.acquisition_profile
        spec = BaselineSpec("endpoint", freeze_json_mapping({}), 0., "project_endpoint", "project-endpoint/v1",
                            "uniform_baseline_interpolation")
        result.plan = replace(result.plan, acquisition_profile=replace(
            profile, discovery=replace(profile.discovery, baseline=spec)))
        records = []
        for voltage, spot, factors in [(-0.1, "A", [1, 3]), (-0.1, "B", [6]),
                                       (0.0, "A", [10]), (0.0, "B", [14, 16, 18])]:
            for repeat, factor in enumerate(factors):
                records.append(SpectralRecord(
                    filepath=f"/spectra/{index}/SPOT{spot}{repeat+1}/{voltage}.asc", datetime=None,
                    voltage=voltage, suffix=repeat, spot_folder=f"SPOT{spot}{repeat+1}", spot_letter=spot,
                    wavenumbers=x.copy(), intensities=shape * factor * (index + 1),
                    metadata={"is_voltage_applied": True, "voltage_kind": "applied"},
                ))
        records.append(replace(records[0], filepath=f"/spectra/{index}/ocv.asc", voltage=0.,
                               intensities=shape * 10000,
                               metadata={"is_voltage_applied": False, "voltage_kind": "ocv"}))
        result.records = tuple(records)
        result.raw_records = tuple(records)
    return saved, results


@pytest.mark.parametrize("width", [3.75, 11.0])
def test_full_range_means_weight_repeats_spots_and_potentials_without_mutation(width):
    saved, results = full_spectrum_fixture()
    before = _overview_snapshot((saved, results))
    figures = []
    ledgers = []
    for panel in ("shape_full", "shape_full_mean"):
        fig, ledger = build_comparison_response_panel(saved, results, panel, width_in=width)
        FigureCanvasAgg(fig).draw()
        figures.append(fig)
        ledgers.append(ledger)
        assert len(fig.axes) == 2
        assert all(ax.get_xlim() == (1400., 2400.) for ax in fig.axes)
    voltage_rows = [r for r in ledgers[0] if r["kind"] == "full_spectrum_potential"]
    mean_rows = [r for r in ledgers[1] if r["kind"] == "full_spectrum_mean"]
    shape = np.array([0., 1., 0.3, 0.5, 0.])
    for index, row in enumerate(mean_rows):
        cohort_rows = [v for v in voltage_rows if v["cohort"] == row["cohort"]]
        # A repeat mean = 2, B = 6 -> 4; A = 10, B repeat mean = 16 -> 13.
        np.testing.assert_allclose(cohort_rows[0]["mean_intensity"], shape * 4 * (index + 1))
        np.testing.assert_allclose(cohort_rows[1]["mean_intensity"], shape * 13 * (index + 1))
        np.testing.assert_allclose(row["mean_intensity"], shape * 8.5 * (index + 1))
        np.testing.assert_allclose(row["y"], np.mean([v["y"] for v in cohort_rows], axis=0))
        assert row["x"] == [1400., 1600., 2000., 2230., 2400.]
        assert [r["record_count"] for r in row["coverage"]] == [3, 4]
        assert [r["spot_count"] for r in row["coverage"]] == [2, 2]
    assert mean_rows[0]["colour"] != mean_rows[1]["colour"]
    sources = [r for r in ledgers[1] if r["kind"] == "full_spectrum_source"]
    assert all(len(r["excluded"]) == 1 and r["excluded"][0]["reason"] == "ocv" for r in sources)
    assert _overview_snapshot((saved, results)) == before
    for fig in figures:
        fig.clear()


@pytest.mark.parametrize("problem", ["grid", "missing", "constant", "nonfinite", "missing_spot", "no_applied"])
def test_unavailable_full_data_never_falls_back_to_region_fragments(problem):
    saved, results = full_spectrum_fixture()
    result = results["dataset-0"]
    records = list(result.records)
    if problem == "grid":
        records[0] = replace(records[0], wavenumbers=records[0].wavenumbers + 0.01)
    elif problem == "missing":
        records = []
    elif problem == "constant":
        records = [replace(r, intensities=np.ones(5)) for r in records]
    elif problem == "nonfinite":
        records[0] = replace(records[0], intensities=np.array([0., 1., np.nan, 0., 0.]))
    elif problem == "missing_spot":
        records[0] = replace(records[0], spot_letter="", spot_folder="")
    else:
        records = records[-1:]
    result.records = tuple(records)
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean")
    assert any(r["kind"] == "unavailable" and r["cohort"] == "dataset-0" for r in ledger)
    means = [r for r in ledger if r["kind"] == "full_spectrum_mean"]
    assert [r["cohort"] for r in means] == ["dataset-1"]
    assert not fig.axes[0].lines
    fig.clear()


def test_order_visibility_and_different_dataset_grids_are_preserved():
    saved, results = full_spectrum_fixture()
    result = results["dataset-1"]
    result.records = tuple(replace(r, wavenumbers=r.wavenumbers + 10) for r in result.records)
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean",
                                                 cohort_order=("dataset-1", "dataset-0"))
    means = [r for r in ledger if r["kind"] == "full_spectrum_mean"]
    assert [r["cohort"] for r in means] == ["dataset-1", "dataset-0"]
    assert means[0]["x"][0] == 1410 and means[1]["x"][0] == 1400
    assert all(ax.get_xlim() == (1400., 2410.) for ax in fig.axes)
    fig.clear()
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean",
                                                 visible_cohort_ids=("dataset-0",))
    assert len(fig.axes) == 1
    assert {r["cohort"] for r in ledger} == {"dataset-0"}
    fig.clear()


def test_partial_spot_coverage_is_counted_at_each_potential():
    saved, results = full_spectrum_fixture()
    result = results["dataset-0"]
    result.records = tuple(r for r in result.records if not (r.spot_letter == "B" and r.voltage == 0.))
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean")
    mean = next(r for r in ledger if r["kind"] == "full_spectrum_mean" and r["cohort"] == "dataset-0")
    assert [r["spot_count"] for r in mean["coverage"]] == [2, 1]
    np.testing.assert_allclose(mean["mean_intensity"], np.array([0., 1., .3, .5, 0.]) * 7)
    fig.clear()


def test_background_removed_per_record_before_weighted_mean(monkeypatch):
    saved, results = full_spectrum_fixture()
    calls = []
    original = plotting.estimate_baseline

    def estimate(x, y, spec):
        calls.append((x.copy(), y.copy(), spec))
        return original(x, y, spec)

    monkeypatch.setattr(plotting, "estimate_baseline", estimate)
    x = np.linspace(1400., 2400., 5)
    for result in results.values():
        result.records = tuple(replace(r, wavenumbers=x.copy(),
            intensities=r.intensities + 50 * (i + 1) + .02 * (x - x[0]))
            for i, r in enumerate(result.records))
    before = _overview_snapshot((saved, results))
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean")
    assert len(calls) == 14  # Each applied record; OCV never corrected or averaged.
    means = [r for r in ledger if r["kind"] == "full_spectrum_mean"]
    for index, row in enumerate(means):
        np.testing.assert_allclose(row["mean_intensity"],
                                   np.array([0., 1., .3, .5, 0.]) * 8.5 * (index + 1), atol=1e-12)
    sources = [r for r in ledger if r["kind"] == "full_spectrum_source"]
    assert all(r["background"]["spec"]["method"] == "endpoint" for r in sources)
    assert all(r["background"]["display_only"] for r in sources)
    assert all(len(s["background"]["baseline_sha256"]) == 64 for r in sources for s in r["sources"])
    assert _overview_snapshot((saved, results)) == before
    fig.clear()


@pytest.mark.parametrize("failure", ["not_converged", "provider_error", "missing_settings"])
def test_background_failure_never_silently_looks_successful(monkeypatch, failure):
    saved, results = full_spectrum_fixture()
    original = plotting.estimate_baseline

    def estimate(x, y, spec):
        if failure == "provider_error":
            raise RuntimeError("Baseline provider unavailable")
        return replace(original(x, y, spec), converged=False, termination="iteration_limit")

    monkeypatch.setattr(plotting, "estimate_baseline", estimate)
    if failure == "missing_settings":
        for result in results.values():
            result.plan = None
    fig, ledger = build_comparison_response_panel(saved, results, "shape_full_mean")
    if failure == "not_converged":
        sources = [r for r in ledger if r["kind"] == "full_spectrum_source"]
        assert all(r["background"]["convergence_warnings"] == 7 for r in sources)
        assert any("WARN" in text.get_text() for text in fig.texts)
        assert len([r for r in ledger if r["kind"] == "full_spectrum_mean"]) == 2
    else:
        assert len([r for r in ledger if r["kind"] == "unavailable"]) == 2
        assert all(not ax.lines for ax in fig.axes)
    fig.clear()
