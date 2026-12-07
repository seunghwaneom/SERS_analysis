"""Shape displays preserve intensity differences over the full potential range."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.comparison_plotting import build_dataset_comparison_panel
from sers_core.plotting import spot_mean_voltage_view
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw, response_fixture


def normalization_fixture():
    comparison, results = response_fixture([[-0.2, 0, 0.1], [-0.4, 0, 0.4]])
    profile = np.array([0, 0.5, 1, 0.5, 0], dtype=float)
    for index, result in enumerate(results.values()):
        region = result.region_results[0]
        potentials = sorted({fit.voltage for fit in region.fits})
        amplitudes = dict(zip(potentials, (1, 2, 4) if index == 0 else (30, 40, 50), strict=True))
        region.fits = tuple(replace(
            fit, x_roi=np.arange(5, dtype=float) + 2220,
            y_roi=amplitudes[fit.voltage] * (1 + 0.3 * "ABC".index(fit.spot_letter)) * profile,
            fitted_y=amplitudes[fit.voltage] * 0.8 * profile,
        ) for fit in region.fits)
    return comparison, results


@pytest.mark.parametrize("panel", ["spectrum", "shape_map", "shape_stacking"])
def test_full_potential_scale_preserves_amplitude_ratios_and_fitted_residuals(panel):
    comparison, results = normalization_fixture()
    before = _overview_snapshot(results)
    choices = _selected_overview(comparison, results)
    if panel == "spectrum":
        figure, rows = build_dataset_comparison_panel(
            comparison, results, panel, width_in=11, height_in=4.5, **choices)
    else:
        figure, rows = draw(panel, comparison, results)
    try:
        for index, (cohort, result) in enumerate(results.items()):
            source = spot_mean_voltage_view(result, "region")["rows"]
            values = [r[key] for r in source for key in ("mean_observed", "mean_fitted")]
            low, high = min(y.min() for y in values), max(y.max() for y in values)
            own = [r for r in rows if r["cohort"] == cohort and r["kind"] in
                   ("observed", "fitted", "spread_not_se")]
            assert own
            assert {(r["minimum"], r["maximum"], r["scale"]) for r in own} == {(low, high, 1 / (high-low))}
            observed = [r for r in own if r["kind"] == "observed"]
            np.testing.assert_allclose([max(r["y"]) for r in observed],
                                       [0.25, 0.5, 1] if index == 0 else [0.6, 0.8, 1])
            for row in own:
                original = next(r for r in source if r["voltage"] == row["potential_v"])
                np.testing.assert_array_equal(row["x"], original["x"])
                key = "mean_fitted" if row["kind"] == "fitted" else "mean_observed"
                np.testing.assert_allclose(row["y"], (original[key] - low) / (high-low))
                if row["kind"] == "spread_not_se":
                    np.testing.assert_allclose(row["sd"], original["spot_sd"] / (high-low))
                    np.testing.assert_allclose(row["lower"], np.asarray(row["y"]) - row["sd"])
                    np.testing.assert_allclose(row["upper"], np.asarray(row["y"]) + row["sd"])
            fitted = [r for r in own if r["kind"] == "fitted"]
            if fitted:
                np.testing.assert_allclose([max(r["y"]) for r in fitted],
                                           np.array([max(r["y"]) for r in observed]) * 0.8 / 1.3)
        assert _overview_snapshot(results) == before
    finally:
        figure.clear()


def test_constant_potential_remains_visible_when_full_range_varies():
    comparison, results = normalization_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(fit, y_roi=np.ones(5), fitted_y=np.ones(5))
                        if fit.voltage == 0 else fit for fit in region.fits)
    figure, rows = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=11, height_in=4.5,
        **_selected_overview(comparison, results))
    try:
        curves = [r for r in rows if r["cohort"] == "dataset-0" and r.get("potential_v") == 0
                  and r["kind"] in ("observed", "fitted")]
        assert len(curves) == 2
        assert all(np.ptp(r["y"]) == 0 and 0 < r["y"][0] < 1 for r in curves)
    finally:
        figure.clear()


def test_invalid_curve_cannot_contaminate_full_range_bounds(monkeypatch):
    comparison, results = normalization_fixture()
    original_view = spot_mean_voltage_view(results["dataset-0"], "region")
    source = original_view["rows"][0]
    invalid = {**source, "voltage": -0.9, "x": np.array([np.nan] * 5),
               "mean_observed": np.full(5, 1e20), "mean_fitted": np.full(5, 1e20)}
    view = {**original_view, "rows": [invalid, *original_view["rows"]]}
    monkeypatch.setattr("sers_core.plotting.spot_mean_voltage_view", lambda *args: view)
    figure, rows = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=11, height_in=4.5,
        visible_cohort_ids=("dataset-0",),
        **_selected_overview(comparison, results))
    try:
        unavailable = [r for r in rows if r["kind"] == "unavailable"]
        assert len(unavailable) == 2
        assert {r["reason"] for r in unavailable} == {"empty_or_nonfinite_shape"}
        observed = [r for r in rows if r["kind"] == "observed"]
        np.testing.assert_allclose([max(r["y"]) for r in observed], [0.25, 0.5, 1])
    finally:
        figure.clear()
