"""Fitted-only Shape matches Ag maxima to same-potential normalized Au maxima."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.comparison_plotting import build_dataset_comparison_panel
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw
from test_comparison_shape_normalization import normalization_fixture
from test_multicohort_summary import comparison_fixture


@pytest.mark.parametrize("width", [3.75, 11])
@pytest.mark.parametrize("offset", [0, 7])
def test_fitted_only_matches_ag_to_au_and_preserves_native_shape(width, offset):
    comparison, results = normalization_fixture()
    for result in results.values():
        region = result.region_results[0]
        region.fits = tuple(replace(fit, y_roi=fit.y_roi + offset, fitted_y=fit.fitted_y + offset)
                            for fit in region.fits)
    before = _overview_snapshot(results)
    full, original = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=width, height_in=4.5,
        **_selected_overview(comparison, results))
    fig, rows = draw("shape_fitted", comparison, results, width_in=width)
    try:
        expected = [r for r in original if r["kind"] == "fitted"]
        assert len(rows) == len(expected) == 6
        for actual, source in zip(rows, expected, strict=True):
            assert actual["kind"] == "fitted"
            assert actual["panel"] == "shape_fitted"
            for key in ("x", "minimum", "maximum", "potential_v", "color"):
                assert actual[key] == source[key]
            target = next((row for row in expected if row["metal"] == "Au"
                           and row["potential_v"] == source["potential_v"]), None)
            factor = (max(target["y"]) / max(source["y"])
                      if source["metal"] == "Ag" and target is not None else 1.0)
            np.testing.assert_allclose(actual["y"], np.asarray(source["y"]) * factor)
            assert actual["scale"] == pytest.approx(source["scale"] * factor)
            if actual["metal"] == "Ag":
                assert actual["au_height_match"]["factor"] == pytest.approx(factor)
                assert actual["au_height_match"]["status"] == ("matched" if target else "unchanged")
                if target:
                    assert max(actual["y"]) == pytest.approx(max(target["y"]))
        axes = [ax for ax in fig.axes if ax.get_label() == "shape_fitted"]
        assert len(axes) == 2
        for ax in axes:
            own = [row for row in rows if row["cohort"] == ax.get_gid()]
            assert len(ax.lines) == len(own) == 3
            assert not ax.collections
            assert ax.get_legend().texts[0].get_text() == "Fitted"
            for line, row in zip(ax.lines, own, strict=True):
                np.testing.assert_array_equal(line.get_xdata(), row["x"])
                np.testing.assert_array_equal(line.get_ydata(), row["y"])
        assert _overview_snapshot(results) == before
    finally:
        full.clear()
        fig.clear()


def test_fitted_only_keeps_missing_curve_unavailable_and_other_dataset_visible():
    comparison, results = normalization_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(fit, fitted_y=np.full_like(fit.fitted_y, np.nan)) for fit in region.fits)
    fig, rows = draw("shape_fitted", comparison, results)
    try:
        missing = [r for r in rows if r["cohort"] == "dataset-0"]
        assert missing and all(r["kind"] == "unavailable" for r in missing)
        assert not fig.axes[0].lines
        assert fig.axes[1].lines
        assert all(r["kind"] == "fitted" for r in rows if r["cohort"] == "dataset-1")
    finally:
        fig.clear()


@pytest.mark.parametrize("scenario,reason", [
    ("hidden", "missing_Au_dataset"),
    ("different_molecule", "missing_Au_dataset"),
    ("ambiguous", "ambiguous_Au_datasets"),
    ("unpaired", "unselected_Au_region"),
    ("unresolved", "unresolved_Au_dataset"),
    ("invalid_fit", "unavailable_Au_shape"),
    ("constant", "constant_Au_shape"),
    ("nearby_voltage", "missing_Au_fitted_potential"),
])
def test_fitted_only_retains_own_scale_without_valid_exact_au_match(scenario, reason):
    comparison, results = normalization_fixture()
    original_fig, original = draw("shape_fitted", comparison, results, visible_cohort_ids=("dataset-0",))
    original_fig.clear()
    kwargs = {}
    entries = comparison.request.cohorts
    if scenario == "hidden":
        kwargs["visible_cohort_ids"] = ("dataset-0",)
    elif scenario == "different_molecule":
        comparison = replace(comparison, request=replace(comparison.request, cohorts=(
            entries[0], replace(entries[1], molecule="other"))))
    elif scenario == "ambiguous":
        _, second_au = comparison_fixture("second-au")
        comparison = replace(comparison, request=replace(comparison.request, cohorts=(
            *entries, second_au)))
    elif scenario == "unpaired":
        choices = _selected_overview(comparison, results)["selected_peaks"]
        kwargs["selected_peaks"] = {**choices, "dataset-1": None}
    elif scenario == "unresolved":
        comparison = replace(comparison, statuses=tuple(
            replace(status, state="failed", reasons=("test_failure",)) if status.item_id == "dataset-1" else status
            for status in comparison.statuses))
    else:
        region = results["dataset-1"].region_results[0]
        if scenario == "invalid_fit":
            # The existing within-SPOT scale rejects a SPOT whose fitted maxima
            # include NaN, so every potential is unavailable in this fixture.
            region.fits = tuple(replace(fit, fitted_y=np.full(5, np.nan)) if fit.voltage == 0 else fit
                                for fit in region.fits)
        elif scenario == "constant":
            region.fits = tuple(replace(fit, y_roi=np.ones(5), fitted_y=np.ones(5)) for fit in region.fits)
        else:
            region.fits = tuple(replace(fit, voltage=1e-8) if fit.voltage == 0 else fit for fit in region.fits)
    before = _overview_snapshot(results)
    fig, rows = draw("shape_fitted", comparison, results, **kwargs)
    try:
        own = [row for row in rows if row["cohort"] == "dataset-0"]
        assert len(own) == 3
        for row, source in zip(own, original, strict=True):
            assert row["y"] == source["y"]
            assert row["au_height_match"]["reason"] == reason
            assert row["au_height_match"]["status"] == "unchanged"
        assert _overview_snapshot(results) == before
    finally:
        fig.clear()


def test_matching_is_independent_of_dataset_order():
    comparison, results = normalization_fixture()
    fig, original = draw("shape_fitted", comparison, results)
    reverse, rows = draw("shape_fitted", comparison, results, reverse_datasets=True)
    try:
        sort_key = lambda row: (row["cohort"], row["potential_v"])
        assert sorted(rows, key=sort_key) == sorted(original, key=sort_key)
    finally:
        fig.clear()
        reverse.clear()


def test_zero_ag_peak_keeps_own_scale_without_dividing_by_zero():
    comparison, results = normalization_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(fit, fitted_y=np.zeros(5)) if fit.voltage == 0 else fit
                        for fit in region.fits)
    fig, rows = draw("shape_fitted", comparison, results)
    try:
        row = next(row for row in rows if row["metal"] == "Ag" and row["potential_v"] == 0)
        assert row["y"] == [0] * 5
        assert row["au_height_match"]["reason"] == "nonpositive_Ag_fitted_peak"
        assert row["au_height_match"]["factor"] == 1
    finally:
        fig.clear()
