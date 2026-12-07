"""Explicit peak selection across Regions preserves independent stored evidence."""

from dataclasses import replace

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from sers_core.comparison_plotting import (
    build_dataset_comparison_figure, build_dataset_comparison_panel, comparison_peak_options,
)
from sers_core.comparison_response_plotting import RESPONSE_PANELS, build_comparison_response_panel
from test_comparison_plotting import _overview_fixture, _overview_snapshot, _selected_overview
from test_comparison_response_plotting import response_fixture
from test_multicohort_summary import _region


def multipeak_fixture():
    stored, results = response_fixture()
    for result in results.values():
        regions = []
        for region_index in range(2):
            region_id = f"region-{region_index}"
            fits = [replace(
                fit, region_id=region_id,
                components=tuple(replace(
                    fit.components[0], candidate_id=f"candidate-{slot}", component_id=f"component-{slot}",
                    center_cm1=(fit.components[0].center_cm1 + slot * (10 + 2 * fit.voltage)
                                + region_index * (100 + 3 * fit.voltage)),
                ) for slot in range(3)),
            ) for fit in result.region_results[0].fits]
            region = _region([], count=3)
            regions.append(replace(
                region, fits=tuple(fits), region=replace(region.region, region_id=region_id),
                recommendation=replace(region.recommendation, region_id=region_id),
                final_decision=replace(region.final_decision, region_id=region_id,
                                       peak_names=("CN", "CN", "Ring")),
            ))
        result.region_results = tuple(regions)
    return stored, results


def multi_choices(stored, results):
    choices = _selected_overview(stored, results)
    choices["selected_peaks"] = {
        cohort: tuple(key for key, _ in options if key[0] == options[0][0][0])
        for cohort, options in comparison_peak_options(stored, results).items()
    }
    return choices


@pytest.mark.parametrize("panel", ["position", "shift", *RESPONSE_PANELS])
@pytest.mark.parametrize("cross_region", [False, True])
def test_each_peak_keeps_its_values_counts_and_identity(panel, cross_region):
    stored, results = multipeak_fixture()
    before = _overview_snapshot(results)
    choices = multi_choices(stored, results)
    if cross_region:
        choices["selected_peaks"] = {
            cohort: (options[0][0], options[3][0], options[4][0])
            for cohort, options in comparison_peak_options(stored, results).items()
        }
    if panel in ("position", "shift"):
        fig, ledger = build_dataset_comparison_panel(stored, results, panel, width_in=11, height_in=4, **choices)
        for cohort, peaks in choices["selected_peaks"].items():
            rows = [row for row in ledger if row["cohort"] == cohort]
            assert {(r["region"], r["candidate_id"], r["component_id"]) for r in rows} == set(peaks)
            markers = {(r["region"], r["component_id"]): r["marker"] for r in rows}
            assert len(set(markers.values())) == 3
            if panel == "shift":
                assert all(row["spot_count"] == 3 for row in rows if row["kind"] == "mean")
    else:
        fig, ledger = build_comparison_response_panel(stored, results, panel, **choices)
        if panel.startswith("shape"):
            single = _selected_overview(stored, results)
            baseline_fig, baseline = build_comparison_response_panel(stored, results, panel, **single)
            baseline_fig.clear()
            if cross_region:
                expected_facets = 2 if panel == "shape_stacking" else 4
                assert len([ax for ax in fig.axes if ax.get_label() == panel]) == expected_facets
                assert {(r["cohort"], r["region"]) for r in ledger} == {
                    (cohort, region) for cohort in results for region in ("region-0", "region-1")
                }
                assert len(ledger) == 2 * len(baseline)
                if panel == "shape_fitted":
                    matches = [r["au_height_match"] for r in ledger if r["metal"] == "Ag"]
                    assert all(m["status"] == "unchanged" and m["factor"] == 1 for m in matches)
                    assert all(m["reason"] == "ambiguous_selected_regions" for m in matches)
            else:
                assert ledger == baseline  # One native spectrum per Region, regardless of peak count.
        else:
            sources = [row for row in ledger if row["kind"] == "source_summary"]
            assert len(sources) == 6
            for row in sources:
                slot = int(row["selected_peak"][2].split("-")[-1])
                region_index = int(row["selected_peak"][0].split("-")[-1])
                index = int(row["cohort"].split("-")[-1])
                assert row["repeats"]["A"][0] == 2
                assert row["mean_fit"]["slope_cm1_per_v"] == pytest.approx(4 + index + 2 * slot + 3 * region_index)
                assert all(point["count"] == 3 for point in row["response"])
                assert row["groups"]["A"][0] == pytest.approx(2240 + 10 * slot + 100 * region_index)
            assert all("selected_peak" in row for row in ledger if "cohort" in row)
    assert _overview_snapshot(results) == before
    fig.clear()


@pytest.mark.parametrize("width", [3.75, 11])
def test_overlay_peak_legends_fit_canvas_and_markers_are_stable(width):
    stored, results = multipeak_fixture()
    choices = multi_choices(stored, results)
    fig, _ = build_comparison_response_panel(stored, results, "response_common_overlay", width_in=width, **choices)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    legend = fig.axes[0].get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    assert sum("Peak" in label for label in labels) == 6
    bounds = legend.get_window_extent(renderer)
    assert bounds.x0 >= 0 and bounds.y0 >= 0
    assert bounds.x1 <= fig.bbox.x1 and bounds.y1 <= fig.bbox.y1
    series = [line for line in fig.axes[0].lines if "Peak" in line.get_label()]
    styles = {line.get_label(): (line.get_marker(), line.get_color()) for line in series}
    choices["selected_peaks"] = {cohort: peaks[-1] for cohort, peaks in choices["selected_peaks"].items()}
    other, _ = build_comparison_response_panel(stored, results, "response_common_overlay", **choices)
    for line in other.axes[0].lines:
        if "Peak" in line.get_label():
            # Wrapping depends on width; key by the same readable identity.
            label = " ".join(line.get_label().split())
            original = next(style for key, style in styles.items() if " ".join(key.split()) == label)
            assert (line.get_marker(), line.get_color()) == original
    fig.clear()
    other.clear()


def test_shape_once_per_selected_region():
    stored, results = multipeak_fixture()
    choices = multi_choices(stored, results)
    _, many = build_dataset_comparison_panel(stored, results, "spectrum", width_in=11, height_in=4, **choices)
    _, single = build_dataset_comparison_panel(stored, results, "spectrum", width_in=11, height_in=4,
                                              **_selected_overview(stored, results))
    assert many == single
    options = comparison_peak_options(stored, results)["dataset-0"]
    choices["selected_peaks"]["dataset-0"] = options[0][0], options[-1][0]
    fig, mixed = build_dataset_comparison_panel(stored, results, "spectrum", width_in=11, height_in=4, **choices)
    assert len([ax for ax in fig.axes if ax.get_label() == "spectrum"]) == 3
    assert {row["region"] for row in mixed if row["cohort"] == "dataset-0"} == {"region-0", "region-1"}
    assert len(mixed) == len(single) + sum(row["cohort"] == "dataset-0" for row in single)
    fig.clear()


def test_composed_overview_includes_each_selected_region():
    stored, results = multipeak_fixture()
    choices = multi_choices(stored, results)
    choices["selected_peaks"] = {
        cohort: (options[0][0], options[3][0], options[4][0])
        for cohort, options in comparison_peak_options(stored, results).items()
    }
    before = _overview_snapshot(results)
    fig, ledger = build_dataset_comparison_figure(stored, results, **choices)
    assert len([ax for ax in fig.axes if ax.get_label() == "spectrum"]) == 4
    for panel in ("position", "shift", "spectrum"):
        assert {(row["cohort"], row["region"]) for row in ledger if row["panel"] == panel} == {
            (cohort, region) for cohort in results for region in ("region-0", "region-1")
        }
    assert _overview_snapshot(results) == before
    fig.clear()


def test_missing_extra_peak_is_explicit_and_does_not_replace_a_valid_peak():
    stored, results = multipeak_fixture()
    choices = multi_choices(stored, results)
    first = choices["selected_peaks"]["dataset-0"][0]
    missing = (first[0], "missing", "missing")
    choices["selected_peaks"]["dataset-0"] = first, missing
    fig, ledger = build_comparison_response_panel(stored, results, "response_precision", **choices)
    assert any(row.get("selected_peak") == missing and row["kind"] == "unavailable" for row in ledger)
    assert any(row.get("selected_peak") == first and row["kind"] == "mean" for row in ledger)
    assert "Unavailable peak" in " ".join(t.get_text() for t in fig.findobj(Text))
    fig.clear()


@pytest.mark.parametrize("dataset_count", [6, 12])
def test_same_region_markers_remain_distinct_with_many_datasets(dataset_count):
    stored, results = _overview_fixture(dataset_count)
    _, multiple = multipeak_fixture()
    results.update(multiple)
    choices = _selected_overview(stored, results)
    peaks = tuple(key for key, _ in comparison_peak_options(stored, results)["dataset-0"][:3])
    choices["selected_peaks"]["dataset-0"] = peaks
    fig, ledger = build_dataset_comparison_panel(
        stored, results, "position", width_in=11, height_in=4,
        visible_cohort_ids=("dataset-0",), **choices,
    )
    markers = {row["component_id"]: row["marker"] for row in ledger if row["kind"] == "record"}
    assert len(set(markers.values())) == len(peaks)
    fig.clear()
