"""Native Shape evidence with compact offsets and an independent voltage key."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import build_dataset_comparison_panel
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw, response_fixture


def _nearby_regions(bounds):
    comparison, results = response_fixture()
    choices = {}
    for cohort, result in results.items():
        source = result.region_results[0]
        regions = []
        for index, limits in enumerate(bounds):
            region_id = f"region-{index}"
            fits = []
            for fit in source.fits:
                x = np.linspace(*limits, len(fit.x_roi))
                y = fit.y_roi * (index + 1) + index * 10
                fits.append(replace(fit, region_id=region_id, region_bounds_cm1=limits,
                                    x_corrected=x, x_roi=x, y_corrected=y, y_roi=y,
                                    fitted_y=y.copy()))
            regions.append(replace(source, region=replace(source.region, region_id=region_id, bounds_cm1=limits),
                                   fits=tuple(fits),
                                   recommendation=replace(source.recommendation, region_id=region_id),
                                   final_decision=replace(source.final_decision, region_id=region_id,
                                                          peak_names=("Unknown" if index % 2 == 0 else "In-phase",))))
        result.region_results = tuple(regions)
        choices[cohort] = tuple((r.region.region_id, "z", "z") for r in reversed(regions))
    return comparison, results, choices


@pytest.mark.parametrize("second,facet_count", [
    ((2210, 2250), 2),  # Overlap.
    ((2230, 2260), 2),  # Touching.
    ((2240, 2270), 2),  # Inclusive 10 cm-1 display gap.
    ((2240.1, 2270.1), 4),  # Beyond the display gap.
])
def test_nearby_regions_merge_facets_without_joining_or_rescaling_curves(second, facet_count):
    comparison, results, choices = _nearby_regions([(2200, 2230), second])
    before = _overview_snapshot(results)
    source_fig, source = build_dataset_comparison_panel(
        comparison, results, "spectrum", selected_peaks=choices, width_in=11, height_in=4.5)
    fig, ledger = draw("shape_stacking", comparison, results, selected_peaks=choices)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_stacking"]
    assert len(axes) == facet_count
    bars = [ax for ax in fig.axes if ax.get_label() == "voltage_colorbar"]
    assert len(bars) == facet_count // 2
    for row, bar in enumerate(bars):
        for ax in axes[row*2:(row+1)*2]:
            np.testing.assert_allclose([bar.bbox.y0, bar.bbox.y1], [ax.bbox.y0, ax.bbox.y1])
    kinds = ("observed", "fitted", "spread_not_se")
    identity = lambda row: (row["cohort"], row["region"], row["potential_v"], row["kind"])
    originals = {identity(row): row for row in source if row["kind"] in kinds}
    assert len(ledger) == len(originals)
    for row in ledger:
        native = originals[identity(row)]
        for field in ("x", "y", "minimum", "maximum", "scale"):
            assert row[field] == native[field]
        if row["kind"] == "spread_not_se":
            for field in ("sd", "lower", "upper"):
                assert row[field] == native[field]
    # Every plotted segment is exactly one original Region/potential curve.
    lines = [line for ax in axes for line in ax.lines]
    rows = [row for row in ledger if row["kind"] in ("observed", "fitted")]
    assert len(lines) == len(rows)
    for line, row in zip(lines, rows, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), row["x"])
        np.testing.assert_array_equal(line.get_ydata(), row["display_y"])
    if facet_count == 2:
        assert all(len(ax.lines) > 0 and "R1 P1" in ax.get_title(loc="left") and "R2 P1" in ax.get_title(loc="left")
                   for ax in axes)
    assert _overview_snapshot(results) == before
    source_fig.clear()
    fig.clear()


def test_nearby_region_chains_keep_far_and_unavailable_regions_separate():
    comparison, results, choices = _nearby_regions([
        (2200, 2220), (2230, 2250), (2260, 2280), (2400, 2420),
    ])
    # A missing Region is not silently dropped or allowed to bridge a gap.
    choices = {cohort: (*keys, ("missing", "z", "z")) for cohort, keys in choices.items()}
    fig, ledger = draw("shape_stacking", comparison, results, selected_peaks=choices)
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_stacking"]
    assert len(axes) == 6  # Per dataset: far primary, three-Region chain, unavailable.
    for start in (0, 3):
        assert "Region 4" in axes[start].get_title(loc="left")
        assert all(f"R{index} P1" in axes[start + 1].get_title(loc="left") for index in (1, 2, 3))
        assert not axes[start + 2].lines
    assert sum(row["kind"] == "unavailable" for row in ledger) == 2
    fig.clear()


def test_stacking_preserves_native_shape_and_sd_with_shared_compact_offsets():
    potentials = [[-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
                  [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]]
    comparison, results = response_fixture(potentials)
    before = _overview_snapshot(results)
    source_fig, source = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=11, height_in=4.5,
        **_selected_overview(comparison, results))
    fig, ledger = draw("shape_stacking", comparison, results)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_stacking"]
    assert 3.5 < fig.get_figwidth() <= 4.2
    assert fig.get_figheight() <= 5.0
    for ax in axes:
        low, high = ax.get_xlim()
        tick_boxes = [label.get_window_extent() for value, label in zip(ax.get_xticks(), ax.get_xticklabels())
                      if low <= value <= high]
        assert len(tick_boxes) >= 2
        assert all(not left.overlaps(right) for left, right in combinations(tick_boxes, 2))
        # Compact height must still leave each full-scale peak readable.
        bottom, top = ax.transData.transform([(2240, 0), (2240, 1)])
        assert (top[1] - bottom[1]) / ax.bbox.width >= 0.12
    assert len(axes) == 2 and axes[0].get_ylim() == axes[1].get_ylim()
    assert axes[0].get_xlim() == axes[1].get_xlim()
    kinds = ("observed", "fitted", "spread_not_se")
    originals = {(row["cohort"], row["potential_v"], row["kind"]): row
                 for row in source if row["kind"] in kinds}
    curves = [row for row in ledger if row["kind"] in kinds]
    assert len(curves) == len(originals)
    for row in curves:
        native = originals[row["cohort"], row["potential_v"], row["kind"]]
        assert row["x"] == native["x"] and row["y"] == native["y"]
        assert row["stack_units"] == "arbitrary"
        assert "stack_baseline_v" not in row and "stack_height_v" not in row
        assert row["stack_height"] == 1.0
        np.testing.assert_allclose(row["display_y"],
                                   row["stack_baseline"] + np.asarray(native["y"]) - row["stack_floor"])
        if row["kind"] == "spread_not_se":
            for field in ("sd", "lower", "upper", "clipped", "uncertainty"):
                assert row[field] == native[field]
            for field in ("lower", "upper"):
                np.testing.assert_allclose(row[f"display_{field}"],
                                           row["stack_baseline"] + np.clip(native[field], 0, 1) - row["stack_floor"])
    origin_v = min(set().union(*potentials))
    for index, ax in enumerate(axes):
        observed = [row for row in curves if row["cohort"] == f"dataset-{index}" and row["kind"] == "observed"]
        assert [row["potential_v"] for row in observed] == potentials[index]
        baselines = [row["stack_baseline"] for row in observed]
        np.testing.assert_allclose(baselines, [(v - origin_v) * 3.0 for v in potentials[index]])
        # Mixed 50/100 mV sampling must not distort physical voltage intervals.
        np.testing.assert_allclose(np.diff(baselines), 0.15 if index == 0 else 0.30)
        assert all(row["stack_spacing_v"] == 0.1 and row["stack_origin_v"] == origin_v for row in observed)
        assert all(row["stack_spacing"] <= 0.35*row["stack_height"] for row in observed)
        lines = [row for row in curves if row["cohort"] == f"dataset-{index}" and row["kind"] != "spread_not_se"]
        for line, row in zip(ax.lines, lines, strict=True):
            np.testing.assert_array_equal(line.get_xdata(), row["x"])
            np.testing.assert_array_equal(line.get_ydata(), row["display_y"])
        assert not ax.yaxis.get_visible() and len(ax.get_yticks()) == 0
        assert ax.get_ylabel() == ""
        assert not ax.spines["left"].get_visible() and not ax.spines["right"].get_visible()
    bar, = [ax for ax in fig.axes if ax.get_label() == "voltage_colorbar"]
    np.testing.assert_allclose(bar.get_yticks(), np.arange(-400, 401, 50)/1000, atol=1e-12)
    assert [float(label.get_text()) for label in bar.get_yticklabels()] == pytest.approx(bar.get_yticks()*1000)
    assert bar.get_position().x0 > max(ax.get_position().x1 for ax in axes)
    for row in curves:
        if row["kind"] in ("observed", "fitted"):
            assert tuple(bar._colorbar.cmap(bar._colorbar.norm(row["potential_v"]))) == tuple(row["color"])
    # Missing curves leave their shared slot empty; equal voltages have equal
    # baselines both in evidence and on the rendered figure.
    for voltage in set(potentials[0]) & set(potentials[1]):
        matching = [row for row in curves if row["kind"] == "observed" and row["potential_v"] == voltage]
        assert matching[0]["stack_baseline"] == matching[1]["stack_baseline"]
        assert axes[0].transData.transform((2240, matching[0]["stack_baseline"]))[1] == pytest.approx(
            axes[1].transData.transform((2240, matching[1]["stack_baseline"]))[1])
    assert _overview_snapshot(results) == before
    source_fig.clear()
    fig.clear()


def test_actual_curve_floors_align_without_changing_amplitudes_or_fit_residuals():
    from test_comparison_shape_normalization import normalization_fixture

    comparison, results = normalization_fixture()
    for index, result in enumerate(results.values()):
        region = result.region_results[0]
        # Different offsets at each voltage expose the dataset-wide-zero bug.
        region.fits = tuple(replace(
            fit, y_roi=fit.y_roi + 10*(index + 1) + 5*fit.voltage,
            fitted_y=fit.fitted_y + 10*(index + 1) + 5*fit.voltage - (index + 1),
        ) for fit in region.fits)
    before = _overview_snapshot(results)
    fig, rows = draw("shape_stacking", comparison, results)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_stacking"]
    zero_floor_pixels = []
    for ax, cohort in zip(axes, results, strict=True):
        observed = [row for row in rows if row["kind"] == "observed" and row["cohort"] == cohort]
        for row in observed:
            assert row["stack_floor"] == min(row["y"])
            assert row["stack_floor_source"] == "observed"
            assert min(row["display_y"]) == pytest.approx(row["stack_baseline"])
            assert np.ptp(row["display_y"]) == pytest.approx(np.ptp(row["y"]))
            fit = next(r for r in rows if r["kind"] == "fitted" and r["cohort"] == cohort
                       and r["potential_v"] == row["potential_v"])
            assert fit["stack_floor"] == row["stack_floor"]
            np.testing.assert_allclose(np.asarray(row["display_y"]) - fit["display_y"],
                                       np.asarray(row["y"]) - fit["y"])
            assert ax.get_ylim()[0] < min(fit["display_y"])  # Negative fitted residuals remain visible.
            if row["potential_v"] == 0:
                zero_floor_pixels.append(ax.transData.transform((row["x"][0], min(row["display_y"])))[1])
        np.testing.assert_allclose(np.diff([min(row["display_y"]) for row in observed]),
                                   3*np.diff([row["potential_v"] for row in observed]))
    assert zero_floor_pixels[0] == pytest.approx(zero_floor_pixels[1])
    assert _overview_snapshot(results) == before
    fig.clear()


def test_irregular_voltage_intervals_keep_proportional_offsets_without_snapping():
    potentials = [-0.2, -0.17, -0.1, 0, 0.13]
    comparison, results = response_fixture([potentials, [-0.2, -0.1, 0]])
    fig, ledger = draw("shape_stacking", comparison, results)
    observed = [row for row in ledger if row["cohort"] == "dataset-0" and row["kind"] == "observed"]
    np.testing.assert_allclose(np.diff([row["stack_baseline"] for row in observed]),
                               [0.09, 0.21, 0.30, 0.39])
    fig.clear()


def test_hiding_dataset_retains_voltage_key_and_existing_curve_offsets():
    comparison, results = response_fixture([[-0.2, 0, 0.1], [-0.4, -0.35, 0, 0.4]])
    full, full_rows = draw("shape_stacking", comparison, results)
    hidden, hidden_rows = draw("shape_stacking", comparison, results, visible_cohort_ids=("dataset-0",))
    assert hidden.get_figwidth() <= 4.5
    assert hidden.axes[0].get_ylim() == full.axes[0].get_ylim()
    assert hidden_rows == [row for row in full_rows if row["cohort"] == "dataset-0"]
    full_bar = next(ax for ax in full.axes if ax.get_label() == "voltage_colorbar")
    hidden_bar = next(ax for ax in hidden.axes if ax.get_label() == "voltage_colorbar")
    np.testing.assert_array_equal(hidden_bar.get_yticks(), full_bar.get_yticks())
    full.clear()
    hidden.clear()


@pytest.mark.parametrize("panel", ["shape_map", "shape_stacking"])
@pytest.mark.parametrize("levels,step", [([-0.2, -0.1, 0, 0.1], 0.1), ([-0.1, -0.05, 0, 0.05], 0.05)])
def test_shape_voltage_ticks_follow_measurement_steps(panel, levels, step):
    comparison, results = response_fixture([levels, levels])
    fig, _ = draw(panel, comparison, results)
    label = "voltage_colorbar" if panel == "shape_stacking" else panel
    for ax in (ax for ax in fig.axes if ax.get_label() == label):
        axis = ax.yaxis
        np.testing.assert_allclose(np.diff(axis.get_ticklocs()), step, atol=1e-12)
        assert "0" in [label.get_text() for label in axis.get_ticklabels()]
    fig.clear()


@pytest.mark.parametrize("width", [3.75, 11])
def test_dense_stacks_keep_voltage_labels_right_and_line_legend_above(width):
    levels = (np.arange(-1000, 1001, 50)/1000).tolist()
    comparison, results = response_fixture([levels, levels[::2]])
    fig, ledger = draw("shape_stacking", comparison, results, width_in=width)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_stacking"]
    stack_height = next(row["stack_height"] for row in ledger if row["kind"] == "observed")
    for ax in axes:
        bottom, top = ax.transData.transform([(2240, 0), (2240, stack_height)])
        assert (top[1] - bottom[1]) / ax.bbox.width >= 0.12
    bars = [ax for ax in fig.axes if ax.get_label() == "voltage_colorbar"]
    cols = 1 if width < 7 else 2
    assert len(bars) == len(axes) // cols
    for row, bar in enumerate(bars):
        row_axes = axes[row*cols:(row+1)*cols]
        assert bar.get_position().x0 > max(ax.get_position().x1 for ax in row_axes)
        for ax in row_axes:
            np.testing.assert_allclose([bar.bbox.y0, bar.bbox.y1], [ax.bbox.y0, ax.bbox.y1])
        low, high = bar.get_ylim()
        ticks = [(value, label) for value, label in zip(bar.get_yticks(), bar.get_yticklabels()) if low <= value <= high]
        np.testing.assert_allclose([value for value, _ in ticks], levels, atol=1e-12)
        boxes = [label.get_window_extent() for _, label in ticks]
        assert all(not left.overlaps(right) for left, right in combinations(boxes, 2))
        assert all(0 <= box.x0 and box.x1 <= fig.bbox.width and 0 <= box.y0 and box.y1 <= fig.bbox.height for box in boxes)
    assert all(not ax.yaxis.get_visible() and len(ax.get_yticks()) == 0 for ax in axes)
    legend_ax, = [ax for ax in fig.axes if ax.get_label() == "shape_line_key"]
    legend = legend_ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["Observed", "Fitted"]
    assert [line.get_linestyle() for line in legend.get_lines()] == ["-", "--"]
    legend_box = legend.get_window_extent()
    assert all(ax.get_legend() is None for ax in axes)
    assert legend_box.y0 > max(ax.get_tightbbox().y1 for ax in axes)
    assert legend_box.y1 < fig._suptitle.get_window_extent().y0
    assert 0 <= legend_box.x0 and legend_box.x1 <= fig.bbox.width
    fig.clear()


@pytest.mark.parametrize("failure", ["selection", "status"])
def test_unavailable_stacks_keep_other_dataset_and_reason(failure):
    comparison, results = response_fixture()
    choices = {}
    if failure == "selection":
        choices["selected_peaks"] = {**_selected_overview(comparison, results)["selected_peaks"], "dataset-0": None}
    else:
        comparison = replace(comparison, statuses=(replace(comparison.statuses[0], state="failed", reasons=("synthetic failure",)),
                                                   comparison.statuses[1]))
    fig, ledger = draw("shape_stacking", comparison, results, **choices)
    assert not fig.axes[0].lines and not fig.axes[0].collections
    assert fig.axes[1].lines and not fig.axes[1].collections
    assert any(row["kind"] == "unavailable" and row["cohort"] == "dataset-0" for row in ledger)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    fig.clear()


def test_single_potential_and_no_visible_datasets_render_without_invented_curves():
    comparison, results = response_fixture([[0], [0]])
    fig, ledger = draw("shape_stacking", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    assert {row["potential_v"] for row in ledger} == {0}
    assert {row["stack_height"] for row in ledger} == {1.0}
    FigureCanvasAgg(fig).draw()
    fig.clear()
    empty, ledger = draw("shape_stacking", comparison, results, visible_cohort_ids=())
    assert ledger == [] and not empty.axes[0].lines
    assert any("No datasets selected" in text.get_text() for text in empty.axes[0].texts)
    empty.clear()
