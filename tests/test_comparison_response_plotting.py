"""Stored-centre pairing, descriptive precision, continuous maps and plot scales."""

from dataclasses import replace

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.comparison_plotting import build_dataset_comparison_panel
from sers_core.comparison_response_plotting import RESPONSE_OVERLAYS, RESPONSE_PANELS, build_comparison_response_panel
from test_comparison_plotting import _assert_texts_inside_and_apart, _overview_fixture, _overview_snapshot, _selected_overview
from test_multicohort_summary import _fit, _region


def response_fixture(potentials_by_dataset=None):
    comparison, results = _overview_fixture(2)
    for index, (key, result) in enumerate(results.items()):
        volts = (potentials_by_dataset[index] if potentials_by_dataset is not None else
                 [-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1] if index == 0 else [-0.2, -0.1, 0.0, 0.1])
        fits = []
        for spot_index, spot in enumerate("ABC"):
            for voltage in volts:
                offsets = (-0.2, 0.2) if spot == "A" and voltage == 0 else (0,)
                for repeat, offset in enumerate(offsets):
                    centre = 2240 + spot_index*0.1 + (3+spot_index+index)*voltage + offset
                    fit = _fit(f"{key}/SPOT{spot}/{voltage}-{repeat}.asc", voltage, spot_folder=f"SPOT{spot}")
                    fit.spot_letter = spot
                    fit.components = (replace(fit.components[0], center_cm1=centre),)
                    fit.y_corrected = np.exp(-((fit.x_corrected-centre)/8)**2)
                    fit.y_roi = fit.y_corrected.copy()
                    fit.fitted_y = fit.y_corrected.copy()
                    fits.append(fit)
        results[key] = replace(result, region_results=(_region(fits),))
    comparison = replace(comparison, folder_results=results)
    return comparison, results


def draw(panel, comparison=None, results=None, **kwargs):
    if comparison is None:
        comparison, results = response_fixture()
    choices = _selected_overview(comparison, results)
    choices.update(kwargs)
    return build_comparison_response_panel(comparison, results, panel, **choices)


@pytest.mark.parametrize("panel", [key for key in RESPONSE_PANELS if not key.startswith("shape_")])
def test_response_warn_centres_keep_values_summaries_and_fit_warnings(panel):
    comparison, results = response_fixture()
    _, expected = draw(panel, comparison, results)
    for result in results.values():
        region = result.region_results[0]
        region.fits = tuple(replace(fit, warnings=("component_identity_ambiguous",)) for fit in region.fits)
    before = _overview_snapshot(results)
    fig, rows = draw(panel, comparison, results)
    numeric = lambda ledger: [row for row in ledger if row["kind"] not in ("warning", "source_summary")]
    assert numeric(rows) == numeric(expected)
    warnings = [row for row in rows if row["kind"] == "warning"]
    assert len(warnings) == 2
    assert all(row["warning_codes"] == ("component_identity_ambiguous",) for row in warnings)
    assert not any(row["kind"] == "unavailable" for row in rows)
    assert "WARN" in fig._supxlabel.get_text()
    assert _overview_snapshot(results) == before


def test_native_and_common_differences_pair_spots_after_repeat_means():
    comparison, results = response_fixture()
    before = _overview_snapshot(results)
    _, native = draw("first_difference_native", comparison, results)
    _, common = draw("first_difference_common", comparison, results)
    native_rows = [r for r in native if r["kind"] == "interval"]
    common_rows = [r for r in common if r["kind"] == "interval"]
    assert len(native_rows) == 9
    assert len(common_rows) == 6
    for row in common_rows:
        assert row["delta_v"] == pytest.approx(0.1)
        assert row["count"] == 3
        assert row["mean"] == pytest.approx(0.4 if row["cohort"] == "dataset-0" else 0.5)
        assert row["sd"] == pytest.approx(0.1)
        assert row["spread"] == pytest.approx(0.2)
    source = next(r for r in common if r["kind"] == "source_summary")
    assert source["repeats"]["A"][0] == 2
    assert _overview_snapshot(results) == before


def test_difference_is_not_difference_of_unpaired_cohort_means():
    comparison, results = response_fixture()
    key = "dataset-0"
    result = results[key]
    region = result.region_results[0]
    # Only B is present at both endpoints; A and C must not be cross-paired.
    fits = [f for f in region.fits if not (f.voltage == -0.2 and f.spot_letter == "A")
            and not (f.voltage == -0.15 and f.spot_letter == "C")]
    results[key] = replace(result, region_results=(_region(fits),))
    _, ledger = draw("first_difference_native", comparison, results)
    row = next(r for r in ledger if r["kind"] == "interval" and r["cohort"] == key)
    assert row["paired"] == {"B": pytest.approx(0.2)}
    assert row["count"] == 1
    assert row["sd"] is None and row["spread"] is None


def test_unavailable_member_prevents_false_common_intervals():
    comparison, results = response_fixture()
    _, ledger = draw("first_difference_common", comparison, results,
                     selected_peaks={"dataset-0": ("region", "z", "z")})
    assert not [r for r in ledger if r["kind"] == "interval"]
    assert any(r["kind"] == "unavailable" and r["cohort"] == "dataset-1" for r in ledger)


def test_response_ols_uses_volts_and_own_zero_but_keeps_sample_sd():
    fig, ledger = draw("response_precision")
    fits = [r for r in ledger if r["kind"] == "response_fit"]
    assert [r["slope_summary"]["mean"] for r in fits] == pytest.approx([4, 5])
    assert [r["slope_summary"]["sd"] for r in fits] == pytest.approx([1, 1])
    assert [r["mean_fit"]["r_squared"] for r in fits] == pytest.approx([1, 1])
    means = [r for r in ledger if r["kind"] == "mean"]
    assert all(r["baseline_cm1"] == pytest.approx(2240.1) for r in means)
    assert all(ax.get_xlabel() == "Applied potential (mV)" for ax in fig.axes)
    assert all(line.get_marker() == "o" for ax in fig.axes for line in ax.lines
               if line.get_marker() not in ("None", "", "_"))


@pytest.mark.parametrize("panel", tuple(RESPONSE_PANELS))
def test_every_plot_draws_with_intended_comparison_scale(panel):
    fig, ledger = draw(panel)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == panel]
    assert len(axes) == (1 if panel in (*RESPONSE_OVERLAYS, "slope_spot_sd", "slope_position_sd", "relative_force_constant", "relative_force_constant_rate") else 2)
    assert ledger
    if panel == "shape_map":
        assert type(axes[0].collections[0].norm) is mpl.colors.Normalize
        assert axes[0].collections[0].get_clim() == (0, 1)
        assert axes[0].get_ylabel() == "Applied potential (mV)"
    elif len(axes) > 1:
        assert axes[0].get_ylim() == axes[1].get_ylim()


def test_shape_map_fills_each_measured_range_with_50mv_ticks_and_unchanged_intensities():
    potentials = [[-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
                  [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]]
    comparison, results = response_fixture(potentials)
    before = _overview_snapshot(results)
    _, source = build_dataset_comparison_panel(
        comparison, results, "spectrum", width_in=11, height_in=4.5,
        **_selected_overview(comparison, results))
    fig, ledger = draw("shape_map", comparison, results)
    FigureCanvasAgg(fig).draw()
    axes = [ax for ax in fig.axes if ax.get_label() == "shape_map"]
    for index, ax in enumerate(axes):
        rows = [r for r in ledger if r["kind"] == "observed" and r["cohort"] == f"dataset-{index}"]
        original = [r for r in source if r["kind"] == "observed" and r["cohort"] == f"dataset-{index}"]
        assert [r["potential_v"] for r in rows] == potentials[index]
        np.testing.assert_allclose(np.diff(ax.get_yticks()), 0.05, atol=1e-12)
        assert [float(label.get_text()) for label in ax.get_yticklabels()] == pytest.approx(ax.get_yticks()*1000)
        bounds = []
        for mesh, row, native in zip(ax.collections, rows, original, strict=True):
            ybounds = mesh.get_coordinates()[:, 0, 1]
            bounds.append(ybounds)
            assert ybounds[0] < row["potential_v"] < ybounds[1]
            np.testing.assert_array_equal(ybounds, row["display_potential_bounds_v"])
            np.testing.assert_array_equal(mesh.get_array()[0], native["y"])
            assert row["x"] == native["x"] and row["y"] == native["y"]
            # Values in a former 0.1-wide bin now retain different colours.
            assert not np.array_equal(mesh.cmap(mesh.norm(0.31)), mesh.cmap(mesh.norm(0.34)))
        np.testing.assert_allclose(np.asarray(bounds)[:-1, 1], np.asarray(bounds)[1:, 0])
        assert ax.get_ylim() == pytest.approx((-0.44, 0.44))
    assert axes[0].get_ylim() == axes[1].get_ylim()
    # The narrow dataset's cells stop at its own measured endpoints, leaving
    # blank space on the shared axis instead of extending its intensities.
    assert axes[0].collections[0].get_coordinates()[0, 0, 1] == pytest.approx(-0.225)
    assert axes[0].collections[-1].get_coordinates()[-1, 0, 1] == pytest.approx(0.125)
    bar = next(ax for ax in fig.axes if ax.get_label() == "intensity_colorbar")._colorbar
    assert bar.boundaries is None and not bar.drawedges
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("prefix", ["first_difference", "difference_spread"])
def test_native_and_common_views_and_spot_toggle_keep_identical_scale(prefix):
    figures = [draw(f"{prefix}_{mode}", show_spots=shown)[0]
               for mode, shown in (("native", False), ("common", False), ("common", True))]
    assert all(fig.axes[0].get_ylim() == figures[0].axes[0].get_ylim() for fig in figures)
    assert all(ax.get_xlim() == figures[0].axes[0].get_xlim() for fig in figures for ax in fig.axes)


@pytest.mark.parametrize("panel", ["first_difference_native", "first_difference_common",
                                  "difference_spread_native", "difference_spread_common"])
@pytest.mark.parametrize("width", [3.75, 11])
def test_interval_axes_use_shared_physical_potential_scale(panel, width):
    potentials = [[-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
                  [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]]
    comparison, results = response_fixture(potentials)
    before = _overview_snapshot(results)
    fig, ledger = draw(panel, comparison, results, width_in=width, show_spots=True)
    FigureCanvasAgg(fig).draw()
    for index, ax in enumerate(fig.axes):
        assert ax.get_xlim() == pytest.approx((-0.44, 0.44))
        np.testing.assert_allclose(np.diff(ax.get_xticks()), 0.05, atol=1e-12)
        assert [float(label.get_text()) for label in ax.get_xticklabels()] == pytest.approx(ax.get_xticks()*1000)
        rows = [r for r in ledger if r["kind"] == "interval" and r["cohort"] == f"dataset-{index}"]
        midpoints = [(row["low_v"] + row["high_v"])/2 for row in rows]
        if panel.startswith("first_difference"):
            dots = [line for line in ax.lines if line.get_marker() == "o"]
            assert [float(line.get_xdata()[0]) for line in dots] == pytest.approx(midpoints)
            assert [float(line.get_ydata()[0]) for line in dots] == pytest.approx([r["mean"] for r in rows])
            spots = [artist for artist in ax.collections if isinstance(artist, mpl.collections.PathCollection)]
            for artist, midpoint, row in zip(spots, midpoints, rows, strict=True):
                np.testing.assert_allclose(artist.get_offsets()[:, 0], midpoint)
                np.testing.assert_allclose(artist.get_offsets()[:, 1], list(row["paired"].values()))
        else:
            for pair, midpoint, row in zip(zip(ax.patches[::2], ax.patches[1::2]), midpoints, rows, strict=True):
                left, right = pair
                assert (left.get_x()+left.get_width()/2 + right.get_x()+right.get_width()/2)/2 == pytest.approx(midpoint)
                assert row["low_v"] <= left.get_x() < right.get_x()+right.get_width() <= row["high_v"]
                assert [left.get_height(), right.get_height()] == pytest.approx([row["sd"], row["spread"]])
        labels = [label.get_window_extent() for value, label in zip(ax.get_xticks(), ax.get_xticklabels())
                  if -0.44 <= value <= 0.44]
        assert all(not a.overlaps(b) for a, b in zip(labels, labels[1:]))
    # Equal voltage displacements must have equal pixel lengths on each facet.
    spans = [ax.transData.transform((0.1, 0))[0] - ax.transData.transform((0, 0))[0] for ax in fig.axes]
    assert spans[0] == pytest.approx(spans[1])
    assert _overview_snapshot(results) == before
    fig.clear()


def test_shape_ylabel_removed_and_voltage_key_has_one_discrete_bin_per_voltage():
    comparison, results = response_fixture()
    fig, rows = build_dataset_comparison_panel(comparison, results, "spectrum", width_in=11,
                                               height_in=4.5, **_selected_overview(comparison, results))
    assert all(ax.get_ylabel() == "" for ax in fig.axes if ax.get_label() == "spectrum")
    bar = next(ax for ax in fig.axes if ax.get_label() == "voltage_colorbar")
    mesh = next(artist for artist in bar.collections if isinstance(artist, mpl.collections.QuadMesh))
    assert isinstance(mesh.norm, mpl.colors.BoundaryNorm)
    assert mesh.cmap.N == 7
    observed = [r for r in rows if r["kind"] == "observed"]
    for row in observed:
        assert tuple(mesh.cmap(mesh.norm(row["potential_v"]))) == tuple(row["color"])


@pytest.mark.parametrize("panel", ["position", "shift", "spectrum"])
@pytest.mark.parametrize("width", [4, 11])
def test_mixed_50_and_100_mv_voltage_key_labels_every_50_mv(panel, width):
    comparison, results = response_fixture([
        [-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
        [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4],
    ])
    before = _overview_snapshot(results)
    fig, rows = build_dataset_comparison_panel(
        comparison, results, panel, width_in=width, height_in=4.5, caption="brief",
        **_selected_overview(comparison, results),
    )
    bar = next(ax for ax in fig.axes if ax.get_label() == "voltage_colorbar")
    axis = bar.xaxis if width < 6 else bar.yaxis
    expected = np.arange(-400, 401, 50)
    np.testing.assert_allclose(axis.get_ticklocs(), expected / 1000, atol=1e-12)
    assert [label.get_text() for label in axis.get_ticklabels()] == [str(v) for v in expected]
    mesh = next(artist for artist in bar.collections if isinstance(artist, mpl.collections.QuadMesh))
    assert mesh.cmap.N == len(expected)
    if panel == "spectrum":
        for row in rows:
            if row["kind"] == "observed":
                assert tuple(mesh.cmap(mesh.norm(row["potential_v"]))) == tuple(row["color"])
    else:
        assert all(ax.get_xlim() == pytest.approx((-0.44, 0.44))
                   for ax in fig.axes if ax.get_label() == panel)
    FigureCanvasAgg(fig).draw()
    boxes = [label.get_window_extent() for label in axis.get_ticklabels()]
    assert all(not left.overlaps(right) for left, right in zip(boxes, boxes[1:]))
    assert _overview_snapshot(results) == before
    fig.clear()


def test_100_mv_only_voltage_key_keeps_measured_steps_and_zero_label():
    levels = [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]
    comparison, results = response_fixture([levels, levels])
    fig, _ = build_dataset_comparison_panel(
        comparison, results, "shift", width_in=11, height_in=4.5, caption="brief",
        **_selected_overview(comparison, results),
    )
    bar = next(ax for ax in fig.axes if ax.get_label() == "voltage_colorbar")
    np.testing.assert_allclose(bar.get_yticks(), levels)
    assert "0" in [label.get_text() for label in bar.get_yticklabels()]
    fig.clear()


@pytest.mark.parametrize("width", [4, 11])
def test_full_voltage_palette_labels_fit_without_omitting_50_mv_steps(width):
    levels = (np.arange(-1000, 1001, 50) / 1000).tolist()
    comparison, results = response_fixture([levels, levels])
    fig, _ = build_dataset_comparison_panel(
        comparison, results, "shift", width_in=width, height_in=4.5, caption="brief",
        **_selected_overview(comparison, results),
    )
    bar = next(ax for ax in fig.axes if ax.get_label() == "voltage_colorbar")
    np.testing.assert_allclose(bar.get_xticks(), levels)
    FigureCanvasAgg(fig).draw()
    boxes = [label.get_window_extent() for label in bar.get_xticklabels()]
    assert all(not box.overlaps(other) for index, box in enumerate(boxes) for other in boxes[index + 1:])
    assert all(box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
               for box in boxes)
    fig.clear()


@pytest.mark.parametrize("panel", ["position", "shift", "shape_map", "response_precision", *RESPONSE_OVERLAYS,
                                  "first_difference_native", "first_difference_common",
                                  "difference_spread_native", "difference_spread_common"])
def test_all_potential_axes_use_the_full_measured_union_even_when_a_dataset_is_hidden(panel):
    comparison, results = response_fixture([[-0.2, 0, 0.1], [-0.6, -0.2, 0, 0.1, 0.4]])
    before = _overview_snapshot(results)
    for visible in (None, ("dataset-0",)):
        if panel in RESPONSE_OVERLAYS and visible is not None:
            continue  # This panel requires both metals.
        choices = dict(_selected_overview(comparison, results), visible_cohort_ids=visible)
        if panel in ("position", "shift"):
            fig, _ = build_dataset_comparison_panel(comparison, results, panel,
                                                    width_in=11, height_in=4.5, **choices)
        else:
            fig, _ = build_comparison_response_panel(comparison, results, panel, **choices)
        axes = [ax for ax in fig.axes if ax.get_label() == panel]
        assert axes
        for axis in axes:
            limits = axis.get_ylim() if panel == "shape_map" else axis.get_xlim()
            assert limits == pytest.approx((-0.65, 0.45))
        fig.clear()
    assert _overview_snapshot(results) == before


def test_ocv_and_failed_records_cannot_enter_response():
    comparison, results = response_fixture()
    before = draw("first_difference_native", comparison, results)[1]
    result = results["dataset-0"]
    ocv, failed = _fit("ocv", 0), _fit("failed", 0.025)
    ocv.is_voltage_applied = False
    failed.success = False
    results["dataset-0"] = replace(result, region_results=(_region([*result.region_results[0].fits, ocv, failed]),))
    after = draw("first_difference_native", comparison, results)[1]
    assert [r for r in before if r["kind"] == "interval"] == [r for r in after if r["kind"] == "interval"]


@pytest.mark.parametrize("panel", tuple(RESPONSE_PANELS))
def test_narrow_exports_have_legible_nonoverlapping_text_and_consistent_ticks(panel):
    fig, _ = draw(panel, width_in=3.75)
    _assert_texts_inside_and_apart(fig)
    if panel == "shape_map":
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes[:-1]:
            low, high = ax.get_xlim()
            boxes = [label.get_window_extent(renderer) for value, label in
                     zip(ax.get_xticks(), ax.get_xticklabels()) if low <= value <= high]
            assert all(right.x0 - left.x1 >= 5 for left, right in zip(boxes, boxes[1:]))
    if panel not in ("shape_map", "shape_stacking"):
        for ax in fig.axes:
            low, high = ax.get_ylim()
            ticks = [v for v in ax.get_yticks() if low <= v <= high]
            labels = [ax.yaxis.get_major_formatter()(v, i) for i, v in enumerate(ticks)]
            assert len(set(labels)) == len(labels)
            assert [float(label) for label in labels] == pytest.approx(ticks, abs=1e-9)


def test_unresolved_shape_facet_keeps_reason_without_fabricated_colours():
    comparison, results = response_fixture()
    comparison = replace(comparison, statuses=(replace(comparison.statuses[0], state="failed", reasons=("synthetic failure",)),
                                               comparison.statuses[1]))
    fig, ledger = draw("shape_map", comparison, results)
    assert not fig.axes[0].collections
    assert any("synthetic failure" in text.get_text() for text in fig.axes[0].texts)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    assert fig.axes[1].get_xlim() == pytest.approx(
        results["dataset-1"].region_results[0].region.bounds_cm1)
    assert any(row["kind"] == "unavailable" and row["cohort"] == "dataset-0" for row in ledger)


def test_missing_baseline_withholds_response_without_changing_other_summaries():
    comparison, results = response_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(fit for fit in region.fits if fit.voltage != 0)
    _, before = draw("first_difference_common", comparison, results)
    _, ledger = draw("response_precision", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    assert {row["cohort"] for row in ledger if row["kind"] == "mean"} == {"dataset-1"}
    unavailable = [row for row in ledger if row["kind"] == "unavailable"]
    assert len(unavailable) == 1
    assert unavailable[0]["cohort"] == "dataset-0"
    assert unavailable[0]["reason"] == "baseline_missing_measured_exact_zero"
    _, intervals = draw("first_difference_common", comparison, results, baseline_cohort_id=None, baseline_peak=None)
    assert intervals == before


def test_single_potential_and_empty_selection_render_without_inventing_differences():
    comparison, results = response_fixture()
    for key, result in results.items():
        results[key] = replace(result, region_results=(_region([f for f in result.region_results[0].fits if f.voltage == 0]),))
    shape, _ = draw("shape_map", comparison, results)
    FigureCanvasAgg(shape).draw()
    _, ledger = draw("first_difference_native", comparison, results)
    assert not [row for row in ledger if row["kind"] == "interval"]
    assert len([row for row in ledger if row["kind"] == "unavailable"]) == 2
    empty, ledger = draw("shape_map", comparison, results, visible_cohort_ids=())
    FigureCanvasAgg(empty).draw()
    assert ledger == []
