"""Display order changes never relabel datasets or alter stored fit evidence."""

from collections import Counter
from dataclasses import replace

import panel as pn
import pytest

from sers_core.comparison_plotting import (
    build_dataset_comparison_figure,
    build_dataset_comparison_panel,
)
from sers_core.comparison_response_plotting import RESPONSE_PANELS, build_comparison_response_panel
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_plotting import _overview_fixture, _overview_snapshot, _selected_overview
from test_comparison_response_plotting import response_fixture


def _rows(rows):
    normalized = []
    for row in rows:
        row = dict(row)
        if row.get("kind") == "common_potentials":
            row["cohorts"] = tuple(sorted(row["cohorts"]))
            row["selected_series"] = tuple(sorted(
                row["selected_series"], key=lambda item: (item["cohort"], item["selected_peak"])))
        normalized.append(repr(_overview_snapshot(row)))
    return Counter(normalized)


def _three_datasets():
    stored, results = _overview_fixture(3)
    _, response_results = response_fixture()
    results.update(response_results)
    return replace(stored, folder_results=results), results


@pytest.mark.parametrize("panel", ["composed", "position", "shift", "spectrum", *RESPONSE_PANELS])
def test_custom_order_preserves_evidence_and_reorders_facets(panel):
    stored, results = _three_datasets()
    before = _overview_snapshot(stored)
    choices = _selected_overview(stored, results)

    def draw(order):
        if panel == "composed":
            return build_dataset_comparison_figure(stored, results, cohort_order=order, **choices)
        if panel in ("position", "shift", "spectrum"):
            return build_dataset_comparison_panel(
                stored, results, panel, width_in=11, height_in=4.5,
                cohort_order=order, **choices)
        return build_comparison_response_panel(stored, results, panel, cohort_order=order, **choices)

    original, original_rows = draw(None)
    reordered, reordered_rows = draw(("dataset-2", "dataset-0", "dataset-1"))
    try:
        assert _rows(reordered_rows) == _rows(original_rows)
        assert _overview_snapshot(stored) == before
        # A non-reversed permutation keeps each original dataset identity.
        titles = lambda fig: [ax.get_title(loc="left") or ax.get_title() for ax in fig.axes
                              if (ax.get_title(loc="left") or ax.get_title()).startswith(("D1", "D2", "D3"))]
        if titles(original):
            initial = titles(original)
            assert len(initial) % 3 == 0
            assert titles(reordered) == [initial[start + offset]
                                         for start in range(0, len(initial), 3) for offset in (2, 0, 1)]
    finally:
        original.clear()
        reordered.clear()


@pytest.mark.parametrize("order", [
    ("dataset-0",), ("dataset-0", "dataset-0", "dataset-2"),
    ("dataset-0", "dataset-1", "unknown"),
])
def test_invalid_dataset_order_is_rejected(order):
    stored, results = _three_datasets()
    with pytest.raises(ValueError, match="every requested cohort exactly once"):
        build_dataset_comparison_panel(stored, results, "spectrum", width_in=11, height_in=4.5,
                                       cohort_order=order)


def test_position_selection_visibility_and_new_comparison_reset(monkeypatch):
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, _ = _overview_fixture(3)
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        section._rendering = False
        monkeypatch.setattr(section, "_render_overview", lambda: None)
        for cohort, position, expected in (
            ("dataset-2", 1, ("dataset-2", "dataset-0", "dataset-1")),
            ("dataset-2", 3, ("dataset-0", "dataset-1", "dataset-2")),
            ("dataset-0", 2, ("dataset-1", "dataset-0", "dataset-2")),
            ("dataset-1", 3, ("dataset-0", "dataset-2", "dataset-1")),
        ):
            section.dataset_positions[cohort].value = position
            assert section._dataset_order() == expected
            assert sorted(select.value for select in section.dataset_positions.values()) == [1, 2, 3]
        section.dataset_checks.value = ["dataset-0", "dataset-2"]
        section.dataset_positions["dataset-2"].value = 1
        section._sync_overview_controls({"dataset-0": "Renamed"})
        assert section._dataset_order() == ("dataset-2", "dataset-0", "dataset-1")
        assert section.dataset_checks.value == ["dataset-0", "dataset-2"]
        fig, _ = build_dataset_comparison_panel(
            stored, state.folder_results, "spectrum", width_in=11, height_in=4.5,
            visible_cohort_ids=tuple(section.dataset_checks.value), cohort_order=section._dataset_order(),
            **_selected_overview(stored, state.folder_results))
        assert [ax.get_gid() for ax in fig.axes if ax.get_label() == "spectrum"] == ["dataset-2", "dataset-0"]
        fig.clear()
        state.stored, _ = _overview_fixture(2)
        section._sync_overview_controls({})
        assert section._dataset_order() == ("dataset-0", "dataset-1")
        assert set(section.dataset_positions) == {"dataset-0", "dataset-1"}
        state.stored, _ = _overview_fixture(1)
        section._sync_overview_controls({})
        assert section.dataset_positions["dataset-0"].disabled
    finally:
        state.close()


def test_custom_order_updates_preview_download_and_restores_cached_original(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Display order must not reload or refit spectra")

    for name in ("sers_core.io.load_spectral_data", "sers_core.pipeline.run_analysis_on_records",
                 "sers_core.fitters.least_squares", "sers_core.multicohort_workflow.run_comparison"):
        monkeypatch.setattr(name, forbidden)
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, results = _three_datasets()
        state.stored, state.request = stored, stored.request
        before = _overview_snapshot(stored)
        section._rendering = True
        section._sync_overview_controls({})
        selected = _selected_overview(stored, results)["selected_peaks"]
        for key, peak in selected.items():
            section.peak_selects[key].value = peak
        section.response_choice.value = "response_precision"
        section._rendering = False
        section._render_overview()

        def downloads():
            response, = section.response_plot.select(pn.widgets.FileDownload)
            composed, = section.overview.select(pn.widgets.FileDownload)
            return response.callback().getvalue(), composed.callback().getvalue()

        original = downloads()
        section.dataset_positions["dataset-2"].value = 1
        reordered = downloads()
        assert all(a != b for a, b in zip(original, reordered))
        assert section.dataset_key.object.index('data-overview-dataset="dataset-2"') < section.dataset_key.object.index('data-overview-dataset="dataset-0"') < section.dataset_key.object.index('data-overview-dataset="dataset-1"')
        assert section._selected_overview_peaks() == selected
        section.dataset_positions["dataset-2"].value = 3
        assert downloads() == original
        assert _overview_snapshot(stored) == before
        section.dataset_checks.value = ["dataset-0"]
        section.dataset_positions["dataset-1"].value = 1
        assert section._dataset_order() == ("dataset-1", "dataset-0", "dataset-2")
        section.dataset_checks.value = []
        assert not any(select.disabled for select in section.dataset_positions.values())
    finally:
        state.close()
