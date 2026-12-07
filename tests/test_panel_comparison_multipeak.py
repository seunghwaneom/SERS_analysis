"""Additional cross-Region choices reach every plot and survive display refreshes."""

import panel as pn
import pytest

from sers_core.comparison_plotting import comparison_peak_options
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as module
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_multipeak import multipeak_fixture
from test_comparison_plotting import _selected_overview


def test_extra_peaks_preserved_across_regions_and_reset_with_comparison(monkeypatch):
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        calls = []
        monkeypatch.setattr(section, "_render_overview", lambda: calls.append(section._selected_overview_peaks()))
        stored, results = multipeak_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        section._rendering = False
        options = comparison_peak_options(stored, results)
        first, second, third = [key for key, _ in options["dataset-0"][:3]]
        other_region = options["dataset-0"][3][0]
        checks = section.extra_peak_checks["dataset-0"]
        assert not checks.visible
        section.peak_selects["dataset-0"].value = first
        assert checks.visible and list(checks.options.values()) == [key for key, _ in options["dataset-0"][1:]]
        checks.value = [second, third, other_region]
        assert calls[-1]["dataset-0"] == (first, second, third, other_region)
        baseline = section.baseline_select.value = ("dataset-1", options["dataset-1"][0][0])
        section.dataset_checks.value = ["dataset-1"]
        section.dataset_checks.value = ["dataset-0", "dataset-1"]
        section._rendering = True
        section._sync_overview_controls({"dataset-0": "Renamed"})
        section._rendering = False
        assert section.extra_peak_checks["dataset-0"] is checks
        assert checks.value == [second, third, other_region] and section.baseline_select.value == baseline
        # Changing the primary within the Region never repeats a selected component.
        section.peak_selects["dataset-0"].value = second
        assert checks.value == [third, other_region]
        assert calls[-1]["dataset-0"] == (second, third, other_region)
        section.peak_selects["dataset-0"].value = other_region
        assert checks.value == [third]
        assert calls[-1]["dataset-0"] == (other_region, third)
        assert first in checks.options.values()
        section.peak_selects["dataset-0"].value = None
        assert not checks.visible and "dataset-0" not in calls[-1]
        new_stored, _ = multipeak_fixture()
        state.stored, state.request = new_stored, new_stored.request
        section._rendering = True
        section._sync_overview_controls({})
        section._rendering = False
        assert section._selected_overview_peaks() == {}
    finally:
        state.close()


def test_multi_selection_updates_response_cache_table_and_download_without_refits(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Display selection must not reload or refit spectra")

    for name in ("sers_core.io.load_spectral_data", "sers_core.pipeline.run_analysis_on_records",
                 "sers_core.fitters.least_squares", "sers_core.multicohort_workflow.run_comparison"):
        monkeypatch.setattr(name, forbidden)
    renders = []
    real = module.build_comparison_response_panel

    def render(*args, **kwargs):
        renders.append(kwargs["selected_peaks"])
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "build_comparison_response_panel", render)
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, results = multipeak_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        choices = _selected_overview(stored, results)
        for cohort, key in choices["selected_peaks"].items():
            section.peak_selects[cohort].value = key
        section._sync_extra_peak_choices()
        section.response_choice.value = "first_difference_common"
        section._rendering = False
        monkeypatch.setattr(section, "_render_overview", section._render_response)
        section._render_response()
        download, = section.response_plot.select(pn.widgets.FileDownload)
        before = download.callback().getvalue()
        checks = section.extra_peak_checks["dataset-0"]
        checks.value = list(checks.options.values())
        assert len(renders) == 4
        assert len(renders[-1]["dataset-0"]) == 6
        section._render_response()
        assert len(renders) == 4
        html = " ".join(str(p.object) for p in section.response_plot.select(pn.pane.HTML))
        assert all(f"Peak {index}" in html for index in (1, 2, 3))
        assert all(f"Region {index}" in html for index in (1, 2))
        download, = section.response_plot.select(pn.widgets.FileDownload)
        assert download.callback().getvalue() != before
        section.response_choice.value = "slope_position_sd"
        html = " ".join(str(p.object) for p in section.response_plot.select(pn.pane.HTML))
        assert all(f"Peak {index}" in html for index in (1, 2, 3))
    finally:
        state.close()
