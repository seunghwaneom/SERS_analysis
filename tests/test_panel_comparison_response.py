"""Comparison response controls render stored evidence and download identical pixels."""

import base64
from dataclasses import replace

import panel as pn
import pytest
from matplotlib.text import Text

from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as module
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_peak_labels import labelled_fixture
from test_comparison_plotting import _selected_overview
from test_comparison_response_plotting import response_fixture


def test_warn_comparison_shows_values_and_warning_details_in_both_views():
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, results = response_fixture()
        for result in results.values():
            region = result.region_results[0]
            region.fits = tuple(replace(fit, warnings=("component_identity_ambiguous",)) for fit in region.fits)
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        choices = _selected_overview(stored, results)
        for key, peak in choices["selected_peaks"].items():
            section.peak_selects[key].value = peak
        section.response_choice.value = "response_full_overlay"
        section._rendering = False
        section._render_overview()
        section._render_response()
        overview = "".join(str(pane.object) for pane in section.overview.select(pn.pane.HTML))
        response = "".join(str(pane.object) for pane in section.response_plot.select(pn.pane.HTML))
        assert 'data-overview-reasons="0"' in overview
        assert 'data-overview-warnings="2"' in overview
        assert response.count('data-response-warning="1"') == 2
        for html in (overview, response):
            assert "WARN" in html and "component_identity_ambiguous" in html
            assert "centres_withheld" not in html
            assert "Every displayed dataset needs an available selected peak" not in html
    finally:
        state.close()


@pytest.mark.parametrize("panel", ["shape_fitted", "shape_stacking", "first_difference_common", "response_full_overlay", "response_common_overlay", "response_absolute_full_overlay", "response_absolute_common_overlay", "response_precision_common_range", "slope_spot_sd", "slope_position_sd", "relative_force_constant", "relative_force_constant_rate"])
def test_response_selector_cache_download_and_missing_evidence(monkeypatch, panel):
    calls = []
    real = module.build_comparison_response_panel

    def render(*args, **kwargs):
        calls.append((args[2], kwargs))
        return real(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Response display cannot reload or fit spectra")

    monkeypatch.setattr(module, "build_comparison_response_panel", render)
    for name in ("sers_core.io.load_spectral_data", "sers_core.pipeline.run_analysis_on_records",
                 "sers_core.fitters.least_squares", "sers_core.multicohort_workflow.run_comparison"):
        monkeypatch.setattr(name, forbidden)
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        assert not section.baseline_select.visible
        assert set(module.RESPONSE_OVERLAYS).issubset(section.response_choice.options.values())
        assert not section.response_card.visible and calls == []
        stored, results = response_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        choices = _selected_overview(stored, results)
        for key, peak in choices["selected_peaks"].items():
            section.peak_selects[key].value = peak
        section.baseline_select.value = choices["baseline_cohort_id"], choices["baseline_peak"]
        section._rendering = False
        section._render_response()
        assert section.response_card.visible
        assert [kw["width_in"] for _, kw in calls] == [3.75, 11]
        section._render_response()
        assert len(calls) == 2
        section.response_choice.value = panel
        assert len(calls) == 4
        assert calls[-1][1]["selected_peaks"] == choices["selected_peaks"]
        assert calls[-1][1]["visible_cohort_ids"] == ("dataset-0", "dataset-1")
        html = "".join(str(pane.object) for pane in section.response_plot.select(pn.pane.HTML))
        assert f'data-response-panel="{panel}"' in html
        if panel == "response_precision_common_range":
            assert "response_precision" in section.response_choice.options.values()
            assert "Common potential range: -200 to 100 mV" in html
        if panel == "first_difference_common":
            assert "Interval (mV)" in html and "SD (cm⁻¹)" in html
        if panel == "relative_force_constant":
            assert "data-force-constant-summary" in html
            assert html.count("<td>1.000000</td>") == 2
            assert "κ (1)" in html and "ν(0) (cm⁻¹)" in html
            assert "κ SD (fixed ν₀)" in html and "SD basis" in html
        if panel == "relative_force_constant_rate":
            assert "data-force-rate-summary" in html
            assert "dκ/dV (V⁻¹)" in html and "SD (V⁻¹)" in html
            assert "100 × dκ/dV (%/V)" in html and "SD basis" in html
            assert "<td>-200 to 100</td><td>7</td>" in html
            assert "<td>-200 to 100</td><td>4</td>" in html
        if panel == "slope_position_sd":
            assert "data-reproducibility-summary" in html
            assert "Slope SD (cm⁻¹ V⁻¹)" in html and "Mean Position SD (cm⁻¹)" in html
            assert "Potential (mV)" in html and "SPOT n" in html
            assert "Full range (mV)" in html and "Measured K" in html
            assert "<td>-200 to 100</td><td>7</td><td>7</td>" in html
            assert "<td>-200 to 100</td><td>4</td><td>4</td>" in html
            assert "Common K" not in html
        download, = section.response_plot.select(pn.widgets.FileDownload)
        data = download.callback().getvalue()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        if panel == "shape_stacking":
            assert int.from_bytes(data[16:20], "big") == 4.0 * module.OVERVIEW_DPI
            assert "max-width:480px" in html
        assert download.embed and base64.b64decode(download.data.split(",", 1)[1]) == data
        assert download.callback().getvalue() == data and len(calls) == 4
        section.response_choice.value = "shape_map"
        section.response_choice.value = panel
        assert len(calls) == 4
        revisited, = section.response_plot.select(pn.widgets.FileDownload)
        assert revisited.callback().getvalue() == data
        # Same full key, but absent selection must invalidate the rendered evidence.
        section._rendering = True
        section.peak_selects["dataset-0"].value = None
        section._rendering = False
        section._render_response()
        assert len(calls) == 6
        html = "".join(str(pane.object) for pane in section.response_plot.select(pn.pane.HTML))
        assert ("select an explicit Region/candidate/component" if panel in ("shape_fitted", "shape_stacking", "relative_force_constant", "relative_force_constant_rate") else
                "No common measured intervals" if panel == "first_difference_common" else
                "Every displayed dataset needs an available selected peak") in html
        if panel == "response_precision_common_range":
            section.dataset_checks.value = []
            section._render_response()
            assert section.response_plot.objects
        state.stored = None
        section._render_response()
        assert not section.response_card.visible and not section.response_plot.objects
    finally:
        state.close()


def test_peak_name_change_invalidates_response_pixels_without_changing_selection(monkeypatch):
    labels = []
    real = module.build_comparison_response_panel

    def render(*args, **kwargs):
        figure, ledger = real(*args, **kwargs)
        labels.append(" ".join(" ".join(text.get_text().split()) for text in figure.findobj(Text)))
        return figure, ledger

    monkeypatch.setattr(module, "build_comparison_response_panel", render)
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, results = labelled_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section.response_choice.value = "response_common_overlay"
        section._sync_overview_controls({})
        choices = _selected_overview(stored, results)
        for key, peak in choices["selected_peaks"].items():
            section.peak_selects[key].value = peak
        section.baseline_select.value = choices["baseline_cohort_id"], choices["baseline_peak"]
        section._rendering = False
        section._render_response()
        old_download, = section.response_plot.select(pn.widgets.FileDownload)
        old_pixels = old_download.callback().getvalue()
        assert len(labels) == 2 and all("CN" in text for text in labels)

        region = results["dataset-0"].region_results[0]
        region.final_decision = replace(region.final_decision, peak_names=("Ring low", "Ring high"))
        section._render_response()

        assert len(labels) == 4 and all("Ring low" in text for text in labels[-2:])
        download, = section.response_plot.select(pn.widgets.FileDownload)
        assert download.callback().getvalue() != old_pixels
        assert {key: control.value for key, control in section.peak_selects.items()} == choices["selected_peaks"]
        section._render_response()
        assert len(labels) == 4
    finally:
        state.close()
