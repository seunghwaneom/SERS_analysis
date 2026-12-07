"""Full-spectrum Panel selectors and exports replay stored observations only."""

import base64

import panel as pn
import pytest

from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as module
from test_comparison_full_spectrum import full_spectrum_fixture


@pytest.mark.parametrize("panel", ["shape_full", "shape_full_mean"])
def test_full_spectrum_selector_download_cache_without_peak_selection(monkeypatch, panel):
    calls = []
    original = module.build_comparison_response_panel

    def render(*args, **kwargs):
        fig, ledger = original(*args, **kwargs)
        calls.append((kwargs["width_in"], ledger))
        return fig, ledger

    def forbidden(*args, **kwargs):
        pytest.fail("Full-spectrum display must not reload raw data or refit")

    monkeypatch.setattr(module, "build_comparison_response_panel", render)
    for name in ("sers_core.io.load_spectral_data", "sers_core.pipeline.run_analysis_on_records",
                 "sers_core.fitters.least_squares"):
        monkeypatch.setattr(name, forbidden)
    state = ComparisonState()
    try:
        section = module.ComparisonSection(state)
        saved, _ = full_spectrum_fixture()
        state.stored, state.request = saved, saved.request
        section._rendering = True
        section._sync_overview_controls({})
        for selector in section.peak_selects.values():
            selector.value = None
        section.response_choice.value = panel
        section._rendering = False
        section._render_response()
        assert [width for width, _ in calls] == [3.75, 11.0]
        assert all(sum(r["kind"].startswith("full_spectrum_") and r["kind"] != "full_spectrum_source"
                       for r in ledger) >= 2 for _, ledger in calls)
        html = "".join(str(p.object) for p in section.response_plot.select(pn.pane.HTML))
        assert f'data-response-panel="{panel}"' in html
        download, = section.response_plot.select(pn.widgets.FileDownload)
        png = download.callback().getvalue()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert base64.b64decode(download.data.split(",", 1)[1]) == png
        section._render_response()
        assert len(calls) == 2
        assert download.filename == f"comparison-{panel}.png"
    finally:
        state.close()
