"""Panel comparison downloads."""

from __future__ import annotations

from dataclasses import replace
import panel as pn
import pytest
from sers_core import multicohort_workflow as lifecycle
from sers_panel.app import build_app
from sers_panel.sections import comparison as comparison_module
from sers_panel.state import SessionState
from panel_comparison_fixtures import state, _overview_section, markup_renderer


def test_compared_folder_gallery_receives_full_union_domain(state, monkeypatch, markup_renderer):
    import sers_core.preview_views as previews

    selections = []
    monkeypatch.setattr(previews, "gallery_preview",
                        lambda registry, selection: (selections.append(selection) or b"png", ""))
    section, _comparison, results = _overview_section(state)
    section.folder_plots.collapsed = False
    results["dataset-2"].region_results[0].fits[-2].voltage = -0.6
    section.render()
    gallery = section.folder_gallery
    for cohort in ("dataset-0", "dataset-1"):
        gallery.folder_select.value = cohort
        target = None
        # The available category key comes from the existing result-tab registry.
        for category in gallery.category_select.options.values():
            gallery.category_select.value = category
            target = next((value for value in gallery.figure_select.options.values()
                           if value.endswith("|voltage-set-mean")), None)
            if target:
                gallery.figure_select.value = target
                break
        assert target is not None
        assert selections[-1].voltage_domain == (-0.6, 2.0)
        assert all(label.endswith("mV") for label, value in gallery.voltage_select.options.items()
                   if value is not None)
    section.dataset_checks.value = ["dataset-0"]
    assert gallery.voltage_domain == (-0.6, 2.0)
    assert markup_renderer[-1][1]["voltage_domain"] == selections[-1].voltage_domain


def test_build_app_saved_multiregion_controls_and_download_use_identical_inputs(
    monkeypatch, tmp_path,
):
    from test_comparison_plot_evidence import _fixture, _store

    result, entry = _fixture(multiple=True)
    # Synthetic archived voltage-set fits exercise actual native overlay curves.
    result.region_results = tuple(replace(
        region, fits=tuple(replace(fit, fit_strategy="global_voltage_set")
                           if fit.is_voltage_applied else fit for fit in region.fits))
        for region in result.region_results)
    store, _result, entry = _store(tmp_path / "saved-gallery", result, entry)
    monkeypatch.setattr(comparison_module, "OVERVIEW_PROFILE_WIDTHS", (300, 844))
    monkeypatch.setattr(lifecycle, "run_comparison",
                        lambda *_a, **_k: pytest.fail("Saved controls must not fit"))
    panel_calls, download_calls = [], []
    real_panel = comparison_module.build_dataset_comparison_panel
    real_download = comparison_module.build_dataset_comparison_figure

    def panel(stored, results, name, **options):
        figure, rows = real_panel(stored, results, name, **options)
        if name == "spectrum" and options["selected_peaks"]:
            facets = [axis for axis in figure.axes if axis.get_label() == "spectrum"]
            assert facets and all(axis.get_ylim() == (0.0, 1.0) for axis in facets)
            assert all(any(line.get_linestyle() == "-" for line in axis.lines)
                       and any(line.get_linestyle() == "--" for line in axis.lines)
                       for axis in facets)
        panel_calls.append((name, options, rows))
        return figure, rows

    def download(stored, results, **options):
        download_calls.append(options)
        return real_download(stored, results, **options)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", panel)
    monkeypatch.setattr(comparison_module, "build_dataset_comparison_figure", download)
    session = SessionState()
    app = build_app(session)
    section = app.comparison
    try:
        app.comparison_intake.mode.value = "multiple"
        section.load_path.value = str(store.root)
        section.load_button.clicks += 1
        assert app.navigator.current == "potential" and section.state.saved
        select = section.peak_selects[entry.cohort_id]
        keys = [value for value in select.options.values() if value]
        assert len({key[0] for key in keys}) == 2
        select.value = keys[-1]
        section.baseline_select.value = (entry.cohort_id, keys[0])
        section.show_spots.value = True
        section.render()
        final = panel_calls[-1][1]
        assert final["selected_peaks"] == {entry.cohort_id: keys[-1]}
        assert final["baseline_peak"] == keys[0]
        assert final["voltage_domain"] == (0.0, 2.0)
        assert section.peak_selects[entry.cohort_id] is select
        downloads = section.overview.select(pn.widgets.FileDownload)
        assert len(downloads) == 1
        assert downloads[0].callback().read().startswith(b"\x89PNG\r\n\x1a\n")
        assert download_calls[-1] == {key: final[key] for key in (
            "visible_cohort_ids", "selected_peaks", "visible_reference_ids", "show_spots",
            "baseline_cohort_id", "baseline_peak", "voltage_domain")}
        assert {name for name, _options, _rows in panel_calls} == {"position", "shift", "spectrum"}
        assert len(section.figure_tabs) == 4
    finally:
        app.comparison_intake.close()
        section.state.close()
        session.close()
