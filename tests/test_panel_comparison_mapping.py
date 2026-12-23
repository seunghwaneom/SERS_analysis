"""Panel comparison mapping."""

from __future__ import annotations

from dataclasses import replace
from sers_core.comparison_plotting import comparison_peak_options
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from panel_comparison_fixtures import state, _overview_section, markup_renderer


def test_manual_mapping_and_independent_au_baseline_survive_refresh_and_visibility(
    state, markup_renderer,
):
    section, comparison, results = _overview_section(state, count=6)
    options = comparison_peak_options(comparison, results)
    baseline_widget = section.baseline_select
    assert baseline_widget.value is None
    assert set(value[0] for value in baseline_widget.options.values() if value) == {
        "dataset-1", "dataset-4"}
    # Same-metal selections are explicit, then an Ag member is added.
    for cohort in ("dataset-1", "dataset-4", "dataset-0"):
        section.peak_selects[cohort].value = options[cohort][0][0]
    chosen = {key: widget.value for key, widget in section.peak_selects.items() if widget.value}
    baseline = ("dataset-4", options["dataset-4"][0][0])
    before = len(markup_renderer)
    baseline_widget.value = baseline
    assert len(markup_renderer) > before
    latest = markup_renderer[-1][1]
    assert latest["selected_peaks"] == chosen
    assert (latest["baseline_cohort_id"], latest["baseline_peak"]) == baseline
    widgets = dict(section.peak_selects)
    section.dataset_checks.value = ["dataset-0"]
    section.reference_checks.value = []
    assert baseline_widget.value == baseline
    assert markup_renderer[-1][1]["baseline_cohort_id"] == "dataset-4"
    assert markup_renderer[-1][1]["voltage_domain"] == (0.0, 2.0)
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) == before
    assert section.baseline_select is baseline_widget and baseline_widget.value == baseline
    assert all(section.peak_selects[key] is widget for key, widget in widgets.items())
    assert {key: widget.value for key, widget in section.peak_selects.items() if widget.value} == chosen
    assert state.stored is comparison and not state.busy


def test_overview_cache_includes_domain_and_preserves_stale_baseline(
    state, monkeypatch, markup_renderer,
):
    from sers_core.ui_text import language, set_language

    section, comparison, results = _overview_section(state)
    baseline_widget = section.baseline_select
    baseline = next(value for value in baseline_widget.options.values() if value)
    baseline_widget.value = baseline
    old_key = section._overview_key
    # Change the full-domain input in place; identity alone cannot detect this.
    results["dataset-2"].region_results[0].fits[-2].voltage = -0.6
    region = results["dataset-2"].region_results[0]
    region.fits = (*region.fits, replace(
        region.fits[0], filepath="non-applied-reference.asc",
        voltage=-0.9, is_voltage_applied=False,
    ))
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) > before and section._overview_key != old_key
    assert markup_renderer[-1][1]["voltage_domain"] == (-0.6, 2.0)
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) == before
    original_language = language()
    try:
        set_language("ko" if original_language == "en" else "en")
        section.render()
        assert len(markup_renderer) > before
        assert section.baseline_select is baseline_widget and baseline_widget.value == baseline
    finally:
        set_language(original_language)
    options = comparison_peak_options(comparison, results)
    options[baseline[0]] = ()
    monkeypatch.setattr(comparison_module, "comparison_peak_options", lambda *_args: options)
    section.render()
    assert baseline_widget.value == baseline and baseline in baseline_widget.options.values()
    assert all(not any(part in label for part in baseline[1])
               for label, value in baseline_widget.options.items() if value == baseline)


def test_readable_peak_controls_keep_full_values_through_rename_and_missing_evidence(
    state, markup_renderer,
):
    from test_comparison_peak_labels import labelled_fixture

    comparison, results = labelled_fixture()
    state.request, state.stored = comparison.request, comparison
    section = ComparisonSection(state)
    options = comparison_peak_options(comparison, results)
    selected = options["dataset-0"][1][0]
    baseline = ("dataset-1", options["dataset-1"][0][0])
    section.peak_selects["dataset-0"].value = selected
    section.baseline_select.value = baseline
    for widget in [*section.peak_selects.values(), section.baseline_select]:
        assert len(widget.options) == 5
        assert all("candidate-" not in label and "component-" not in label
                   and "region-" not in label for label in widget.options)
    # Names can change without changing the selected identity or merging duplicate names.
    source = results["dataset-0"].region_results[0]
    source.final_decision = replace(source.final_decision, peak_names=("renamed", "renamed"))
    section.render()
    assert section.peak_selects["dataset-0"].value == selected
    assert any("renamed" in label for label in section.peak_selects["dataset-0"].options)
    assert section.baseline_select.value == baseline
    # Unavailable choices stay explicit, with full IDs retained as values only.
    for result in results.values():
        result.region_results = ()
    section._sync_overview_controls({})
    assert section.peak_selects["dataset-0"].value == selected
    assert section.baseline_select.value == baseline
    for widget in [section.peak_selects["dataset-0"], section.baseline_select]:
        assert all("candidate-" not in label and "region-" not in label for label in widget.options)
