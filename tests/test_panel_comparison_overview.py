"""Panel comparison overview."""

from __future__ import annotations

from dataclasses import replace
import panel as pn
from sers_core.comparison_plotting import build_dataset_comparison_figure, comparison_peak_options
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_plotting import _overview_fixture
from panel_comparison_fixtures import state, saved, _Attributes, _overview_section, _overview_pane, _overview_caption, _overview_spy


def test_overview_is_the_default_surface_with_every_dataset_and_all_local_components(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, results = _overview_section(state)
    objects = [id(item) for item in section.results_layout().objects]
    assert objects.index(id(section.summary)) < objects.index(id(section.overview_controls)) \
        < objects.index(id(section.overview)) < objects.index(id(section.detail_card)) \
        < objects.index(id(section.cohort_table)) < objects.index(id(section.folder_plots)) == len(objects) - 1
    assert section.detail_card.collapsed and section.named_peak_card.collapsed and section.folder_plots.collapsed
    assert section.figure_tabs in section.detail_card.select(pn.Tabs)
    assert section.view_controls in section.detail_card.objects
    # Three metal folder groups gate the per-metal figure; the overview shows every dataset.
    assert len(section.metal.options) == 3
    assert section.overview_controls.visible and section.peak_card.collapsed
    assert not section.dataset_checks.inline and not section.reference_checks.inline
    assert list(section.dataset_checks.options.values()) == list(section.dataset_checks.value) \
        == ["dataset-0", "dataset-1", "dataset-2"]
    assert section.reference_checks.visible is False and section.reference_checks.value == []
    assert 'data-overview-references="0"' in section.reference_note.object
    assert set(section.peak_selects) == set(results)
    options = comparison_peak_options(comparison, results)
    for cohort_id, select in section.peak_selects.items():
        assert select.value is None
        assert list(select.options.values()) == [None, *[key for key, _label in options[cohort_id]]]
    assert len(calls) == 1 and calls[0][0] is comparison and calls[0][1] == results
    assert calls[0][2] == {"visible_cohort_ids": ("dataset-0", "dataset-1", "dataset-2"),
                           "selected_peaks": {}, "visible_reference_ids": (), "show_spots": False,
                           "baseline_cohort_id": None, "baseline_peak": None,
                           "voltage_domain": (0.0, 2.0)}
    caption = _overview_caption(section)
    assert (caption["data-visible"], caption["data-total"], caption["data-references"]) == ("3", "3", "0")
    assert 'data-overview-figure="1"' in _overview_pane(section, "data-overview-figure")
    # Every withheld series reason reaches the page, keyed to its dataset and panel.
    _figure, rows = build_dataset_comparison_figure(comparison, results)
    expected = {(row["cohort"], row["panel"], row["reason"]) for row in rows if row["kind"] == "unavailable"}
    found = _Attributes(_overview_pane(section, "data-overview-reasons"), "data-reason").found
    assert {(item["data-cohort-id"], item["data-panel"], item["data-reason"]) for item in found} == expected


def test_overview_choices_change_only_the_display_and_survive_an_ordinary_refresh(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, _results = _overview_section(state)
    untouched = (section.summary.object, section.cohort_table.object, section.metal.value,
                 section.figure_tabs.active)
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    assert len(calls) == 2 and calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    assert calls[-1][2]["visible_cohort_ids"] == ("dataset-0", "dataset-1", "dataset-2")
    # Hiding a dataset keeps its choice; the redraw never reselects it.
    section.dataset_checks.value = ["dataset-2", "dataset-0"]
    assert len(calls) == 3 and calls[-1][2]["visible_cohort_ids"] == ("dataset-0", "dataset-2")
    assert select.value == key and calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    assert _overview_caption(section)["data-visible"] == "2"
    # Explicit empty is a choice, not a fallback to all.
    section.dataset_checks.value = []
    assert len(calls) == 4 and calls[-1][2]["visible_cohort_ids"] == ()
    assert _overview_caption(section)["data-visible"] == "0"
    assert 'data-overview-figure="1"' in _overview_pane(section, "data-overview-figure")
    # An ordinary refresh keeps every widget and choice and draws nothing again.
    section.render()
    assert len(calls) == 4
    assert section.dataset_checks.value == [] and section.peak_selects["dataset-1"] is select
    assert select.value == key
    section.dataset_checks.value = ["dataset-0", "dataset-1", "dataset-2"]
    assert len(calls) == 4  # This exact evidence was already drawn before hiding datasets.
    assert section._selected_overview_peaks() == {"dataset-1": key}
    assert _overview_caption(section)["data-visible"] == "3"
    section.dataset_checks.value = []
    assert state.stored is comparison and not state.busy
    assert (section.summary.object, section.cohort_table.object, section.metal.value,
            section.figure_tabs.active) == untouched
    # A genuinely new comparison resets to every dataset and all local components.
    other, _other_results = _overview_fixture(2)
    state.request, state.stored = other.request, other
    section.render()
    assert calls[-1][0] is other
    assert section.dataset_checks.value == ["dataset-0", "dataset-1"]
    assert set(section.peak_selects) == {"dataset-0", "dataset-1"}
    assert all(item.value is None for item in section.peak_selects.values())


def test_reference_visibility_is_independent_and_missing_stored_evidence_is_readable(
    state, saved, monkeypatch,
):
    calls = _overview_spy(monkeypatch)
    section = ComparisonSection(state)
    assert section.overview_controls.visible is False and calls == []
    assert [pane for pane in section.overview.select(pn.pane.HTML)
            if "data-overview-figure" in str(pane.object)] == []
    state.load(str(saved))
    stored = state.stored
    cohorts = [entry.cohort_id for entry in stored.request.cohorts]
    references = [entry.reference_id for entry in stored.request.references]
    assert section.overview_controls.visible and section.reference_checks.visible
    assert list(section.reference_checks.options.values()) == list(section.reference_checks.value) == references
    assert calls[-1][2] == {"visible_cohort_ids": tuple(cohorts), "selected_peaks": {},
                            "visible_reference_ids": tuple(references), "show_spots": False,
                            "baseline_cohort_id": None, "baseline_peak": None,
                            "voltage_domain": None}
    caption = _overview_caption(section)
    assert (caption["data-visible"], caption["data-total"], caption["data-references"],
            caption["data-reference-rows"]) == ("2", "2", "2", "1")
    section.reference_checks.value = [references[1]]
    assert calls[-1][2]["visible_reference_ids"] == (references[1],)
    assert calls[-1][2]["visible_cohort_ids"] == tuple(cohorts)
    assert _overview_caption(section)["data-reference-rows"] == "0"
    section.dataset_checks.value = [cohorts[0]]
    assert calls[-1][2]["visible_cohort_ids"] == (cohorts[0],)
    assert calls[-1][2]["visible_reference_ids"] == (references[1],)
    # Without stored fitted centres there is no empty control: each dataset says why.
    assert section.peak_selects == {}
    notes = _Attributes("".join(str(pane.object) for pane in section.peak_controls.objects),
                        "data-peak-control").found
    assert [note["data-cohort-id"] for note in notes] == cohorts
    assert all(note["data-peak-control"] == "unavailable" for note in notes)
    reasons = _Attributes(_overview_pane(section, "data-overview-reasons"), "data-reason").found
    assert any(item["data-cohort-id"] == cohorts[0] and item["data-reason"].startswith("unpaired:")
               for item in reasons)
    assert any(item["data-cohort-id"] == references[1]
               and item["data-reason"].startswith("missing_reference_rows") for item in reasons)


def test_overview_cache_tracks_published_results_full_peak_identity_and_language(state, monkeypatch):
    from sers_core.ui_text import language, set_language

    calls = _overview_spy(monkeypatch)
    section, comparison, results = _overview_section(state)
    published = dict(results)
    monkeypatch.setattr(ComparisonState, "folder_results", property(lambda _self: dict(published)))
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    section.dataset_checks.value = ["dataset-0"]
    before = len(calls)
    section.render()
    assert len(calls) == before
    # Replacing a published result redraws without resetting visibility or local choice.
    published["dataset-0"] = replace(published["dataset-0"])
    section.render()
    assert len(calls) == before + 1
    assert section.dataset_checks.value == ["dataset-0"]
    assert section.peak_selects["dataset-1"].value == key
    original_language = language()
    try:
        set_language("ko" if original_language == "en" else "en")
        section.render()
        assert len(calls) == before + 2
        assert calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    finally:
        set_language(original_language)
    assert state.stored is comparison


def test_stale_local_peak_is_preserved_and_explained_instead_of_selecting_all(state, monkeypatch):
    section, comparison, results = _overview_section(state)
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    options = comparison_peak_options(comparison, results)
    # The stored option list changed while this same comparison remains displayed.
    options["dataset-1"] = ((("region", "other-candidate", "other-component"), "Other stored peak"),)
    monkeypatch.setattr(comparison_module, "comparison_peak_options", lambda *_args: options)
    section.render()
    assert section.peak_selects["dataset-1"].value == key
    assert key in section.peak_selects["dataset-1"].options.values()
    assert section._overview_key[5] == (("dataset-1", key),)
    options["dataset-1"] = ()
    section.render()
    assert section.peak_selects["dataset-1"].value == key
    assert section._overview_key[5] == (("dataset-1", key),)
