"""Panel comparison audit."""

from __future__ import annotations

import panel as pn
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest
from sers_panel.sections.comparison import ComparisonSection
from test_multicohort_types import _cohort
from panel_comparison_fixtures import state, saved, _WindowAttributes, _TableText, _Attributes, _caption


def test_results_come_before_folded_audit_and_counts_match_the_store(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    results = section.results_layout()
    assert [id(item) for item in results.objects] == [id(item) for item in (
        section.saved_banner, section.stale_banner, section.notice, section.summary,
        section.overview_controls, section.overview, section.response_card,
        section.cn_local.card,
        section.detail_card, section.named_peak_card,
        section.cohort_table, section.references,
        section.window_summary, section.window_details, section.record_card,
        section.folder_plots,
    )]
    # The overview is the open result surface; the per-metal views, the named-peak
    # figure and the single-folder plots stay present but folded below it.
    assert not section.response_card.collapsed
    assert section.detail_card.collapsed and section.named_peak_card.collapsed
    assert section.folder_plots.collapsed
    assert [id(item) for item in section.detail_card.objects] == [id(section.view_controls), id(section.figure_tabs)]
    # Long audit content stays present, folded, and the banner stays on top.
    assert section.window_details.collapsed and section.record_card.collapsed
    assert [id(item) for item in section.window_details.objects] == [id(section.window_note)]
    assert [id(item) for item in section.record_card.objects] == [id(section.full_record), id(section.drafts)]
    assert len(section.drafts) == 2
    assert 'role="status"' in section.saved_banner.object
    stored = state.stored
    counts, = _Attributes(section.summary.object, "data-shown").found
    shown = sum(entry.cohort_id in stored.cohorts for entry in stored.request.cohorts)
    assert (int(counts["data-shown"]), int(counts["data-not-shown"]), int(counts["data-reference-rows"])) == (
        shown, len(stored.request.cohorts) - shown, sum(len(rows) for rows in stored.references.values()),
    ) == (1, 1, 1)


def test_common_window_summary_is_per_molecule_with_exact_bounds_and_ids_folded(state):
    from types import MappingProxyType

    first = _cohort(cohort_id="20260804|Au|BN EG|0123456789abcdef")
    second = _cohort(cohort_id="20260806|Au|BN EG|fedcba9876543210", date="20260806",
                     member_paths=("SPOTC1/bn -0.1V.asc",))
    blocked = _cohort(cohort_id="20260805|Au|BN EG|00112233aabbccdd", date="20260805",
                      member_paths=("SPOTB1/bn -0.1V.asc",))
    lower, upper = 2220.123456789, 2270.5
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": (lower, upper), "unavailable_reason": None,
        "contributors": (first.cohort_id, second.cohort_id), "excluded_items": (
            MappingProxyType({"item_id": blocked.cohort_id, "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    request = ComparisonRequest("panel-test", "profile", (first, second, blocked))
    state.request = request
    state.stored = StoredComparison(request, (), {}, {}, MappingProxyType({
        first.cohort_id: audit, second.cohort_id: audit,
    }))
    section = ComparisonSection(state)
    row, = _Attributes(section.window_summary.object, "data-molecule").found
    assert (row["data-molecule"], row["data-participant-count"], row["data-excluded-count"]) == ("BN EG", "2", "1")
    # The summary shows the stored bounds at full precision and carries no item ids.
    assert str(lower) in _TableText(section.window_summary.object).visible
    detail = _TableText(section.window_note.object)
    for item in (first, second, blocked):
        assert item.cohort_id not in section.window_summary.object
        assert any(item.cohort_id in title for title in detail.titles)
    assert {float(item["data-common-lower"]) for item in
            _WindowAttributes(section.window_note.object).items.values()} == {lower}
    assert str(lower) in section.full_record.object


def test_molecule_choice_is_scoped_to_side_by_side_and_never_changes_membership(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    stored = state.stored
    assert section.metal in section.view_controls.select(pn.widgets.Select)
    assert section.molecule not in section.view_controls.select(pn.widgets.Select)
    assert section.molecule in section.figure_tabs[3].select(pn.widgets.Select)
    assert all(section.molecule not in section.figure_tabs[index].select(pn.widgets.Select)
               for index in range(3))
    quantities = []
    for index in range(3):
        section.figure_tabs.active = index
        caption = _caption(section.figure_columns[index])
        assert (caption["data-figure-scope"], caption["data-metal"]) == ("all-molecules", section.metal.value)
        quantities.append(caption["data-quantity"])
    # C and the model centre stay separately labelled quantities.
    assert len(set(quantities)) == 3
    records = (section.summary.object, section.cohort_table.object, section.window_summary.object,
               section.window_note.object, section.full_record.object)
    section.figure_tabs.active = 3
    assert len(section.molecule.options) == 2
    for molecule in section.molecule.options:
        section.molecule.value = molecule
        caption = _caption(section.figure_columns[3])
        assert (caption["data-figure-scope"], caption["data-molecule"]) == ("selected-molecule", molecule)
        assert state.stored is stored
        assert (section.summary.object, section.cohort_table.object, section.window_summary.object,
                section.window_note.object, section.full_record.object) == records
    section.figure_tabs.active = 0
    assert _caption(section.figure_columns[0])["data-figure-scope"] == "all-molecules"


def test_missing_references_are_stated_instead_of_left_blank(state):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    state.request = request
    state.stored = StoredComparison(request, (), {}, {})
    section = ComparisonSection(state)
    assert section.figure_tabs.active == 0
    assert _caption(section.figure_columns[0])["data-reference-rows"] == "0"
    marker, = _Attributes(section.references.object, "data-reference-rows").found
    assert marker["data-reference-rows"] == "0"
    assert "<li" not in section.references.object
    counts, = _Attributes(section.summary.object, "data-shown").found
    assert (counts["data-shown"], counts["data-not-shown"], counts["data-reference-rows"]) == ("0", "1", "0")
