"""Panel comparison tables."""

from __future__ import annotations

from dataclasses import replace
from html import escape
import panel as pn
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest
from sers_panel import theme
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.sections.comparison_intake import display_label
from test_multicohort_types import _cohort, _reference_row, _request_fixture
from panel_comparison_fixtures import state, saved, _figures, _WindowAttributes, _TableText


def test_all_quantity_tabs_render_lazily_and_keep_metal_groups(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    assert section.metal.options == ["Au", "Ag", "no metal folder"]
    for index in range(4):
        section.figure_tabs.active = index
        assert len(_figures(section.figure_columns[index])) == 1
        assert all(len(column) == 0 for i, column in enumerate(section.figure_columns) if i != index)
    section.metal.value = "Ag"
    assert len(_figures(section.figure_columns[3])) == 1


def test_comparison_headings_use_the_shared_heading_class(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    for pane in (
        section.run_layout()[0], section.summary, section.cohort_table,
        section.references, section.window_summary,
    ):
        assert pane.object.startswith('<h3 class="sers-heading">')
        assert theme.component_css() in pane.stylesheets


def test_comparison_prose_uses_ui_face_and_keeps_draft_paths_monospace(state, saved):
    reason = ["<blocked>"]
    section = ComparisonSection(state, blocked_reason=lambda: reason[0])
    for pane in (section.run_reason, section.run_layout()[2], section.figure_columns[0][0]):
        assert isinstance(pane, pn.pane.HTML)
        assert not isinstance(pane, pn.pane.Str)
        assert theme.PROSE_WRAP_CSS in pane.stylesheets
        assert theme.component_css() in pane.stylesheets
    assert section.run_reason.object == theme.prose_html(reason[0])
    reason[0] = ""
    section.render()
    assert section.run_reason.object == ""
    state.load(str(saved))
    assert isinstance(section.drafts[0], pn.pane.Str)


def test_comparison_figure_tabs_wrap_only_below_the_shared_breakpoint(state):
    section = ComparisonSection(state)
    css = comparison_module.FIGURE_TABS_WRAP_CSS
    assert css in section.figure_tabs.stylesheets
    assert f"@media (max-width: {theme.NARROW_BREAKPOINT_PX - 1}px)" in css
    assert ":host(.bk-above) .bk-headers-wrapper" in css
    assert "flex-wrap: wrap" in css
    assert "white-space: normal" in css
    assert section.figure_tabs.active == 0
    assert len(section.figure_tabs) == 4
    assert section.molecule in section.figure_tabs[3].select(pn.widgets.Select)


def test_failed_load_preserves_published_store(state, saved, tmp_path):
    section = ComparisonSection(state)
    state.load(str(saved))
    stored = state.stored
    section.load_path.value = str(tmp_path / "missing")
    section.load_button.clicks += 1
    assert state.stored is stored
    assert 'role="alert"' in section.notice.object


def test_building_state_does_not_start_polling_without_document(state):
    state.start_polling()
    assert state._periodic is None


def test_legacy_store_is_never_relabelled_as_shared_window(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.policy == "cohort_selected_region"
    assert rendered.items == {}


def test_new_store_displays_actual_common_bounds_from_immutable_audit(state, tmp_path):
    from test_multicohort_store import _shared_store

    store = _shared_store(tmp_path)
    section = ComparisonSection(state)
    state.load(str(store.root))
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.policy == "molecule_selected_region_intersection"
    assert set(rendered.items) == {"first", "second"}
    for item in rendered.items.values():
        assert float(item["data-common-lower"]) == 2220.0
        assert float(item["data-common-upper"]) == 2270.0
    assert state.stored is not None
    assert state.stored.comparison_windows["first"]["contributors"] == ("first", "second")


def test_unavailable_intersection_and_reference_remain_explicit(state):
    from types import MappingProxyType

    request = _request_fixture()
    reference = replace(_reference_row(), c_cm1=None, c_se_cm1=None, a=None, a_se=None,
                        reason="unsupported_native_coverage")
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": None, "unavailable_reason": "empty_intersection",
        "contributors": ("resolved",), "excluded_items": (
            MappingProxyType({"item_id": "blocked", "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    state.request = request
    state.stored = StoredComparison(request, (), {}, {"ref-bn-ocv": (reference,)},
                                    MappingProxyType({"ref-bn-ocv": audit}))
    section = ComparisonSection(state)
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.items["ref-bn-ocv"]["data-unavailable-reason"] == "empty_intersection"
    assert "data-common-lower" not in rendered.items["ref-bn-ocv"]
    assert "unsupported_native_coverage" in section.references.object
    assert "blocked" in section.window_note.object
    assert "needs_analyst_decision" in section.window_note.object


def test_results_tables_show_friendly_labels_and_keep_raw_ids_traceable(state):
    from types import MappingProxyType

    shown, held = "0123456789abcdef", "fedcba9876543210"
    cohort = _cohort(cohort_id=f"20260804|Au|BN EG|{shown}")
    blocked = _cohort(cohort_id=f"20260805|Au|BN EG|{held}", date="20260805",
                      member_paths=("SPOTB1/bn -0.1V.asc",))
    request = ComparisonRequest("panel-test", "profile", (cohort, blocked))
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": (2220.0, 2270.0), "unavailable_reason": None,
        "contributors": (cohort.cohort_id,), "excluded_items": (
            MappingProxyType({"item_id": blocked.cohort_id, "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    state.request = request
    state.stored = StoredComparison(request, (), {}, {},
                                    MappingProxyType({cohort.cohort_id: audit}))
    section = ComparisonSection(state)
    table = _TableText(section.cohort_table.object)
    window = _TableText(section.window_note.object)
    for rendered in (table, window):
        assert display_label(cohort) in rendered.visible
        assert display_label(blocked) in rendered.visible
        assert shown not in rendered.visible
        assert held not in rendered.visible
        assert cohort.cohort_id in rendered.titles
        assert blocked.cohort_id in rendered.titles
    # Machine-readable ids are unchanged.
    assert f'data-cohort-id="{escape(cohort.cohort_id, quote=True)}"' in section.cohort_table.object
    assert set(_WindowAttributes(section.window_note.object).items) == {cohort.cohort_id}


def test_legacy_saved_ids_render_with_friendly_labels(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    request = state.stored.request
    table = _TableText(section.cohort_table.object)
    for entry in request.cohorts:
        assert entry.cohort_id.endswith("|NO_SERIES_FOLDER")
        assert display_label(entry) in table.visible
        assert entry.cohort_id not in table.visible
        assert entry.cohort_id in table.titles
    reference = request.references[0]
    assert display_label(reference) in section.references.object
    assert f'title="{escape(reference.reference_id, quote=True)}"' in section.references.object
