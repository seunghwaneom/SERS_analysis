"""Panel comparison profiles."""

from __future__ import annotations

import base64
import struct
from html import escape
import panel as pn
from sers_panel.sections import comparison as comparison_module
from panel_comparison_fixtures import state, _Attributes, _overview_section, _overview_pane, _overview_spy, markup_renderer


def test_overview_cards_render_only_the_requested_width_profiles(state, monkeypatch):
    calls = []
    real = comparison_module.build_dataset_comparison_panel

    def spy(comparison, results, panel, **kwargs):
        calls.append((panel, kwargs))
        return real(comparison, results, panel, **kwargs)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", spy)
    section, _comparison, _results = _overview_section(state)
    html = _overview_pane(section, "data-overview-figure")
    assert [item["data-overview-panel"] for item in _Attributes(html, "data-overview-panel").found] \
        == ["position", "shift", "spectrum"]
    assert "min-width" not in html and "overflow-x:auto" not in html
    assert "<picture" not in html and "<source " not in html
    profiles = comparison_module.OVERVIEW_PROFILE_WIDTHS
    assert html.count("<img ") == 3
    assert 'grid-column:1 / -1' in html
    assert "repeat(auto-fit, minmax(min(440px, 100%), 1fr))" in comparison_module.OVERVIEW_GRID_CSS
    assert "repeat(2, minmax(0, 1fr))" in comparison_module.OVERVIEW_GRID_CSS
    assert [(panel, options["width_in"]) for panel, options in calls] == [
        (panel, width) for panel in ("position", "shift", "spectrum")
        for width in (profiles[0] / 80,)
    ]
    assert all(options["show_spots"] is False for _panel, options in calls)
    assert all(options["caption"] == "brief" and options["tick_pt"] == 10.8
               for _panel, options in calls)
    images = _Attributes(html, "data-overview-width").found
    assert [int(image["data-overview-width"]) for image in images] == [profiles[0]] * 3
    for image in images:
        png = base64.b64decode(image["src"].split(",", 1)[1])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">I", png[16:20])[0] == round(
            int(image["data-overview-width"]) / 80 * comparison_module.OVERVIEW_DPI)
    css = comparison_module.OVERVIEW_GRID_CSS
    assert "container: sers-overview-card / inline-size" in css
    assert "display:none" not in css
    # A browser width update draws only changed bins; returning reuses exact PNGs.
    section.overview_picture.widths = {"position": 962, "shift": 962, "spectrum": 442}
    assert [(panel, options["width_in"]) for panel, options in calls[-3:]] == [
        ("position", 962 / 80), ("shift", 962 / 80), ("spectrum", 442 / 80)]
    section.overview_picture.widths = {"position": 844, "shift": 962, "spectrum": 442}
    assert len(calls) == 7 and calls[-1][0] == "position"
    section.overview_picture.widths = {}
    assert len(calls) == 7 and section.overview_picture.object == html
    # Definitions precede their images; there is one native method fold, closed by default.
    for panel in ("position", "shift", "spectrum"):
        card = html.split(f'data-overview-panel="{panel}"', 1)[1].split("</section>", 1)[0]
        assert card.index(f'data-overview-definition="{panel}"') < card.index("<img ")
    methods, = _Attributes(_overview_pane(section, "data-overview-caption"), "data-overview-methods").found
    assert "open" not in methods
    reasons = _overview_pane(section, "data-overview-reasons")
    if '<details' in reasons:
        assert "open" in _Attributes(reasons, "data-overview-reasons").found[0]
    assert len(section.overview.select(pn.widgets.FileDownload)) == 1


def test_overview_ladder_tick_minimum_and_transitions_include_grid_reflow():
    profiles = comparison_module.OVERVIEW_PROFILE_WIDTHS

    def ticks(card_width):
        lower = max(lower for lower in profiles if lower <= card_width)
        return comparison_module.OVERVIEW_TICK_PT * card_width / (72 * lower / 80)

    # Astra's supported card range, including both sides of every profile boundary.
    for width in range(300, 1093):
        assert 12 - 1e-12 <= ticks(width) <= 13.68 + 1e-12
    for lower in profiles[1:]:
        before, after = ticks(lower - 1), ticks(lower + 1)
        assert abs(before - after) / min(before, after) <= 0.15
    # 1059/1060/1061 viewport estimates from the existing chrome/grid geometry.
    # A reflow may skip profiles; the same size-change criterion still applies.
    for before, after in ((711, 712), (712, 348.5), (712, 713)):
        assert abs(ticks(before) - ticks(after)) / min(ticks(before), ticks(after)) <= 0.15


def test_overview_profile_settings_invalidate_existing_cache(state, monkeypatch, markup_renderer):
    section, _comparison, _results = _overview_section(state, count=1)
    assert len(markup_renderer) == 3
    section.render()
    assert len(markup_renderer) == 3
    for name, value in (
        ("OVERVIEW_PROFILE_WIDTHS", (*comparison_module.OVERVIEW_PROFILE_WIDTHS, 1096)),
        ("OVERVIEW_TICK_PT", 11.0), ("OVERVIEW_CAPTION", "full"),
        ("OVERVIEW_DPI", 100), ("OVERVIEW_HEIGHT_IN", 4.6),
    ):
        before = len(markup_renderer)
        monkeypatch.setattr(comparison_module, name, value)
        section.render()
        assert len(markup_renderer) == before + 3
        section.render()
        assert len(markup_renderer) == before + 3
    # One visible Shift remains a half card on the wide grid, with the same ladder.
    html = _overview_pane(section, "data-overview-figure")
    shift = html.split('data-overview-panel="shift"', 1)[1].split("</section>", 1)[0]
    assert "grid-column" not in shift
    assert len(_Attributes(shift, "data-overview-width").found) == 1


def test_overview_key_has_six_associated_fields_and_retains_hidden_state(state, markup_renderer):
    section, comparison, _results = _overview_section(state, count=6)
    fields = ("d", "marker", "molecule", "metal", "date", "state")

    def key_contract(hidden):
        html = section.dataset_key.object
        rows = _Attributes(html, "data-overview-dataset").found
        assert [row["data-overview-dataset"] for row in rows] == [
            entry.cohort_id for entry in comparison.request.cohorts]
        assert [row["aria-disabled"] for row in rows] == [
            str(entry.cohort_id in hidden).lower() for entry in comparison.request.cohorts]
        headers = _Attributes(html, "scope").found
        assert [header["id"] for header in headers] == [f"sers-key-{field}" for field in fields]
        cells = _Attributes(html, "headers").found
        assert len(cells) == 36
        for index, cell in enumerate(cells):
            field = fields[index % 6]
            assert cell["class"] == f"sers-key__{field}" and cell["headers"] == f"sers-key-{field}"
            assert cell["data-label"] and cell["role"] == "cell"
        return html

    original = key_contract(set())
    select = section.peak_selects["dataset-0"]
    choice = list(select.options.values())[1]
    select.value = choice
    section.dataset_checks.value = [f"dataset-{index}" for index in range(1, 6)]
    hidden = key_contract({"dataset-0"})
    assert 'style="color:var(--sers-muted);background:var(--sers-surface-alt);"' in hidden
    assert section.peak_selects["dataset-0"] is select and select.value == choice
    section.render()
    assert section.dataset_checks.value == [f"dataset-{index}" for index in range(1, 6)]
    section.dataset_checks.value = [f"dataset-{index}" for index in range(6)]
    assert key_contract(set()) == original
    assert section.peak_selects["dataset-0"] is select and select.value == choice
    assert comparison_module.OVERVIEW_KEY_CSS in section.dataset_key.stylesheets


def test_overview_key_discloses_unconfirmed_folder_metal(state, markup_renderer):
    from sers_core.comparison_plotting import UNCONFIRMED_METAL_FOOTNOTE
    from sers_core.ui_text import language, set_language

    previous = language()
    try:
        set_language("en")
        section, comparison, _results = _overview_section(state)
        html = section.dataset_key.object
        for entry in comparison.request.cohorts:
            if entry.metal_folder_label is not None:
                assert entry.metal_confirmed is False
                assert escape(entry.metal_folder_label + "\u2020") in html
        # Use the shared disclosure value rather than freezing its English prose.
        assert escape(UNCONFIRMED_METAL_FOOTNOTE) in html
        assert html.index(escape(UNCONFIRMED_METAL_FOOTNOTE)) > html.index("</table>")
        before = section.dataset_key.object
        section.dataset_checks.value = ["dataset-0"]
        assert escape(UNCONFIRMED_METAL_FOOTNOTE) in section.dataset_key.object
        assert section.dataset_key.object != before
    finally:
        set_language(previous)


def test_overview_spot_toggle_key_rows_and_notice_are_accessible(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, _results = _overview_section(state)
    assert section.show_spots.value is False
    before = section._overview_key
    section.show_spots.value = True
    assert section._overview_key != before and len(calls) == 2
    assert calls[-1][2]["show_spots"] is True
    assert 'data-overview-spots="true"' in section.spot_state.object
    assert 'data-overview-notice="1"' in section.overview_notice.object
    assert 'data-overview-methods="1"' in _overview_pane(section, "data-overview-caption")
    original = _Attributes(section.dataset_key.object, "data-overview-dataset").found
    assert [row["data-overview-dataset"] for row in original] == [
        entry.cohort_id for entry in comparison.request.cohorts]
    section.dataset_checks.value = ["dataset-0", "dataset-2"]
    hidden = _Attributes(section.dataset_key.object, "data-overview-dataset").found
    assert len(hidden) == len(original)
    assert [row["aria-disabled"] for row in hidden] == ["false", "true", "false"]
