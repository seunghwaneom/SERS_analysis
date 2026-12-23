"""Panel app saved status."""

from __future__ import annotations

from types import SimpleNamespace
import panel as pn
import pytest
from sers_panel import theme
from sers_panel.app import build_app
from sers_panel.state import SessionState
from panel_app_fixtures import session, shell


def test_step_footer_next_is_secondary_so_the_step_action_is_the_one_primary(session):
    app = build_app(session)
    assert app.navigator.next_button.color == "default"


def test_comparison_header_exposes_atomic_status_and_visible_error_summary(session):
    app = build_app(session)
    intake, comparison, shell = app.comparison_intake, app.comparison.state, app.shell
    try:
        intake.mode.value = "multiple"
        comparison.notice = "Comparison output folder already exists.\nChoose a fresh destination."
        comparison._notify()
        assert 'aria-atomic="true"' in shell.status.object
        assert 'class="sers-status-dot"' in shell.status.object
        assert '<span class="sers-state-word">Error</span>' in shell.status.object
        assert shell.error.visible is True
        assert '<p class="sers-error__reason">Comparison output folder already exists.</p>' in shell.error.object
        assert "<details>" in shell.error.object
    finally:
        intake.close()
        comparison.close()


def test_comparison_header_idle_status_does_not_repeat_state_word_in_en_or_ko(session):
    from sers_core.ui_text import set_language

    for lang, expected_word, forbidden_repeat in (
        ("en", "Nothing running", "Nothing running</span><span class=\"sers-status__message\" title=\"Nothing running\">Nothing running"),
        ("ko", "실행 중인 작업 없음", "실행 중인 작업 없음</span><span class=\"sers-status__message\" title=\"실행 중인 작업 없음\">실행 중인 작업 없음"),
    ):
        set_language(lang)
        app = build_app(SessionState())
        try:
            app.comparison_intake.mode.value = "multiple"
            html = app.shell.status.object
            assert expected_word in html
            assert html.count(expected_word) == 1
            assert forbidden_repeat not in html
        finally:
            app.comparison_intake.close()
            app.comparison.state.close()
            app.session.close()
            set_language("en")


def test_layout_shrink_css_pre_font_scroll_reset_and_placeholders(session):
    assert "min-width: 0 !important" in theme.ROW_WRAP_CSS
    assert "min-width: 0 !important" in theme.CONTAINER_SHRINK_CSS
    assert "Cascadia Mono" in theme.PRE_WRAP_CSS
    assert "flex: 0 0 auto" in theme.HEADER_BUTTON_CSS

    app = build_app(session)
    try:
        assert theme.CONTAINER_SHRINK_CSS in app.sections["source"].layout().stylesheets
        assert "window.scrollTo" in app.navigator.selector._esm
        assert app.sections["results"].figure_records_select.placeholder
        assert app.sections["potential"].figure_records_select.placeholder
        assert app.sections["potential"].settings_controls["models"].placeholder
    finally:
        app.comparison_intake.close()
        app.comparison.state.close()


def test_korean_single_source_browser_localizes_directory_field(korean_interface):
    state = SessionState()
    try:
        from sers_panel.sections.source import SourceSection

        source = SourceSection(state)
        assert source.browser._directory.name == "폴더 경로"
        assert "폴더 경로" in source.browse_notice.object
        assert "Directory" not in source.browse_notice.object
    finally:
        state.close()


def test_step4_rerun_discard_warning_and_save_fitted_status_copy(session):
    from sers_panel.comparison_state import ComparisonState
    from sers_panel.sections.saved_fits import SavedFitsSection

    comparison = ComparisonState()
    try:
        saved = SavedFitsSection(session, comparison)
        assert "Available after the single fit finishes." in saved.save_status.object

        session.workflow._state.result = SimpleNamespace(plan=object(), draft=None)
        session.refresh(force=True)
        assert "Ready to save this fitted result." in saved.save_status.object

        notice = pn.pane.HTML()
        assert session.confirm_discard(("run_final",), notice) is False
        assert "model decisions and fitting regions" not in notice.object
        assert "review and save approvals" in notice.object
    finally:
        comparison.close()


@pytest.mark.parametrize("reset", [False, True])
def test_saved_fit_status_tracks_current_result_without_losing_archive(session, monkeypatch, reset):
    from sers_panel.comparison_state import ComparisonState
    from sers_panel.sections.saved_fits import SavedFitsSection

    monkeypatch.setattr("sers_panel.saved_fit_state.save_fitted_result", lambda result, path: path)
    comparison = ComparisonState()
    try:
        saved = SavedFitsSection(session, comparison)
        plan = object()
        session.workflow._state.result = SimpleNamespace(plan=plan, draft=None)
        session.refresh(force=True)
        saved.save_path.value = "first-archive"
        saved.save_button.clicks += 1
        session.refresh(force=True)
        assert "first-archive" in saved.save_status.object

        if reset:
            session.workflow.reset()
        else:
            # Even a rerun with the same plan produces a distinct result.
            session.workflow._state.result = SimpleNamespace(plan=plan, draft=None)
        session.refresh(force=True)
        assert "first-archive" not in saved.save_status.object
        assert saved.save_button.disabled is reset
        assert saved.library.paths == ("first-archive",)
        assert saved.load_paths.value == "first-archive"
    finally:
        comparison.close()
