from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.results import RESULT_TAB_FIGURES, ResultSection
from sers_panel.state import SessionState

from test_plot_quality_rendering import scientific_result


def _section():
    session = SessionState(SessionWorkflow())
    session.workflow._state.result = scientific_result()
    section = ResultSection(session)
    section._refresh_registry()
    return session, section


def test_result_tabs_lead_with_overall_trend_and_carry_category_pairs():
    session, section = _section()
    try:
        tabs = list(section.category_select.options.values())
        assert tabs[0] == "overview"
        assert set(tabs) <= set(RESULT_TAB_FIGURES)
        assert section.figure_select.value == "voltage|spot-mean-voltage-fit"
        assert section.preview.object.startswith("<img")
        assert "data-status-strip" in section.status_strip.object
        section.category_select.value = "report"
        values = list(section.figure_select.options.values())
        assert values[0] == "voltage|aggregate-slope-forest"
        assert all("|" in value for value in values)
    finally:
        session.workflow.close()


def test_low_r2_checkbox_only_shows_for_all_spot_slopes():
    session, section = _section()
    try:
        section.category_select.value = "dependence"
        section.figure_select.value = "voltage|spot-mean-slope"
        assert section.exclude_low_r2.visible is True
        section.figure_select.value = "voltage|protocol-observables"
        assert section.exclude_low_r2.visible is False
    finally:
        session.workflow.close()


def test_selected_figure_downloads_as_vector_files():
    session, section = _section()
    try:
        assert section.download_pdf.visible and section.download_pdf.filename.endswith(".pdf")
        assert section._figure_file("pdf").read(5) == b"%PDF-"
        assert b"<svg" in section._figure_file("svg").read()
    finally:
        session.workflow.close()
