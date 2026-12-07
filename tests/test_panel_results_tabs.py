from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.results import RESULT_TAB_FIGURES, ResultSection
from sers_panel.state import SessionState
from test_reference_records import reference_result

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


def test_fits_tab_offers_the_spot_mean_beside_fits_by_potential():
    session, section = _section()
    try:
        section.category_select.value = "fits"
        values = list(section.figure_select.options.values())
        mean = values.index("voltage|spot-mean-voltage-fit")
        assert values[mean + 1] == "voltage|spot-mean-selection"
        assert values[mean + 2] == "voltage|global-fit-voltage-set"
        assert values[mean + 3] == "voltage|voltage-set-mean"
    finally:
        session.workflow.close()


def test_overall_voltage_mean_is_selectable_and_downloadable():
    session, section = _section()
    try:
        section.category_select.value = "fits"
        section.figure_select.value = "voltage|voltage-set-mean"

        assert section.preview.object.startswith("<img")
        assert b"mean-relative-shift" in section._figure_file("svg").read()
    finally:
        session.workflow.close()


def test_component_trajectories_are_selectable_from_overview_and_dependence():
    session, section = _section()
    try:
        for tab in ("overview", "dependence"):
            section.category_select.value = tab
            assert "voltage|component-trajectories" in section.figure_select.options.values()
            section.figure_select.value = "voltage|component-trajectories"
            assert section.preview.object.startswith("<img")
        assert b"trajectory-reference" in section._figure_file("svg").read()
    finally:
        session.workflow.close()


def test_spot_checks_only_show_for_checked_vs_all_mean_and_redraw_on_change():
    session, section = _section()
    try:
        assert section.spot_checks.visible is False
        section.figure_select.value = "voltage|spot-mean-selection"
        assert section.spot_checks.visible is True
        assert section.spot_checks.value == section.spot_checks.options
        before = section.preview.object
        section.spot_checks.value = section.spot_checks.options[:1]
        assert section.preview.object.startswith("<img") and section.preview.object != before
        assert section._checked_spots("spot-mean-selection") == tuple(section.spot_checks.options[:1])
        section.figure_select.value = "voltage|spot-mean-voltage-fit"
        assert section.spot_checks.visible is False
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


def test_review_record_options_distinguish_ocv_and_missing_potential():
    session = SessionState(SessionWorkflow())
    result = reference_result()
    region = result.region_results[0]
    from dataclasses import replace
    region.fits = (*region.fits, replace(
        region.fits[-1], filepath="C:/synthetic/A/none.asc", voltage_label="unknown",
    ))
    session.workflow._state.result = result
    try:
        section = ResultSection(session)
        section._sync_reviewed_scope()
        section.figure_region_select.value = region.region.region_id
        section._sync_reviewed_scope()
        options = section.figure_record_select.options
        by_path = {path: label for label, path in options.items()}
        assert "OCV" in by_path[region.fits[-2].filepath]
        assert "전위 기록 없음" in by_path[region.fits[-1].filepath] or (
            "no potential recorded" in by_path[region.fits[-1].filepath]
        )
        assert "0 V" not in by_path[region.fits[-2].filepath]
        assert "0 V" not in by_path[region.fits[-1].filepath]
    finally:
        session.workflow.close()


def test_dependence_tab_leads_with_peak_centre_vs_potential():
    session, section = _section()
    try:
        section.category_select.value = "dependence"
        values = list(section.figure_select.options.values())
        assert values[0] == "voltage|peak-vs-potential"
        section.figure_select.value = values[0]
        assert section.preview.object.startswith("<img")
    finally:
        session.workflow.close()


def test_dependence_tab_offers_the_outlier_excluded_view_second():
    session, section = _section()
    try:
        section.category_select.value = "dependence"
        values = list(section.figure_select.options.values())
        assert values[1] == "voltage|peak-vs-potential-exclude-outlier"
        section.figure_select.value = values[1]
        assert section.preview.object.startswith("<img")
    finally:
        session.workflow.close()


def test_reference_errors_show_repeat_scatter_separately_and_clear_stale_rows():
    from dataclasses import replace
    import pytest
    from sers_core.types import ParameterUncertainty

    session = SessionState(SessionWorkflow())
    result = reference_result()
    region = result.region_results[0]
    reference = region.fits[-1]
    component = reference.components[0]
    references = tuple(replace(
        reference, filepath=f"C:/synthetic/A/repeat{index}.asc",
        components=(replace(
            component, center_cm1=centre,
            standard_errors=(ParameterUncertainty(
                name=f"{component.component_id}.center_cm1", standard_error=0.2,
            ),),
        ),),
    ) for index, centre in enumerate((2220.0, 2221.0, 2222.0)))
    region.fits = (*region.fits[:-1], *references)
    session.workflow._state.result = result
    try:
        section = ResultSection(session)
        assert section.reference_results.visible
        assert section.reference_peaks.value["fit_se_cm1"].tolist() == [0.2] * 3
        summary = section.reference_repeats.value.iloc[0]
        assert summary["n"] == 3
        assert summary["mean_cm1"] == pytest.approx(2221.0)
        assert summary["sd_cm1"] == pytest.approx(1.0)
        assert summary["range_cm1"] == pytest.approx(2.0)
        assert section.reference_peaks.value["reference"].tolist() == ["OCV"] * 3
        session.workflow._state.result = None
        section._refresh_registry()
        assert not section.reference_results.visible
        assert section.reference_peaks.value.empty
        assert section.reference_repeats.value.empty
    finally:
        session.workflow.close()
