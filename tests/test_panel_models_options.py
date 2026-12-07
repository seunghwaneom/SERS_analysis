"""Fit options and explicit extra-search evidence in the Panel model step."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import panel as pn
import pytest

from sers_core.config import analysis_plan_content_sha256
from sers_core.session_workflow import SessionWorkflow
from sers_core import ui_text
from sers_panel.sections.models import ModelSection
from sers_panel.state import SessionState
from tests.test_explorer_staged import _recommendation
from tests.test_panel_staged import _assessed_model_section, _f09_candidate_section


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(ui_text, "_language", "en")
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def _selected_section(session, tmp_path):
    _f09_candidate_section(session, tmp_path)
    workflow = session.workflow
    workflow.select_candidates(("candidate-a",))
    workflow.controller._assess_regions = lambda _paths, draft: tuple(
        _recommendation(region.region_id) for region in draft.selected_regions
    )
    return ModelSection(session)


def test_fit_selectors_exist_above_assess_and_keep_default_values(session):
    section = ModelSection(session)
    layout = section.layout()
    selects = layout.select(pn.widgets.Select)
    assert section.covariance_conditioning_select in selects
    assert section.width_parametrization_select in selects
    assert section.voltage_solver_select in selects
    assert section.noise_model_select in selects
    assert section.covariance_conditioning_select.value == "column_scaled"
    assert section.width_parametrization_select.value == "sigma"
    assert section.voltage_solver_select.value == "dense_exact"
    assert section.noise_model_select.value == "roi_first_diff_mad"
    assert set(section.covariance_conditioning_select.options.values()) == {
        "raw", "column_scaled",
    }
    assert set(section.width_parametrization_select.options.values()) == {"sigma", "fwhm"}
    assert set(section.voltage_solver_select.options.values()) == {"lsmr", "dense_exact"}
    assert set(section.noise_model_select.options.values()) == {
        "roi_first_diff_mad", "flank_ar1_profile",
    }
    objects = layout.objects
    actions = next(item for item in objects if isinstance(item, pn.FlexBox))
    assert objects.index(section.covariance_conditioning_select) < objects.index(actions)
    assert objects.index(section.width_parametrization_select) < objects.index(actions)
    assert objects.index(section.voltage_solver_select) < objects.index(actions)
    assert objects.index(section.noise_model_select) < objects.index(actions)
    assert section.covariance_conditioning_select.disabled
    assert section.width_parametrization_select.disabled
    assert section.voltage_solver_select.disabled
    assert section.noise_model_select.disabled
    assert not section.extra_search_button.visible


def test_selectors_follow_published_options_and_assessment_enablement(
    session, tmp_path, monkeypatch,
):
    section = _selected_section(session, tmp_path)
    assert not section.assess_button.disabled
    assert not section.covariance_conditioning_select.disabled
    assert not section.width_parametrization_select.disabled
    # A pending choice survives re-renders while regions await assessment.
    section.covariance_conditioning_select.value = "column_scaled"
    section.width_parametrization_select.value = "fwhm"
    section.render()
    assert section.covariance_conditioning_select.value == "column_scaled"
    assert section.width_parametrization_select.value == "fwhm"

    monkeypatch.setattr(session.workflow, "busy", True)
    section.render()
    assert section.assess_button.disabled
    assert section.covariance_conditioning_select.disabled
    assert section.width_parametrization_select.disabled


def test_selectors_are_disabled_after_assessment(session, tmp_path):
    section = _assessed_model_section(session, tmp_path)
    assert section.assess_button.disabled
    assert section.covariance_conditioning_select.disabled
    assert section.width_parametrization_select.disabled


def test_assess_submits_selected_options_before_assessment(
    session, tmp_path, monkeypatch,
):
    section = _selected_section(session, tmp_path)
    section.covariance_conditioning_select.value = "column_scaled"
    section.width_parametrization_select.value = "fwhm"
    workflow = session.workflow
    events = []
    completed = Event()
    set_options = workflow.set_fit_options
    assess = workflow.assess

    def record_options(**options):
        events.append(("options", options))
        set_options(**options)

    def record_assess():
        try:
            events.append(("assess", workflow.fit_options))
            return assess()
        finally:
            completed.set()

    monkeypatch.setattr(workflow, "set_fit_options", record_options)
    monkeypatch.setattr(workflow, "assess", record_assess)
    section.assess_button.clicks += 1
    assert completed.wait(timeout=20), "the assessment action did not finish"
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    selected = {
        "covariance_conditioning": "column_scaled",
        "width_parametrization": "fwhm",
        "voltage_solver": "dense_exact",
        "noise_model": "roi_first_diff_mad",
    }
    assert events == [("options", selected), ("assess", selected)]
    assert workflow.fit_options == selected
    assert workflow.draft.lifecycle in {"assessed", "awaiting_decisions"}
    assert not workflow.error


def test_assess_keeps_clicked_values_if_render_happens_before_action(
    session, tmp_path, monkeypatch,
):
    section = _selected_section(session, tmp_path)
    section.covariance_conditioning_select.value = "raw"
    section.width_parametrization_select.value = "fwhm"
    pending = []
    execute = session.execute
    monkeypatch.setattr(session, "execute", lambda action, label: pending.append((action, label)))
    section._on_assess(None)
    section.render()
    assert section.covariance_conditioning_select.value == "raw"
    assert section.width_parametrization_select.value == "fwhm"
    action, label = pending.pop()
    execute(action, label, background=False)
    assert session.workflow.fit_options == {
        "covariance_conditioning": "raw",
        "width_parametrization": "fwhm",
        "voltage_solver": "dense_exact",
        "noise_model": "roi_first_diff_mad",
    }
    assert not session.notice


def test_fit_option_errors_surface_through_state_execute(
    session, tmp_path, monkeypatch,
):
    section = _selected_section(session, tmp_path)
    execute = session.execute
    monkeypatch.setattr(
        session, "execute", lambda action, label: execute(action, label, background=False),
    )

    def reject_options(**_options):
        raise ValueError("invalid-fit-options")

    monkeypatch.setattr(session.workflow, "set_fit_options", reject_options)
    before = session.workflow.draft
    section._on_assess(None)
    assert session.notice == "invalid-fit-options"
    assert session.workflow.draft is before


@pytest.mark.parametrize("lifecycle", ("assessed", "awaiting_decisions"))
def test_search_further_is_enabled_on_undecided_assessed_drafts(
    session, tmp_path, lifecycle,
):
    section = _assessed_model_section(session, tmp_path)
    controller = session.workflow.controller
    draft = replace(controller.draft, lifecycle=lifecycle)
    controller._publish(replace(draft, content_sha256=analysis_plan_content_sha256(draft)))
    session.refresh(force=True)
    assert section.extra_search_button.visible
    assert not section.extra_search_button.disabled


def test_search_further_is_hidden_before_assessment(session, tmp_path):
    section = _selected_section(session, tmp_path)
    assert not section.extra_search_button.visible
    assert section.extra_search_button.disabled


def test_search_further_is_disabled_when_busy(session, tmp_path, monkeypatch):
    section = _assessed_model_section(session, tmp_path)
    monkeypatch.setattr(session.workflow, "busy", True)
    section.render()
    assert section.extra_search_button.visible
    assert section.extra_search_button.disabled


def test_search_further_is_disabled_after_any_decision(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    draft = session.workflow.draft
    recommendation = draft.recommendations[0]
    session.workflow.decide(recommendation.region_id, recommendation.recommendation)
    session.refresh(force=True)
    assert len(session.workflow.draft.partial_decisions) == 1
    assert section.extra_search_button.visible
    assert section.extra_search_button.disabled
    session.workflow.accept_recommendations()
    session.refresh(force=True)
    assert section.extra_search_button.visible
    assert section.extra_search_button.disabled


def test_search_button_executes_double_search_and_publishes_comparison(
    session, tmp_path,
):
    section = _assessed_model_section(session, tmp_path)
    section.extra_search_button.clicks += 1
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    comparison = session.workflow.extra_search_comparison
    assert comparison is not None
    assert comparison["factor"] == 2
    assert comparison["fit_attempts"]["new"] == 2 * comparison["fit_attempts"]["prior"]
    assert comparison["fit_maxfev"]["new"] == 2 * comparison["fit_maxfev"]["prior"]
    assert section.extra_search_evidence.visible
    assert section.extra_search_evidence.object.count("<table ") == 1


def _comparison():
    return {
        "fit_attempts": {"prior": 3, "new": 6},
        "regions": [{
            "region_id": 'region-<script>"&',
            "recommendation_changed": True,
            "models": [{
                "family": "pseudo_voigt", "component_count": index + 1,
                "prior": {
                    "neg2_log_likelihood": 20.5,
                    "start_evidence": [{"observed": 2}],
                } if index != 3 else None,
                "new": {
                    "neg2_log_likelihood": 15.25,
                    "start_evidence": [{"observed": 4}, {"observed": None}],
                },
                "delta_neg2_log_likelihood": -5.25 if index != 3 else None,
                "classification": classification,
            } for index, classification in enumerate((
                "improved", "unchanged", "worse", "not_comparable",
            ))],
        }, {
            "region_id": "second-region", "recommendation_changed": False,
            "models": [{
                "family": "<img src=x onerror=alert(1)>", "component_count": 1,
                "prior": {"neg2_log_likelihood": None, "start_evidence": []},
                "new": None, "delta_neg2_log_likelihood": None,
                "classification": "not_comparable",
            }],
        }],
    }


@pytest.mark.parametrize("language", ("en", "ko"))
def test_comparison_renders_escaped_tables_classifications_and_start_evidence(
    session, monkeypatch, language,
):
    monkeypatch.setattr(ui_text, "_language", language)
    comparison = _comparison()
    monkeypatch.setattr(
        SessionWorkflow, "extra_search_comparison", property(lambda _self: comparison),
    )
    section = ModelSection(session)
    assert section.extra_search_evidence.visible
    html = section.extra_search_evidence.object
    root = ET.fromstring("<main>" + html + "</main>")
    assert len(root.findall(".//table")) == 2
    rows = root.findall(".//tbody/tr")
    assert [row.attrib["data-classification"] for row in rows] == [
        "improved", "unchanged", "worse", "not_comparable", "not_comparable",
    ]
    assert [cell.text for cell in rows[0]] == [
        "pseudo-Voigt · 1 component" if language == "en" else "pseudo-Voigt · 1개 성분",
        "20.5", "15.25", "-5.25", "improved" if language == "en" else "개선", "2", "4",
    ]
    assert [row[4].text for row in rows[:4]] == (
        ["improved", "unchanged", "worse", "not comparable"] if language == "en"
        else ["개선", "동일", "악화", "비교 불가"]
    )
    assert rows[3][1].text == "-"
    assert rows[3][5].text == "-"
    assert rows[4][5].text == rows[4][6].text == "-"
    assert root.find(".//script") is None
    assert root.find(".//img") is None
    assert "&lt;script&gt;&quot;&amp;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert all("3 → 6" in note.text for note in root.findall("./p"))

    monkeypatch.setattr(
        SessionWorkflow, "extra_search_comparison", property(lambda _self: None),
    )
    section.render()
    assert not section.extra_search_evidence.visible
    assert section.extra_search_evidence.object == ""


def _data(html, name):
    """One machine-readable ``data-*`` value of a rendered pane."""
    return html.split(f'data-{name}="', 1)[1].split('"', 1)[0]


def test_step_four_summary_scope_and_folded_decision_follow_published_state(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, two_regions=True)
    layout = section.layout()
    assert layout.objects[0] is section.overview
    assert section.accept_scope in layout.objects and section.readiness in layout.objects
    overview = section.overview.object
    assert (_data(overview, "stage"), _data(overview, "regions"),
            _data(overview, "decided")) == ("deciding", "2", "0")
    assert _data(section.readiness.object, "readiness") == "needs_decision"
    # The button's own eligibility sets the scope shown before the click.
    assert not section.accept_button.disabled
    scope = section.accept_scope.object
    assert (_data(scope, "accept"), _data(scope, "excluded"),
            _data(scope, "undecided")) == ("2", "0", "2")
    # After assessment the disabled fit options fold into one read-only line.
    assert not section.covariance_conditioning_select.visible
    assert not section.width_parametrization_select.visible
    assert section.fit_options_summary.visible
    summary = section.fit_options_summary.object
    assert (_data(summary, "covariance"), _data(summary, "width")) == ("column_scaled", "sigma")
    assert section.edit_fit_options_button.visible
    assert not section.edit_fit_options_button.disabled
    first, second = section.decisions.objects
    for card in (first, second):
        lines = card.objects[1].object
        assert 'data-line="recommended"' in lines and 'data-line="decided"' in lines
        assert _data(lines, "decided") == "none"
        assert _data(lines, "recommended") != "none"
    # A decision other than the recommendation folds the card to its two lines.
    selector, confirm = section.decision_rows[0].objects[:2]
    recommended = _data(first.objects[1].object, "recommended")
    other = next(choice for choice in selector.options.values()
                 if f"{choice.family}:{choice.component_count}" != recommended)
    selector.value = other
    confirm.clicks += 1
    first = section.decisions.objects[0]
    lines = first.objects[1].object
    assert (_data(lines, "decided"), _data(lines, "follows")) == (
        f"{other.family}:{other.component_count}", "false")
    assert section.decision_rows[0].visible is False
    assert set(section.change_buttons) == {first.region_id}
    assert _data(section.overview.object, "decided") == "1"
    assert _data(section.accept_scope.object, "accept") == "1"
    # Change decision only reopens the editor; the recorded decision stays.
    decisions = session.workflow.draft.partial_decisions
    section.change_buttons[first.region_id].clicks += 1
    assert section.decision_rows[0].visible is True
    assert first.region_id not in section.change_buttons
    assert session.workflow.draft.partial_decisions == decisions
    section.accept_button.clicks += 1
    overview = section.overview.object
    assert (_data(overview, "stage"), _data(overview, "decided")) == ("decided", "2")
    assert _data(section.readiness.object, "readiness") == "ready"
    scope = section.accept_scope.object
    assert (_data(scope, "accept"), _data(scope, "undecided")) == ("0", "0")
    # Decided, ready to run and fitted stay three different states.
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    session.refresh(force=True)
    assert _data(section.readiness.object, "readiness") == "fitted"


def test_accept_scope_counts_regions_without_a_recommendation(session, tmp_path):
    section = _assessed_model_section(session, tmp_path, status="review_required_no_finite_aicc")
    assert section.accept_button.disabled
    scope = section.accept_scope.object
    assert (_data(scope, "accept"), _data(scope, "excluded")) == ("0", "1")
    (card,) = section.decisions.objects
    assert _data(card.objects[1].object, "recommended") == "none"
    assert _data(section.readiness.object, "readiness") == "needs_decision"


def test_a_comparison_cohort_section_leads_with_its_summary_without_single_readiness(session):
    section = ModelSection(session, cohort="BN EG · Au · 20260804")
    lead = pn.pane.HTML("")
    layout = section.layout(lead)
    assert layout.objects[:2] == [section.overview, lead]
    assert _data(section.overview.object, "stage") == "no_regions"
    assert not section.readiness.visible
    assert not section.accept_scope.visible
    # Before any assessment the fit options stay as their (disabled) inputs.
    assert section.covariance_conditioning_select.visible
    assert not section.fit_options_summary.visible


def test_busy_render_preserves_pending_fit_options_while_awaiting_assessment(
    session, tmp_path, monkeypatch,
):
    section = _selected_section(session, tmp_path)
    section.covariance_conditioning_select.value = "raw"
    section.width_parametrization_select.value = "fwhm"
    section.voltage_solver_select.value = "lsmr"
    section.noise_model_select.value = "flank_ar1_profile"
    monkeypatch.setattr(session.workflow, "busy", True)
    section.render()
    assert section.covariance_conditioning_select.disabled
    assert section.covariance_conditioning_select.value == "raw"
    assert section.width_parametrization_select.value == "fwhm"
    assert section.voltage_solver_select.value == "lsmr"
    assert section.noise_model_select.value == "flank_ar1_profile"


def test_step_four_edit_and_reassess_fit_options_before_decisions(session, tmp_path):
    section = _assessed_model_section(session, tmp_path)
    assert section.fit_options_summary.visible
    assert section.edit_fit_options_button.visible
    assert not section.reassess_options_button.visible

    section.edit_fit_options_button.clicks += 1
    assert not section.fit_options_summary.visible
    assert section.covariance_conditioning_select.visible
    assert not section.covariance_conditioning_select.disabled
    assert section.reassess_options_button.visible
    assert not section.reassess_options_button.disabled

    section.width_parametrization_select.value = "fwhm"
    section.noise_model_select.value = "flank_ar1_profile"
    section.reassess_options_button.clicks += 1
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)
    assert session.workflow.fit_options["width_parametrization"] == "fwhm"
    assert session.workflow.fit_options["noise_model"] == "flank_ar1_profile"
    assert section.fit_options_summary.visible
    assert not section.reassess_options_button.visible
