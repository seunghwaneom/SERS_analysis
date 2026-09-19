"""The optional potential-response path, driven without a browser.

The gates here are the ones that would do scientific damage if they drifted:
what a form submission means while a worker runs, and what counts as the
analyst having approved the review that a run is about to act on.
"""
from __future__ import annotations

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from sers_panel.sections.potential import (
    PotentialResponseSection,
    valid_bootstrap_models,
)
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def section(session):
    return PotentialResponseSection(session)


def write_source(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    return source


# -- the configuration boundary ----------------------------------------


def test_submitting_configures_the_task_when_idle(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.potential_source
    assert session.workflow.potential_form_blocked is False


def test_submitting_while_busy_retires_the_generation_instead(session, section, tmp_path):
    """The running fit was launched with settings the analyst has now changed.

    Reconfiguring would leave a result that no longer matches what is on
    screen, so the generation is retired and its evidence cleared instead.
    """
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()

    workflow = session.workflow
    workflow._state.potential_result = object()
    workflow.busy = True
    generation = workflow._generation

    section.form._submit()

    assert workflow._generation == generation + 1
    assert workflow._cancel.is_set()
    assert workflow.potential_result is None
    assert workflow.potential_form_blocked is True


def test_every_action_is_refused_while_the_form_is_blocked(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    session.workflow.busy = True
    section.form._submit()
    session.workflow.busy = False
    section.render()

    for button in (section.load_button, section.review_button, section.apply_button,
                   section.approve_button, section.run_button,
                   section.validate_button, section.export_button):
        assert button.disabled is True, button.label


# -- the explicit approval gate ----------------------------------------


def test_the_run_is_refused_without_current_approval(session, section):
    """The refusal names the first missing prerequisite, never a generic error."""
    assert session.workflow.potential_approved is False
    section._on_run(None)
    assert session.notice == section.run_blocked_reason()
    assert session.workflow.potential_result is None


def test_the_form_carries_no_approval_control(section):
    """Approval follows applied roles; it is never a box on the intake form."""
    assert "confirm" not in section.form.widgets
    assert not any("승인" in getattr(w, "label", "") for w in section.form.widgets.values())


def test_the_run_stays_gated_until_review_settings_and_approval_exist(
        session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    section.render()
    assert session.workflow.potential_review is None
    assert section.apply_button.disabled is True
    assert section.approve_button.disabled is True
    assert section.run_button.disabled is True
    assert "검토" in section.run_reason.object


# -- bootstrap model intersection --------------------------------------


class _Result:
    def __init__(self, groups):
        self._groups = groups

    def to_payload(self):
        return {"groups": self._groups}


class _Settings:
    def __init__(self, models=()):
        self.models = models


def test_only_models_fitted_in_every_group_are_offered():
    result = _Result([
        {"models": {"R": {}, "S": {}, "RS": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings()) == ("R", "S")


def test_configured_models_narrow_the_offer_further():
    result = _Result([
        {"models": {"R": {}, "S": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings(models=("S",))) == ("S",)


def test_no_result_offers_no_model():
    assert valid_bootstrap_models(None, _Settings()) == ()
    assert valid_bootstrap_models(_Result([]), _Settings()) == ()


def test_validation_needs_a_positive_replicate_count_and_a_fitted_model(session, section):
    section.replicates.value = 0
    assert section._validation_ready() is False
    section._on_validate(None)
    assert "positive replicate" in session.notice


# -- task isolation ----------------------------------------------------


def test_the_optional_path_does_not_touch_the_staged_draft(session, section, tmp_path):
    source = write_source(tmp_path)
    before = session.workflow.draft
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.draft is before


# -- assembly ----------------------------------------------------------


def test_the_console_offers_the_optional_path_last(session):
    app = build_app(session)
    assert list(app.sections)[-1] == "potential"
