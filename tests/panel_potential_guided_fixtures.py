"""Panel potential guided fixtures."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from threading import Event
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState


FIXTURE = Path(__file__).parent / "fixtures" / "panel_potential_guided"


C_SOURCE = FIXTURE / "C_observed_potential_response"


C_SETTINGS = FIXTURE / "C_potential_settings.json"


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def section(session):
    return PotentialResponseSection(session)


def wait(session, trigger):
    """Publish the exact background operation triggered for this assertion."""
    workflow = session.workflow
    generation = workflow._generation + 1
    completed = Event()

    def record_completion():
        if workflow._generation == generation and not workflow.busy:
            completed.set()

    session.subscribe(record_completion)
    trigger()
    assert workflow._generation == generation
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=120)
        assert not worker.is_alive(), workflow.status
    session.refresh(force=True)
    assert completed.is_set(), workflow.status


def reviewed(session, section, tmp_path):
    """Source applied, records loaded, experiment chosen, raw review done."""
    source = tmp_path / "C"
    shutil.copytree(C_SOURCE, source)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.potential_source
    assert section.load_button.disabled is False
    wait(session, lambda: setattr(
        section.load_button, "clicks", section.load_button.clicks + 1))
    assert session.workflow.potential_experiments
    assert section.experiment_select.value, "a single experiment is preselected"
    section._on_experiment(None)
    assert session.workflow.potential_experiment_id
    assert len(session.workflow.potential_records) == 5
    assert section.review_button.disabled is False
    wait(session, lambda: setattr(
        section.review_button, "clicks", section.review_button.clicks + 1))
    assert session.workflow.potential_review is not None
    assert session.workflow.potential_result is None
    return json.loads(C_SETTINGS.read_text(encoding="utf-8"))


def fill_roles(section, settings_payload):
    """Enter the acceptance bands through the ordinary role rows, no JSON."""
    by_role = {band["role"]: band for band in settings_payload["bands"]}
    available = set(section._candidate_bounds)
    for role, band in by_role.items():
        row = section.roles[role]
        row.use.value = True
        row.confirmed_by.value = band["confirmed_by"]
        row.low.value, row.high.value = band["bounds_cm1"]
        if band["origin"] == "manual":
            row.origin.value = "manual"
            row.manual_candidate.value = band["candidate_id"]
            row.rationale.value = band["rationale"]
        else:
            assert band["candidate_id"] in available, role
            row.candidate.value = band["candidate_id"]
    controls = section.settings_controls
    controls["models"].value = list(settings_payload["models"])
    for key in ("starts", "max_nfev", "seed", "noise_max_iterations"):
        controls[key].value = int(settings_payload[key])
    controls["noise_model"].value = settings_payload["noise_model"]
    controls["noise_tolerance"].value = float(settings_payload["noise_tolerance"])
