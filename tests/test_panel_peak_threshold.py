"""Explicit weak-peak admission and submitted Panel threshold contracts."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import build_app
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState
from tests.test_candidate_discovery import _gaussian, _record
from tests.test_panel_qa_source import write_spot


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def _publish(state):
    worker = state.workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    state.refresh(force=True)
    assert state.workflow.error is None
    assert not state.notice


def test_panel_threshold_is_explicit_submitted_and_invalidates_prior_discovery(session, tmp_path):
    write_spot(tmp_path)
    section = SourceSection(session)
    widgets = section.form.widgets
    assert widgets["relative_prominence_percent"].value == 5.0
    widgets["source"].value = str(tmp_path)
    section.form.submit()
    _publish(session)

    workflow = session.workflow
    profile = workflow.draft.acquisition_profile
    assert profile.discovery.minimum_relative_prominence == 0.05
    assert profile.discovery == replace(
        built_in_acquisition_profile().discovery, minimum_relative_prominence=0.05,
    )
    assert acquisition_profile_sha256(profile) == workflow.config.acquisition_profile_sha256
    section._on_cohort(None)
    _publish(session)
    workflow.discover()
    assert workflow.draft.candidates is not None
    previous = workflow.draft
    previous_hash = acquisition_profile_sha256(previous.acquisition_profile)

    widgets["relative_prominence_percent"].value = 10.0
    section.render()
    assert workflow.draft is previous
    assert section.form.value["relative_prominence_percent"] == 5.0
    assert "5%" in section.discovery_settings.object
    assert "10%" not in section.discovery_settings.object

    section.form.submit()
    _publish(session)
    assert workflow.draft.candidates is None
    assert workflow.draft.acquisition_profile.discovery.minimum_relative_prominence == 0.1
    assert acquisition_profile_sha256(workflow.draft.acquisition_profile) != previous_hash
    assert "10%" in section.discovery_settings.object


def test_threshold_control_is_in_advanced_settings_and_tracks_changes(session):
    app = build_app(session)
    widget = app.sections["source"].form.widgets["relative_prominence_percent"]
    rows = [row for row in app.advanced_rows if row["widget"] is widget]
    assert len(rows) == 1
    assert rows[0]["step"] == "source"
    assert rows[0]["default"] == 5.0
    assert not rows[0]["changed"]
    widget.value = 20.0
    assert rows[0]["changed"]
    assert app.advanced["source"].title == "Advanced settings · 1 changed from default"


def test_workflow_override_preserves_legacy_default_and_admits_weak_peak(session, tmp_path):
    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200, 2280, baseline="endpoint")
    strict = workflow.draft.acquisition_profile
    assert strict.discovery.minimum_relative_prominence == 0.2
    workflow.configure(
        str(tmp_path), 2200, 2280, baseline="endpoint", minimum_relative_prominence=0.05,
    )
    relaxed = workflow.draft.acquisition_profile
    assert relaxed.discovery == replace(strict.discovery, minimum_relative_prominence=0.05)
    assert acquisition_profile_sha256(strict) != acquisition_profile_sha256(relaxed)
    x = np.linspace(2200, 2280, 801)
    records = [
        _record(
            f"weak-{index}", x,
            _gaussian(x, 2220, 3.0)
            + (_gaussian(x, 2250, 3.0, 0.1) if index < 3 else 0.0)
            + (_gaussian(x, 2270, 1.0, 0.1) if index == 0 else 0.0),
        )
        for index in range(5)
    ]
    strict_result = discover_peak_candidates(records, strict)
    relaxed_result = discover_peak_candidates(records, relaxed)
    assert [c.center_cm1 for c in strict_result.candidates] == pytest.approx([2220], abs=0.2)
    assert [c.center_cm1 for c in relaxed_result.candidates] == pytest.approx([2220, 2250], abs=0.2)
    assert relaxed_result.candidates[1].support_record_count == 3


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_relative_threshold_leaves_configured_state_intact(session, tmp_path, value):
    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200, 2280)
    previous = workflow.draft
    with pytest.raises(ValueError, match="minimum_relative_prominence"):
        workflow.configure(str(tmp_path), 2200, 2280, minimum_relative_prominence=value)
    assert workflow.draft is previous
