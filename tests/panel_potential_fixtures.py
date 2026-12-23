"""Panel potential fixtures."""

from __future__ import annotations

import copy
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.potential import PotentialResponseSection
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


class _PublishedFigurePayload:
    def __init__(self, payload):
        self._payload = copy.deepcopy(payload)

    def to_payload(self):
        return copy.deepcopy(self._payload)
