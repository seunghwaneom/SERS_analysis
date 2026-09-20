from __future__ import annotations

from typing import Any

import pytest
from bokeh.document import Document
from bokeh.models import CheckboxGroup

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


P0_CHECKBOX_FIELDS = (
    "permit_unconfirmed_analysis",
    "source_approved",
    "candidate_model_approved",
    "review_approved",
    "roles_approved",
    "check_sensitivity",
)


def test_p0_checkboxes_are_natively_labelled_and_keep_boolean_submit_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        section = SourceSection(state)
        widgets = section.batch_form.widgets
        defaults = (False, False, False, False, False, True)

        for field, default in zip(P0_CHECKBOX_FIELDS, defaults, strict=True):
            widget = widgets[field]
            assert widget.value is default
            model = widget.get_root(Document())
            assert isinstance(model, CheckboxGroup)
            assert model.labels == [widget.label]
            assert model.active == ([0] if default else [])

            model.active = [] if default else [0]
            assert widget.value is not default
            model.active = [0] if default else []
            assert widget.value is default

        submitted = {
            "permit_unconfirmed_analysis": True,
            "source_approved": True,
            "candidate_model_approved": False,
            "review_approved": True,
            "roles_approved": False,
            "check_sensitivity": False,
        }
        for field, value in submitted.items():
            widgets[field].value = value

        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            workflow,
            "freeze_cpa_batch",
            lambda **kwargs: captured.update(kwargs),
        )
        section.batch_form._submit()

        snapshot = section.batch_form.value
        assert snapshot is not None
        assert {field: snapshot[field] for field in P0_CHECKBOX_FIELDS} == submitted
        assert all(isinstance(snapshot[field], bool) for field in P0_CHECKBOX_FIELDS)
        assert captured["permit_unconfirmed_analysis"] is True
        assert captured["approvals"] == {
            "source": True,
            "candidate_model": False,
            "review": True,
            "roles": False,
        }
        assert captured["preset"].cc_settings.check_sensitivity is False
    finally:
        workflow.close()
