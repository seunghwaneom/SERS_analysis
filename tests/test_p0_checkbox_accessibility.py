"""The surviving intake checkboxes keep accessible native boolean semantics."""
from __future__ import annotations

from bokeh.document import Document
from bokeh.models import CheckboxGroup

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


def test_intake_checkboxes_are_native_labelled_and_submit_boolean_snapshot():
    workflow = SessionWorkflow()
    try:
        section = SourceSection(SessionState(workflow))
        widgets = section.form.widgets
        assert not hasattr(section, "batch_form")
        for field, default in (("auto_range", True), ("endpoint_leveling", False)):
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

        acknowledgement = section.exclusion_acknowledgement
        model = acknowledgement.get_root(Document())
        assert isinstance(model, CheckboxGroup)
        assert model.labels == [acknowledgement.label]
        assert acknowledgement.value is False

        # No source is loaded: take a snapshot without launching an analysis.
        section.form._on_submit = None
        widgets["endpoint_leveling"].value = True
        section.form._submit()
        snapshot = section.form.value
        assert snapshot is not None
        assert snapshot["endpoint_leveling"] is True
        assert snapshot["auto_range"] is True
        assert isinstance(snapshot["endpoint_leveling"], bool)
        assert isinstance(snapshot["auto_range"], bool)
    finally:
        workflow.close()
