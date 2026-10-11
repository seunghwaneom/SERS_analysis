"""Drive reviewed publication through real Panel controls and workflow state."""
from __future__ import annotations

import json
import re

from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState
from sers_core.session_workflow import SessionWorkflow
from tests.test_reviewed_a_publication import resolved_a_workflow
from tests.test_reviewed_workflow import _ready_c


def _publish(state):
    worker = state.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    state.refresh(force=True)
    assert state.workflow.error is None, state.workflow.error
    assert not state.notice, state.notice


def _descendants(container):
    for child in getattr(container, "objects", ()):
        yield child
        yield from _descendants(child)


def test_a_result_review_is_explicit_and_final_save_starts_disabled(tmp_path):
    workflow = resolved_a_workflow(tmp_path)
    state = SessionState(workflow)
    try:
        section = ResultSection(state)
        assert hasattr(section, "prepare_result_review_button"), (
            "A has no explicit reviewed-result preparation control"
        )
        assert hasattr(section, "approve_figure_button"), (
            "A has no final figure/data/destination approval control"
        )
        review = section.review_layout()
        save = section.save_layout()
        review_controls = next(item for item in review.objects
                               if section.prepare_result_review_button in getattr(item, "objects", ()))
        assert section.approve_result_review_button in review_controls.objects
        saved = tuple(_descendants(save))
        assert section.prepare_figure_button in saved
        assert section.approve_figure_button in saved
        assert section.reviewed_export_button in saved
        assert section.reviewed_export_button not in tuple(_descendants(review))
        assert not section.prepare_result_review_button.disabled
        assert workflow.a_result_references is None
        assert section.reviewed_export_button.disabled
    finally:
        workflow.close()


def test_c_exposes_all_retained_figure_families_and_final_approval():
    workflow = SessionWorkflow()
    try:
        section = PotentialResponseSection(SessionState(workflow))
        assert {
            "native_fit_residual", "counterfactual_shapley", "area_widths",
            "voltage_trajectories", "component_metrics",
        } <= set(section.figure_type_select.options.values())
        assert hasattr(section, "approve_figure_button"), (
            "C has no final figure/data/destination approval control"
        )
        assert section.approve_figure_button.disabled
        assert section.reviewed_export_button.disabled
    finally:
        workflow.close()


def test_a_controls_prepare_review_and_save_exact_selected_snapshot(tmp_path):
    workflow = resolved_a_workflow(tmp_path)
    state = SessionState(workflow)
    try:
        section = ResultSection(state)
        assert hasattr(section, "prepare_result_review_button"), "A reviewed controls are missing"
        section.prepare_result_review_button.clicks += 1
        _publish(state)
        section.approve_result_review_button.clicks += 1
        _publish(state)
        stage2 = workflow.a_result_review
        readable = re.sub(r"<details\b[^>]*>.*?</details>", "",
                          section.result_review_evidence.object, flags=re.S)
        assert "<details" in section.result_review_evidence.object
        assert "result_sha256" not in readable and "evidence_sha256" not in readable
        assert not re.search(r"[0-9a-f]{64}", readable)
        assert "result_sha256" in section.result_review_evidence.object
        region = workflow.result.region_results[0]
        # Step 6 opens on 6.1; its button is the one next action.
        assert [item["status"] for item in section.save_substeps()] == [
            "current", "waiting", "waiting"]
        assert section.prepare_figure_button.color == "primary"
        assert "Prepare the figure and CSV first (6.1)." in section.approve_gate.object
        assert "Available after the final approval (6.2)." in section.save_gate.object
        # An incomplete figure cannot be submitted, and the page names what is missing.
        assert section.prepare_figure_button.disabled
        assert "Figure type" in section.reviewed_reason.object
        section.figure_type_select.value = "native_fit_residual"
        section.figure_region_select.value = region.region.region_id
        section.figure_record_select.value = region.fits[0].filepath
        section.figure_width_input.value = 180.0
        section.figure_height_input.value = 180.0
        assert section.prepare_figure_button.disabled
        assert "Components (at least one)" in section.reviewed_reason.object
        assert "Figure type" not in section.reviewed_reason.object
        section.figure_components_select.value = [0]
        assert not section.prepare_figure_button.disabled
        section.figure_form._submit()
        _publish(state)
        prepared = workflow.a_prepared_figure
        data = workflow.a_prepared_data
        assert prepared is not None and data is not None
        assert section.reviewed_export_button.disabled
        # 6.1 folds to one line; "Edit" reopens it without changing anything.
        assert [item["status"] for item in section.save_substeps()] == [
            "done", "current", "waiting"]
        assert section.figure_inputs.visible is False
        assert section.edit_figure_button.visible is True
        assert "Raw-data fit and residual · R1 · Component 1 · 1 record · 180 × 180 mm" \
            in section.prepared_summary.object
        assert prepared.prepared_sha256[:12] in section.prepared_files.object
        assert section.approve_figure_button.color == "primary"
        assert section.approve_gate.object == ""
        section.edit_figure_button.clicks += 1
        assert section.figure_inputs.visible is True
        assert workflow.a_prepared_figure is prepared
        destination = tmp_path / "reviewed-a"
        section.export_path.value = str(destination)
        section.figure_approval_form._submit()
        _publish(state)
        assert not section.reviewed_export_button.disabled
        assert [item["status"] for item in section.save_substeps()] == [
            "done", "done", "current"]
        assert section.reviewed_export_button.color == "primary"
        assert section.save_gate.object == ""
        section.figure_height_input.value = 200.0
        assert section.reviewed_export_button.disabled
        assert workflow.a_figure_review is None
        assert workflow.a_result_review is stage2
        section.figure_form._submit()
        _publish(state)
        assert workflow.a_prepared_figure.rows is prepared.rows
        section.figure_approval_form._submit()
        _publish(state)
        section.reviewed_export_button.clicks += 1
        _publish(state)
        manifest = json.loads((destination / "manifest.json").read_bytes())
        assert manifest["receipt"]["prepared_sha256"] == workflow.a_prepared_figure.prepared_sha256
        assert (destination / "figure.png").read_bytes() == workflow.a_prepared_figure.asset("png")
        assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes
        assert {item["status"] for item in section.save_substeps()} == {"done"}
        assert str(workflow.a_reviewed_export) in section.export_paths.object
        assert str(workflow.a_reviewed_export) not in section.export_paths.object.split("<details", 1)[0]
    finally:
        workflow.close()


def test_c_controls_require_final_approval_and_capture_destination(tmp_path):
    ready = _ready_c(tmp_path)
    workflow = ready["workflow"]
    stage2 = ready["result_review"]
    state = SessionState(workflow)
    try:
        section = PotentialResponseSection(state)
        assert hasattr(section, "approve_figure_button"), "C reviewed save controls are missing"
        section.figure_type_select.value = "native_fit_residual"
        selection = ready["selection"]
        section.figure_group_select.value = selection.group_id
        section.figure_model_select.value = selection.model_id
        section.figure_record_select.value = selection.record_id
        section.figure_width_input.value = 180.0
        section.figure_height_input.value = 180.0
        section.figure_form._submit()
        _publish(state)
        prepared = workflow.potential_prepared_figure
        data = workflow.potential_prepared_data
        assert prepared is not None and data is not None
        assert [item["status"] for item in section.save_substeps()] == [
            "done", "current", "waiting"]
        assert section.figure_inputs.visible is False
        assert section.approve_figure_button.color == "primary"
        destination = tmp_path / "reviewed-c"
        section.export_path.value = str(destination)
        assert section.reviewed_export_button.disabled
        section.figure_approval_form._submit()
        _publish(state)
        assert not section.reviewed_export_button.disabled
        section.export_path.value = str(tmp_path / "changed")
        assert workflow.potential_figure_review is None
        assert workflow.potential_result_review is stage2
        assert workflow.potential_prepared_figure is prepared
        assert section.reviewed_export_button.disabled
        section.export_path.value = str(destination)
        section.figure_approval_form._submit()
        _publish(state)
        section.reviewed_export_button.clicks += 1
        _publish(state)
        assert workflow.potential_reviewed_export == destination / "manifest.json"
        assert {item["status"] for item in section.save_substeps()} == {"done"}
        assert not (tmp_path / "changed").exists()
        assert (destination / "figure.png").read_bytes() == prepared.asset("png")
        assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes
    finally:
        workflow.close()
