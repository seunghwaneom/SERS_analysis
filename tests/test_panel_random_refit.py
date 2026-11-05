"""Panel retry controls expose core eligibility and recorded objective selection."""
import json
import xml.etree.ElementTree as ET

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState


def test_random_refit_is_disabled_without_a_final_result():
    workflow = SessionWorkflow()
    try:
        controls = ResultSection(SessionState(workflow)).random_refit
        controls.render()

        assert controls.button.disabled
        root = ET.fromstring(controls.note.object)
        assert root.attrib["data-retry-reason"] == "no_final_result"
        assert controls.download.disabled
    finally:
        workflow.close()


def test_random_refit_obeys_busy_state_and_core_eligibility(monkeypatch):
    workflow = SessionWorkflow()
    try:
        monkeypatch.setattr(SessionWorkflow, "random_refit_status", property(lambda _self: {
            "eligible": True, "reason": "eligible", "target_count": 2,
            "seed": 7, "fit_attempts": 6,
        }))
        controls = ResultSection(SessionState(workflow)).random_refit
        controls.render()
        assert not controls.button.disabled
        workflow.busy = True

        controls.render()

        assert controls.button.disabled
    finally:
        workflow.busy = False
        workflow.close()


def test_retry_receipt_shows_losses_and_permission_changes_without_interpreting_selection(monkeypatch):
    workflow = SessionWorkflow()
    before = {
        "spot_id": "A", "sweep_id": "SPOTA1", "component_id": "<component>",
        "center_quantification": "allowed", "trend_quantification": "allowed",
        "reasons": [],
    }
    after = {**before, "trend_quantification": "withheld", "reasons": ["severe_nonlinearity"]}
    receipt = {
        "schema": "sers-random-refit/v1", "seed": 7, "attempts": 6,
        "target_count": 1, "adopted": True,
        "selection": "minimum_native_weighted_sse_including_original",
        "rows": [{
            "region_id": "region-1", "matrix_id": "<matrix>",
            "prior_loss": 100.0, "retry_loss": 90.0, "selected_loss": 90.0,
            "selected": "retry", "before_permissions": [before],
            "after_permissions": [after], "rng_seed": 123, "audit": {},
        }],
    }
    try:
        monkeypatch.setattr(SessionWorkflow, "random_refit_receipt",
                            property(lambda _self: receipt))
        controls = ResultSection(SessionState(workflow)).random_refit

        controls.render()

        root = ET.fromstring(controls.receipt.object)
        row, = root.findall(".//*[@data-selected]")
        assert row.attrib["data-selected"] == "retry"
        assert row.attrib["data-prior-loss"] == "100.0"
        assert row.attrib["data-retry-loss"] == "90.0"
        transition, = root.findall(".//*[@data-after-trend]")
        assert transition.attrib["data-before-trend"] == "allowed"
        assert transition.attrib["data-after-trend"] == "withheld"
        assert root.find(".//component") is None
        assert not controls.download.disabled
        assert json.loads(controls.receipt_bytes().getvalue()) == receipt
    finally:
        workflow.close()
