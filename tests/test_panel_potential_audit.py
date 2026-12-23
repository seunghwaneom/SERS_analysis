"""Panel potential audit."""

from __future__ import annotations

import copy
import json
from panel_potential_fixtures import session, section


def test_published_result_audit_render_is_read_only_and_keeps_contexts_separate(
        session, section, tmp_path):
    class PublishedPayload:
        def __init__(self, payload):
            self.payload = copy.deepcopy(payload)

        def to_payload(self):
            return copy.deepcopy(self.payload)

    class Reference:
        def __init__(self, digest):
            self.sha256 = digest

    payload = {
        "status": "partial",
        "settings": {"window_cm1": [1700.0, 2400.0], "max_nfev": 1200},
        "groups": [{
            "group_id": "g-a",
            "record_ids": ["native-2", "native-1"],
            "models": {
                "RS": {
                    "status": "qualified",
                    "flags": ["noise_not_converged"],
                    "records": [{"record_id": "native-2"}],
                    "covariance": None,
                    "wrss": 10.0,
                    "penalty": 3.0,
                    "objective": -5.0,
                    "logdet": 2.0,
                    "neg2_log_likelihood": 900.0,
                    "aicc": 901.0,
                    "bic": 902.0,
                    "n_points": 12,
                    "n_parameters": 4,
                    "information_criterion_scope": "stored scope",
                    "profile_id": "profile-a",
                    "background": {"method": "spline"},
                    "noise": {
                        "model": "ar1", "rho": 0.2, "sigma": 2.0,
                        "status": "not_converged", "converged": False,
                        "history": [{
                            "iteration": "final_consistency_check_0",
                            "delta": 0.2,
                        }],
                    },
                    "optimizer": {
                        "status": "converged", "converged": True,
                        "starts_requested": 3, "starts_evaluated": 3,
                        "final_noise_starts": 3, "continuations": 2,
                        "total_nfev": 40,
                    },
                    "starts": [{
                        "start": 0, "noise_iteration": 0, "success": True,
                        "optimizer_message": "stored", "nfev": 10,
                    }],
                    "continuations": [],
                    "final_start_solutions": [],
                },
            },
        }],
    }
    published = PublishedPayload(payload)
    workflow = session.workflow
    workflow._state.potential_result = published
    workflow._state.potential_result_ref = Reference("result-digest")
    workflow._state.potential_evidence_ref = Reference("evidence-digest")
    workflow.busy = True  # Skip existing figure work; this test exercises only UI.
    before_payload = json.dumps(
        published.payload, ensure_ascii=False, sort_keys=True,
    )
    refs = (workflow.potential_result_ref, workflow.potential_evidence_ref)

    section.render()

    details = section.result_details.object
    assert "objective = WRSS + penalty" in details
    assert "neg2_log_likelihood = objective - penalty" in details
    assert "-5.0" in details
    assert "final_consistency_check_0" in details
    assert "not an independent start" in details
    assert "noise_status" in details
    assert "optimizer_status" in details
    assert "unavailable" in details
    assert json.dumps(published.payload, ensure_ascii=False, sort_keys=True) == before_payload
    assert (workflow.potential_result_ref, workflow.potential_evidence_ref) == refs

    section.export_path.value = str(tmp_path / "different-destination")

    assert json.dumps(published.payload, ensure_ascii=False, sort_keys=True) == before_payload
    assert (workflow.potential_result_ref, workflow.potential_evidence_ref) == refs

    payload["groups"][0]["models"]["RS"]["flags"] = []
    workflow._state.potential_result = PublishedPayload(payload)
    section.render()
    assert section.result_warnings.object == ""
    del payload["groups"][0]["models"]["RS"]["flags"]
    workflow._state.potential_result = PublishedPayload(payload)
    section.render()
    assert section.result_warnings.object == ""


def test_attempt_audit_keeps_exact_producer_noise_and_score_fields():
    from sers_panel.sections.potential import _audit_entry_fields, _audit_sequence_html

    entry = {
        "objective": 11.0,
        "evidence": {
            "start": 0, "noise_iteration": 5, "noise_rho": 0.0,
            "noise_sigma": 2.5, "final_noise_pass": True,
            "success": False, "optimizer_message": "budget exhausted",
            "nfev": 0, "objective": 99.0,
        },
    }
    fields = _audit_entry_fields(entry, final_solution=True)
    assert fields["label"] == 0
    assert fields["noise_rho"] == 0.0
    assert fields["noise_sigma"] == 2.5
    assert fields["nfev"] == 0
    assert fields["success"] is False
    assert fields["objective"] == 11.0
    html = _audit_sequence_html("final_start_solutions", [entry], final_solution=True)
    assert "<th>noise_rho</th>" in html
    assert "<th>noise_sigma</th>" in html
    assert "<td>11.0</td>" in html
    missing = _audit_entry_fields({"label": "unqualified", "message": "unqualified"})
    assert missing["label"] == "not recorded"
    assert missing["message"] == "not recorded"
