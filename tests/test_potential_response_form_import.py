"""Existing settings JSON and guided controls share the same schema boundary."""
from dataclasses import replace
import json

import pytest

from sers_core import workspace_ux as ux
from sers_core.potential_response_form import (
    parse_potential_response_form,
    potential_response_form_from_settings,
)
from sers_core.potential_response_types import BandRole, PotentialResponseSettings


def _settings() -> PotentialResponseSettings:
    return PotentialResponseSettings(
        bands=(BandRole("CN", "cn", (2200.0, 2260.0), "researcher"),),
        models=("RS",),
        seed=81,
        slope_bounds_cm1_per_v=(-73.0, 92.0),
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_existing_and_form_json_preserve_settings_and_bind_review(wrapped):
    original = _settings()
    payload = (
        potential_response_form_from_settings(original) if wrapped
        else original.to_dict()
    )

    parsed = ux.parse_settings_import(
        json.dumps(payload), review_input_sha256="a" * 64
    )

    assert parsed.to_dict() == replace(
        original, review_input_sha256="a" * 64
    ).to_dict()


def test_json_import_rejects_unknown_fields_and_conflicting_review():
    payload = _settings().to_dict()
    payload["unsupported_policy"] = True
    with pytest.raises(ValueError, match="Unknown"):
        ux.parse_settings_import(json.dumps(payload), review_input_sha256="a" * 64)

    payload = replace(_settings(), review_input_sha256="b" * 64).to_dict()
    with pytest.raises(ValueError, match="conflict"):
        ux.parse_settings_import(json.dumps(payload), review_input_sha256="a" * 64)


def test_fractional_optimizer_budget_is_not_silently_truncated():
    original = _settings()
    values = ux.settings_form_values(original)
    values["starts"] = 1.5

    payload = ux.settings_payload_from_values(
        values, retained=original, window_cm1=original.window_cm1
    )
    form = potential_response_form_from_settings(original)
    form["settings"] = payload

    with pytest.raises(ValueError, match="positive integer"):
        parse_potential_response_form(form)


def test_browser_mode_rejects_multiple_sources_without_choosing_the_first():
    values = {
        "source_mode": "browser",
        "source": "/typed-source",
        "browse": [{"path": "/experiment-a"}, {"path": "/experiment-b"}],
    }
    selection = ux.source_selection(values)
    assert selection["error"] is not None
    assert selection["path"] == ""

    values["source_mode"] = "text"
    assert ux.source_selection(values)["path"] == "/typed-source"


def test_result_summary_preserves_qualified_flags_and_missing_covariance():
    payload = {"groups": [{"group_id": "g1", "models": {"RS": {
        "status": "qualified",
        "flags": ["noise_not_converged", "covariance_unavailable"],
        "covariance": None,
        "records": [{"record_id": "r1"}],
    }}}]}
    row, = ux.potential_model_rows(payload)
    assert row["status"] == "qualified"
    assert row["flags"] == "noise_not_converged, covariance_unavailable"
    assert row["covariance_available"] is False
    assert row["fit_records"] == 1


def test_model_rows_preserve_stored_scores_and_separate_audit_sequences():
    payload = {
        "settings": {
            "window_cm1": [1700.0, 2400.0],
            "max_nfev": 1200,
            "noise_max_iterations": 5,
        },
        "groups": [{
            "group_id": "g-native",
            "record_ids": ["record-b", "record-a"],
            "models": {
                "RS": {
                    "status": "qualified",
                    "flags": ["optimizer_not_converged"],
                    "records": [{"record_id": "record-b"}],
                    "covariance": None,
                    "wrss": 11.25,
                    "penalty": 7.5,
                    # Deliberately inconsistent values are producer evidence;
                    # this projection must not recalculate them.
                    "objective": -999.0,
                    "logdet": 4.25,
                    "neg2_log_likelihood": 123.0,
                    "aicc": 456.0,
                    "bic": 789.0,
                    "n_points": 17,
                    "n_parameters": 9,
                    "information_criterion_scope": "stored nominal scope",
                    "profile_id": "observed-profile",
                    "background": {"method": "spline", "curvature_penalty": 2.0},
                    "noise": {
                        "model": "ar1", "rho": 0.25, "sigma": 1.75,
                        "status": "not_converged", "converged": False,
                        "history": [
                            {"iteration": 0, "delta": 0.4},
                            {
                                "iteration": "final_consistency_check_0",
                                "delta": 0.01,
                            },
                        ],
                    },
                    "optimizer": {
                        "status": "not_converged", "converged": False,
                        "starts_requested": 3, "starts_evaluated": 3,
                        "final_noise_starts": 3, "continuations": 6,
                        "total_nfev": 88,
                    },
                    "starts": [
                        {
                            "start": 0, "noise_iteration": 0,
                            "success": False, "optimizer_message": "failed",
                            "nfev": 12,
                        },
                    ],
                    "continuations": [
                        {
                            "start": "continuation_1:0", "noise_iteration": 1,
                            "final_noise_pass": True, "success": True,
                            "optimizer_message": "ok", "nfev": 8,
                        },
                    ],
                    "final_start_solutions": [
                        {
                            "objective": -999.0,
                            "evidence": {
                                "start": "continuation_1:0",
                                "noise_iteration": 1,
                                "final_noise_pass": True,
                                "success": True,
                                "optimizer_message": "ok",
                                "nfev": 8,
                            },
                        },
                    ],
                },
            },
        }],
    }

    row, = ux.potential_model_rows(payload)

    assert row["record_ids"] == ["record-b", "record-a"]
    assert row["declared_window_cm1"] == [1700.0, 2400.0]
    assert row["objective"] == -999.0
    assert row["neg2_log_likelihood"] == 123.0
    assert row["noise_status"] == "not_converged"
    assert row["optimizer_status"] == "not_converged"
    assert row["declared_max_nfev"] == 1200
    assert row["declared_noise_max_iterations"] == 5
    assert "optimizer_max_nfev" not in row
    assert "noise_max_iterations" not in row
    assert row["starts"][0]["start"] == 0
    assert row["continuations"][0]["final_noise_pass"] is True
    assert row["final_start_solutions"][0]["evidence"]["nfev"] == 8
    assert row["noise_history"][1]["iteration"] == "final_consistency_check_0"


def test_model_rows_keep_failed_and_not_attempted_missing_evidence_explicit():
    payload = {
        "groups": [{
            "group_id": "g",
            "models": {
                "failed": {
                    "status": "failed", "flags": ["model_exception"],
                    "records": [], "noise": {"status": "failed"},
                    "optimizer": {"status": "failed", "converged": False},
                },
                "not_attempted": {
                    "status": "not_attempted", "flags": [],
                    "records": [], "noise": {"status": "not_estimated"},
                    "optimizer": {"status": "not_attempted", "converged": False},
                },
            },
        }],
    }

    rows = ux.potential_model_rows(payload)

    assert [row["status"] for row in rows] == ["failed", "not_attempted"]
    assert all(row["fit_records"] == 0 for row in rows)
    assert all(row["noise_model"] == "unavailable" for row in rows)
    assert all(row["noise_status"] in {"failed", "not_estimated"} for row in rows)
    assert all(row["optimizer_starts_requested"] == "not recorded" for row in rows)
    assert all(row["declared_max_nfev"] == "not recorded" for row in rows)
    assert all(row["declared_noise_max_iterations"] == "not recorded" for row in rows)
    assert all(row["aicc"] == "unavailable" for row in rows)
