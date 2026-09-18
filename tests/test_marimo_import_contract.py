"""Existing settings JSON and guided controls share the same schema boundary."""
from dataclasses import replace
import json

import pytest

from sers_core import marimo_ux as ux
from sers_core.marimo_potential_response_form import (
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
