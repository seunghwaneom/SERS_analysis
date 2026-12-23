"""Panel potential guided import."""

from __future__ import annotations

import json
from sers_panel.app import build_app
from panel_potential_guided_fixtures import session, section, reviewed, fill_roles


def test_hydration_rebuilds_the_rows_from_applied_settings(session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section._on_apply_roles(None)
    reviewer = next(b["confirmed_by"] for b in payload["bands"] if b["role"] == "CN")
    section.roles["CN"].confirmed_by.value = "someone else"
    section.roles["CC_mid"].use.value = False
    section._hydrate()
    assert section.roles["CN"].confirmed_by.value == reviewer
    assert section.roles["CC_mid"].use.value is True
    assert section.roles["CC_mid"].manual_candidate.value == "manual-mid"


def test_file_import_updates_advanced_row_marker(session, tmp_path):
    app = build_app(session)
    section = app.sections["potential"]
    payload = reviewed(session, section, tmp_path)
    payload["seed"] += 1
    payload["review_input_sha256"] = session.workflow.potential_review["input_sha256"]
    imported = tmp_path / "form.json"
    from sers_core.potential_response_form import potential_response_form_from_settings
    from sers_core.potential_response_types import PotentialResponseSettings

    form = potential_response_form_from_settings(PotentialResponseSettings.from_dict(payload))
    imported.write_text(json.dumps(form), encoding="utf-8")
    section.settings_import_path.value = str(imported)
    section._on_apply_json(None)
    assert session.notice == "", session.notice
    assert section.settings_controls["seed"].value == payload["seed"]
    marker = next(row for row in app.advanced_rows
                  if row["widget"] is section.settings_controls["seed"])
    assert marker["changed"] is True
    assert "changed from default" in marker["pane"].object


def test_the_settings_json_import_uses_the_same_adapter(session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    payload["review_input_sha256"] = session.workflow.potential_review["input_sha256"]
    imported = tmp_path / "settings.json"
    imported.write_text(json.dumps(payload), encoding="utf-8")
    section.settings_import_path.value = str(imported)
    section._on_apply_json(None)
    assert session.notice == "", session.notice
    assert session.workflow.potential_settings is not None
    # The import hydrated the guided rows, so a re-apply cannot regress.
    assert section.roles["CC_mid"].origin.value == "manual"
    # The imported cc_window_cm1 (same observed window) survives a re-apply.
    assert section._cc_window(payload["window_cm1"]) == tuple(payload["cc_window_cm1"])
    wrapped = json.loads(section._form_json_bytes().getvalue().decode("utf-8"))
    imported.write_text(json.dumps(wrapped), encoding="utf-8")
    section._on_apply_json(None)
    assert session.notice == ""
    assert session.workflow.potential_settings.review_input_sha256 == payload["review_input_sha256"]
    imported.write_text(json.dumps({**payload, "unexpected": 1}), encoding="utf-8")
    section._on_apply_json(None)
    assert session.notice
