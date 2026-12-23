"""Panel potential guided approval."""

from __future__ import annotations

import json
import shutil
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState
from panel_potential_guided_fixtures import C_SOURCE, session, section, wait, reviewed, fill_roles


def test_review_needs_loaded_records_and_a_chosen_experiment(session, section, tmp_path):
    source = tmp_path / "C"
    shutil.copytree(C_SOURCE, source)
    assert section.load_button.disabled is True
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert section.load_button.disabled is False
    assert section.review_button.disabled is True
    assert "experiment" in section.review_reason.object
    wait(session, lambda: setattr(
        section.load_button, "clicks", section.load_button.clicks + 1))
    assert section.experiment_button.disabled is False
    section._on_experiment(None)
    assert section.review_button.disabled is False
    assert section.apply_button.disabled is True


def test_the_review_exposes_candidates_and_a_hash_without_fitting(session, section, tmp_path):
    reviewed(session, section, tmp_path)
    review = session.workflow.potential_review
    assert review["input_sha256"] in section.review_evidence.object
    assert len(section.review_table.value) == len(section._candidate_bounds) > 0
    assert section.source_table.visible is True
    assert len(section.source_table.value) == 5
    assert session.workflow.potential_result is None
    assert section.apply_button.disabled is False
    assert section.approve_button.disabled is True


def test_roles_are_applied_through_the_adapter_and_bound_to_the_review(
        session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section._on_apply_roles(None)
    assert session.notice == "", session.notice
    settings = session.workflow.potential_settings
    assert settings is not None
    assert settings.review_input_sha256 == session.workflow.potential_review["input_sha256"]
    roles = {band.role: band for band in settings.bands}
    assert set(roles) == {"CN", "CC_low", "CC_mid", "CC_high", "band_2176"}
    assert settings.cc_window_cm1 == settings.window_cm1
    assert roles["CC_mid"].origin == "manual"
    assert roles["CC_mid"].candidate_id == "manual-mid"
    assert tuple(settings.models) == ("RS",)
    assert section.applied_table.visible is True
    assert section.approve_button.disabled is False
    assert section.run_button.disabled is True
    assert session.workflow.potential_approved is False


def test_a_manual_row_without_rationale_is_refused_not_repaired(session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section.roles["CC_mid"].rationale.value = ""
    section._on_apply_roles(None)
    assert session.notice
    assert session.workflow.potential_settings is None


def test_an_incomplete_cc_triplet_is_refused_by_the_core(session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section.roles["CC_high"].use.value = False
    section._on_apply_roles(None)
    assert session.notice
    assert session.workflow.potential_settings is None


def test_approval_binds_the_current_review_and_clears_on_change(session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section._on_apply_roles(None)
    section.approve_button.clicks += 1
    session.refresh(force=True)
    assert session.workflow.potential_approved is True
    import re

    markup = section.approval_evidence.object
    visible = re.sub(r"<details\b[^>]*>.*?</details>", "", markup, flags=re.S)
    assert "<details>" in markup and "<summary>Details</summary>" in markup
    assert "approved&quot;: true" in markup
    assert session.workflow.potential_review["input_sha256"] in markup
    assert "approved&quot;" not in visible
    assert not re.search(r"[0-9a-f]{64}|\{&quot;", visible)
    assert section.run_button.disabled is False

    # An identical re-apply keeps the approval; a changed setting clears it.
    section._on_apply_roles(None)
    assert session.workflow.potential_approved is True
    section.settings_controls["seed"].value = int(payload["seed"]) + 1
    section._on_apply_roles(None)
    assert session.workflow.potential_approved is False
    assert section.run_button.disabled is True


def test_the_approved_run_produces_a_result_and_the_export_is_offered(
        session, section, tmp_path):
    payload = reviewed(session, section, tmp_path)
    fill_roles(section, payload)
    section._on_apply_roles(None)
    section.approve_button.clicks += 1
    session.refresh(force=True)
    wait(session, lambda: section._on_run(None))
    assert session.workflow.error is None, session.workflow.error
    result = session.workflow.potential_result
    assert result is not None
    assert "observed_profile_uncalibrated" in section.result_summary.object
    assert section.model_table.visible is True
    assert section.export_button.disabled is False
    assert section.form_download.disabled is False
    exported = json.loads(section._form_json_bytes().getvalue().decode("utf-8"))
    assert exported["schema_version"] == "sers-potential-response-form/v1"
    assert [band["role"] for band in exported["bands"]] == [
        band.role for band in session.workflow.potential_settings.bands]


def test_unsaved_joint_fit_needs_a_matching_confirmation_only_for_its_own_changes(tmp_path):
    from tests.test_reviewed_workflow import _approved_bound_joint

    workflow = _approved_bound_joint(tmp_path)
    try:
        workflow.run_approved_potential_response()
        original = workflow.potential_result
        final = workflow.result
        state = SessionState(workflow)
        section = PotentialResponseSection(state)
        section.summary_layout()
        section._hydrate()
        assert state.unsaved_result_lanes == ("a_result", "joint_fit_c_result")
        section.apply_button.clicks += 1
        assert state._discard_armed is None and workflow.potential_approved
        assert workflow.potential_result is original

        section.run_button.clicks += 1
        assert not workflow.busy and workflow.potential_result is original
        assert 'role="alert"' in section.run_discard_notice.object
        assert "step 4 final result" not in section.run_discard_notice.object
        seed = section.settings_controls["seed"]
        seed.value += 1
        section.apply_button.clicks += 1
        assert section.run_discard_notice.object == ""
        assert 'role="alert"' in section.apply_discard_notice.object
        assert workflow.potential_result is original and workflow.potential_approved

        # Replacing file contents at the same path must require fresh consent.
        path = tmp_path / "replacement.json"
        section.settings_import_path.value = str(path)
        expected_seed = seed.value + 1
        for new_seed in (seed.value, expected_seed):
            payload = dict(workflow.potential_settings.to_dict(), seed=new_seed)
            path.write_text(json.dumps(payload), encoding="utf-8")
            section.import_button.clicks += 1
            assert 'role="alert"' in section.import_discard_notice.object
            assert workflow.potential_result is original and workflow.potential_approved
        section.import_button.clicks += 1
        assert workflow.potential_settings.seed == seed.value == expected_seed
        assert workflow.potential_result is None and not workflow.potential_approved
        assert workflow.result is final and state._discard_armed is None
        # Step 4 is still unsaved, but changing only step 5 no longer retires data.
        seed.value += 1
        section.apply_button.clicks += 1
        assert workflow.potential_settings.seed == seed.value and state._discard_armed is None
    finally:
        workflow.close()
