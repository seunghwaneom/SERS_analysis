"""The guided workspace C, driven end to end without a browser.

Raw records are loaded and one experiment chosen before any review; the
review produces a hash and candidates but no fit; roles are applied against
that review through the lossless adapter; approval binds the current
review and settings; only then may the run start. Each step is asserted on
the real SessionWorkflow so a gate that drifts from the core fails here.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from threading import Event

import pytest

from sers_core.session_workflow import (
    JointRegionProposal, JointRoleProposal, SessionWorkflow,
)
from sers_panel.app import build_app
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState

FIXTURE = Path(__file__).parent / "fixtures" / "panel_potential_guided"
C_SOURCE = FIXTURE / "C_observed_potential_response"
C_SETTINGS = FIXTURE / "C_potential_settings.json"


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def section(session):
    return PotentialResponseSection(session)


def wait(session, trigger):
    """Publish the exact background operation triggered for this assertion."""
    workflow = session.workflow
    generation = workflow._generation + 1
    completed = Event()

    def record_completion():
        if workflow._generation == generation and not workflow.busy:
            completed.set()

    session.subscribe(record_completion)
    trigger()
    assert workflow._generation == generation
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=120)
        assert not worker.is_alive(), workflow.status
    session.refresh(force=True)
    assert completed.is_set(), workflow.status


def reviewed(session, section, tmp_path):
    """Source applied, records loaded, experiment chosen, raw review done."""
    source = tmp_path / "C"
    shutil.copytree(C_SOURCE, source)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.potential_source
    assert section.load_button.disabled is False
    wait(session, lambda: setattr(
        section.load_button, "clicks", section.load_button.clicks + 1))
    assert session.workflow.potential_experiments
    assert section.experiment_select.value, "a single experiment is preselected"
    section._on_experiment(None)
    assert session.workflow.potential_experiment_id
    assert len(session.workflow.potential_records) == 5
    assert section.review_button.disabled is False
    wait(session, lambda: setattr(
        section.review_button, "clicks", section.review_button.clicks + 1))
    assert session.workflow.potential_review is not None
    assert session.workflow.potential_result is None
    return json.loads(C_SETTINGS.read_text(encoding="utf-8"))


def fill_roles(section, settings_payload):
    """Enter the acceptance bands through the ordinary role rows, no JSON."""
    by_role = {band["role"]: band for band in settings_payload["bands"]}
    available = set(section._candidate_bounds)
    for role, band in by_role.items():
        row = section.roles[role]
        row.use.value = True
        row.confirmed_by.value = band["confirmed_by"]
        row.low.value, row.high.value = band["bounds_cm1"]
        if band["origin"] == "manual":
            row.origin.value = "manual"
            row.manual_candidate.value = band["candidate_id"]
            row.rationale.value = band["rationale"]
        else:
            assert band["candidate_id"] in available, role
            row.candidate.value = band["candidate_id"]
    controls = section.settings_controls
    controls["models"].value = list(settings_payload["models"])
    for key in ("starts", "max_nfev", "seed", "noise_max_iterations"):
        controls[key].value = int(settings_payload[key])
    controls["noise_model"].value = settings_payload["noise_model"]
    controls["noise_tolerance"].value = float(settings_payload["noise_tolerance"])


def test_opt_in_uses_bridge_and_prefills_editable_grouped_component_rows(
        session, section, monkeypatch):
    from types import SimpleNamespace

    workflow = session.workflow
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())
    proposals = (
        JointRegionProposal("region-1", "region-1", (2180.0, 2260.0), (
            JointRoleProposal("region-1", 0, "region-1_component_1", "reviewed-1",
                              (2190.0, 2210.0), "automatic"),
            JointRoleProposal("region-1", 1, "region-1_component_2", "manual-2",
                              (2230.0, 2250.0), "manual"),
        )),
    )
    calls = []

    def bridge():
        calls.append("bridge")
        workflow._state.joint_role_proposals = proposals
        workflow._state.potential_review = {
            "input_sha256": "a" * 64,
            "window_cm1": (2180.0, 2260.0),
            "candidate_set": {"candidates": [{
                "candidate_id": "reviewed-1", "center_cm1": 2200.0,
                "width_cm1": 20.0,
            }]},
        }
        return workflow._state.potential_review

    monkeypatch.setattr(workflow, "initialize_joint_from_confirmed_a", bridge)
    section.summary_layout()  # The app composes this before any click.
    # The synthetic review has no file-backed native admission; the core bridge
    # tests verify that attachment separately. Keep actual worker/poll routing.
    monkeypatch.setattr(workflow, "_verify_potential_current_files",
                        lambda *_args, **_kwargs: None)
    wait(session, lambda: setattr(section.joint_button, "clicks",
                                  section.joint_button.clicks + 1))
    assert calls == ["bridge"]
    assert workflow.error is None, workflow.error
    assert section._joint_lane is not None and section._joint_lane.visible is True
    assert list(section.joint_roles) == ["region-1_component_1", "region-1_component_2"]
    first = section.joint_roles["region-1_component_1"]
    second = section.joint_roles["region-1_component_2"]
    assert first.candidate.value == "reviewed-1"
    assert first.origin.value == "automatic"
    assert second.manual_candidate.value == "manual-2"
    assert second.origin.value == "manual"
    assert second.rationale.value == ""
    assert first.confirmed_by.value == second.confirmed_by.value == ""
    second.rationale.value = "analyst evidence"
    first.confirmed_by.value = second.confirmed_by.value = "analyst"
    assert [row["candidate_id"] for row in section._role_rows()] == [
        "reviewed-1", "manual-2",
    ]
    assert [row["confirmed_by"] for row in section._role_rows()] == [
        "analyst", "analyst",
    ]
    assert "CC_low" not in section.joint_roles
    assert section.settings_controls["models"].value  # C defaults, not A family.


def test_real_confirmed_a_source_opens_c_raw_review_with_editable_roles(tmp_path):
    from tests.test_reviewed_a_publication import resolved_a_workflow

    workflow = resolved_a_workflow(tmp_path)
    state = SessionState(workflow)
    section = PotentialResponseSection(state)
    try:
        assert workflow.potential_review is None
        assert workflow.potential_result is None
        wait(state, lambda: setattr(section.joint_button, "clicks",
                                    section.joint_button.clicks + 1))
        assert workflow.error is None, workflow.error
        assert workflow.potential_review is not None
        assert workflow.joint_role_proposals
        assert len(section.joint_roles) == sum(
            len(group.rows) for group in workflow.joint_role_proposals)
        assert len(workflow.potential_records) == len(workflow.result.raw_records)
        assert section.apply_button.disabled is False
        assert section.run_button.disabled is True
        assert workflow.potential_result is None
        assert all(row.confirmed_by.value == "" for row in section.joint_roles.values())
        for row in section.joint_roles.values():
            row.confirmed_by.value = "analyst"
            if row.origin.value == "manual":
                row.rationale.value = "reviewed native band"
        low, high = workflow.potential_window_cm1
        section._on_apply_roles(None)
        assert state.notice == "", state.notice
        assert workflow.potential_settings is not None
        # No CC input in the Panel: cc_window_cm1 follows the observed window.
        assert workflow.potential_settings.cc_window_cm1 == (low, high)
        assert workflow.potential_settings.review_input_sha256 == (
            workflow.potential_review["input_sha256"])
        assert [band.role for band in workflow.potential_settings.bands] == list(section.joint_roles)
        assert workflow.potential_approved is False
        assert workflow.potential_result is None
        # The check now reports the applied values, and approval is next.
        assert "Applied: these" in section.role_check.object
        assert section.approve_button.color == "primary"
        assert section.apply_button.color == "default"
        seed = section.settings_controls["seed"].value
        section.settings_controls["seed"].value = seed + 1
        assert "Changed since the last apply." in section.role_check.object
        section.settings_controls["seed"].value = seed
        assert "Applied: these" in section.role_check.object
    finally:
        workflow.close()


def test_joint_layout_has_no_second_source_or_experiment_intake(session, section):
    layout = section.summary_layout()
    def descendants(container):
        for child in getattr(container, "objects", ()):
            yield child
            yield from descendants(child)
    parts = tuple(descendants(layout))
    assert section.form.widgets["source"] not in parts
    assert section.load_button not in parts
    assert section.experiment_select not in parts
    assert section.experiment_button not in parts
    assert section.joint_button in parts
    assert section._joint_lane is not None and section._joint_lane.visible is False


def test_potential_summary_counts_full_source_records_separately_from_component_rows(
        session, section, monkeypatch):
    from types import SimpleNamespace
    from sers_core.staged_result_projection import StagedResultRow

    rows = (
        StagedResultRow("r1", "r1", "SPOTA/shared.asc", "SPOTA", -0.6, "PV", 2,
                        "component-0", 2224.0, 100.0, None, 4.0, 1.0, (), None),
        StagedResultRow("r1", "r1", "SPOTA/shared.asc", "SPOTA", -0.6, "PV", 2,
                        "component-1", 2226.0, 80.0, None, 4.0, 1.0, (), None),
        StagedResultRow("r1", "r1", "SPOTB/shared.asc", "SPOTB", -0.6, "PV", 2,
                        "component-0", 2225.0, 90.0, None, 4.0, 1.0, (), None),
        StagedResultRow("r1", "r1", "SPOTB/shared.asc", "SPOTB", -0.6, "PV", 2,
                        "component-1", 2227.0, 70.0, None, 4.0, 1.0, (), None),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: rows))
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())

    section._render_summary()

    assert 'data-source-record-count="2"' in section.summary_note.object
    assert 'data-component-row-count="4"' in section.summary_note.object


@pytest.mark.parametrize(("unit", "expected"), [(None, "units unknown"), ("photons", "photons")])
def test_component_height_uncertainty_keeps_shared_intensity_units(
    session, section, monkeypatch, unit, expected,
):
    from types import SimpleNamespace
    from sers_core.staged_result_projection import StagedResultRow
    from sers_core.workspace_ux import format_number_ko

    errors = (("component_0.height", 1.25), ("area", 3.5))
    row = StagedResultRow(
        "r1", "r1", "SPOTA/source.asc", "SPOTA", -0.6, "PV", 1,
        "component-0", 2224.0, 100.0, None, 4.0, 1.0, (), errors,
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: (row,)))
    record = SimpleNamespace(filepath=row.filepath, metadata={} if unit is None else {"intensity_units": unit})
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=(record,))

    section._render_summary()

    displayed = dict(part.split(": ", 1) for part in section.summary_table.value.iloc[0]["Uncertainty"].split(", "))
    assert displayed["component_0.height"] == f"{format_number_ko(1.25, 'uncertainty')} {expected}"
    assert displayed["area"] == f"{format_number_ko(3.5, 'uncertainty')} {expected}·cm⁻¹"
    assert row.standard_errors == errors


# -- order of operations -----------------------------------------------


def test_live_summary_plot_forwards_shared_result_units(session, section, monkeypatch):
    from sers_core import reviewed_a_publication as api
    from sers_core.plotting import _result_intensity_units
    from tests.test_reporting import _a_reference_result

    # Given: a resolved A result presented through the real stage-5 section.
    result = _a_reference_result("SPOTA1/source.asc")
    session.workflow._state.result = result
    expected_units = _result_intensity_units(result)
    assert expected_units is not None
    renderer = api._render_figure
    seen = []

    def capture(selection, rows, spec, **kwargs):
        figure = renderer(selection, rows, spec, **kwargs)
        seen.append((
            kwargs.get("intensity_units"),
            " ".join(figure.axes[1].get_ylabel().split()),
        ))
        return figure

    monkeypatch.setattr(api, "_render_figure", capture)
    section._render_summary()
    # When: select the confirmed region through its actual widget watcher.
    section.summary_region.value = "region-a"
    # Then: the live image and publication preparation use the same unit projection.
    assert len(seen) == 1
    assert seen[0][0] == expected_units
    assert expected_units in seen[0][1]
    assert "data:image/png;base64," in section.summary_plot.object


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


# -- step 5: optional joint-fit card, named role cards, role check ----------


def _joint_proposals():
    return (
        JointRegionProposal("region-1", "region-1", (2180.0, 2260.0), (
            JointRoleProposal("region-1", 0, "region-1_component_1", "reviewed-1",
                              (2190.0, 2210.0), "automatic"),
            JointRoleProposal("region-1", 1, "region-1_component_2", "manual-2",
                              (2230.0, 2250.0), "manual"),
        )),
    )


def _started_joint(session, monkeypatch, section=None):
    """A resolved A stand-in and a published C review with two role proposals."""
    from types import SimpleNamespace

    workflow = session.workflow
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    workflow._state.result = SimpleNamespace(
        plan=object(), draft=None, raw_records=(),
        region_results=(SimpleNamespace(region=SimpleNamespace(region_id="region-1")),))
    section = section or PotentialResponseSection(session)
    section.summary_layout()
    workflow._state.joint_role_proposals = _joint_proposals()
    workflow._state.potential_review = {
        "input_sha256": "a" * 64,
        "window_cm1": (2180.0, 2260.0),
        "candidate_set": {"candidates": [{
            "candidate_id": "reviewed-1", "center_cm1": 2200.0, "width_cm1": 20.0,
        }]},
    }
    session.refresh(force=True)
    return section


def _descendants(container):
    for child in getattr(container, "objects", ()):
        yield child
        yield from _descendants(child)


def test_joint_card_is_optional_and_says_why_it_cannot_start(session, section, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    section.summary_layout()
    assert section.joint_button.color == "default"
    assert section.joint_button.disabled is True
    assert section.joint_gate_text() == "Available after the final analysis in step 4."
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())
    section.render()
    assert section.joint_button.disabled is False
    assert section.joint_gate_text() == (
        "Optional. If the summary above is all you need, continue to step 6.")
    assert section.joint_gate_text() in section.joint_reason.object
    assert section.joint_progress.object == ""


def test_joint_roles_sit_in_step_five_not_in_its_advanced_settings(session):
    app = build_app(session)
    section = app.sections["potential"]
    card = app.advanced["potential"]
    # Before any joint fit: no CC input and no CC-triplet row is offered.
    before = tuple(_descendants(card))
    assert not any(key.startswith("cc_") for key in section.settings_controls)
    assert section.roles["CN"].use in before
    for role in ("CC_low", "CC_mid", "CC_high"):
        assert section.roles[role].use not in before
        assert section.roles[role].center_mode not in before
    models = section.settings_controls["models"].options
    assert set(models) == set(models.values())  # model IDs, no CC descriptions
    session.workflow._state.potential_review = {"input_sha256": "a" * 64,
                                                "window_cm1": (2180.0, 2260.0)}
    session.workflow._state.joint_role_proposals = _joint_proposals()
    session.refresh(force=True)
    lane = tuple(_descendants(app.steps["potential"]))
    advanced = tuple(_descendants(card))
    assert section.joint_roles
    for row in section.joint_roles.values():
        assert row.confirmed_by in lane
        assert row.confirmed_by not in advanced
        # How centre and width follow potential stays an advanced setting.
        assert row.center_mode in advanced
    assert section.settings_import_path in lane
    assert section.settings_import_path not in advanced


def test_joint_roles_are_named_cards_in_the_lane(session, monkeypatch):
    section = _started_joint(session, monkeypatch)
    first = section.joint_roles["region-1_component_1"]
    headers = "".join(str(getattr(item, "object", "")) for item in _descendants(section.joint_groups))
    assert 'class="sers-role-card__name">R1 · Component 1<' in headers
    assert 'data-origin="automatic"' in headers and 'data-origin="manual"' in headers
    assert first.confirmed_by.label == "Reviewer (required)"
    assert section.settings_import_path in tuple(_descendants(section.settings_files))


def test_role_check_names_what_stops_the_apply_before_the_click(session, monkeypatch):
    section = _started_joint(session, monkeypatch)
    first = section.joint_roles["region-1_component_1"]
    second = section.joint_roles["region-1_component_2"]
    check = section.role_check.object
    assert 'data-ready="false"' in check
    assert "Roles complete: 0 of 2. Before applying:" in check
    assert "R1 · Component 1 — enter the reviewer." in check
    assert "R1 · Component 2 — enter the reviewer; enter a rationale (manual role)." in check
    assert section.apply_button.disabled is False  # The click still reports the refusal.
    assert section.apply_button.color == "primary"
    now, = [item for item in section.joint_substeps() if item["status"] == "current"]
    assert (now["number"], now["state"]) == ("5.2", "Now · 0 of 2 roles complete")

    first.confirmed_by.value = second.confirmed_by.value = "analyst"
    second.rationale.value = "reviewed native band"
    # The CN-only window (2180-2260) needs no CC input to pass.
    check = section.role_check.object
    assert 'data-ready="true"' in check, check
    assert "All 2 roles are complete." in check
    # The dry run never applies anything.
    assert session.workflow.potential_settings is None


def test_step_five_rail_note_counts_potentials_and_joint_state(session, monkeypatch):
    from types import SimpleNamespace

    rows = tuple(SimpleNamespace(potential_v=value, region_id="r1")
                 for value in (-0.4, 0.0, 0.4, 0.4, None))
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: rows))
    app = build_app(session)
    before = app.navigator._done_note("potential")
    assert "3" in before
    session.workflow._state.joint_role_proposals = _joint_proposals()
    after = app.navigator._done_note("potential")
    # Starting a joint fit changes the note; the potential count stays.
    assert "3" in after and after != before


def test_step_five_speaks_korean_when_selected(korean_interface, session, monkeypatch):
    section = _started_joint(session, monkeypatch)
    assert "R1 · 성분 1 — 검토자를 입력하세요." in section.role_check.object
    assert section.joint_gate_text() == "확정한 영역으로 시작했습니다. 아래 순서대로 진행하세요."
