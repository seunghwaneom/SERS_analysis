"""Panel potential guided roles."""

from __future__ import annotations

from sers_core.session_workflow import JointRegionProposal, JointRoleProposal, SessionWorkflow
from sers_panel.app import build_app
from sers_panel.sections.potential import PotentialResponseSection
from panel_potential_guided_fixtures import session, section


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
        region_results=(SimpleNamespace(
            region=SimpleNamespace(region_id="region-1"), fits=(),
            final_decision=SimpleNamespace(choice=SimpleNamespace(component_count=2)),
        ),))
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
