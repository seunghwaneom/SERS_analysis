"""Panel potential guided."""

from __future__ import annotations

import pytest
from sers_core.session_workflow import JointRegionProposal, JointRoleProposal, SessionWorkflow
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.state import SessionState
from panel_potential_guided_fixtures import C_SOURCE, C_SETTINGS, session, section, wait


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
    # The paired measurement display uses two significant digits for errors.
    assert displayed["component_0.height"] == f"1.2 {expected}"
    assert displayed["area"] == f"3.5 {expected}·cm⁻¹"
    assert row.standard_errors == errors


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
