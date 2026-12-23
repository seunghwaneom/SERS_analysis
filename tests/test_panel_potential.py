"""Panel potential."""

from __future__ import annotations

from types import SimpleNamespace
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_core.staged_result_projection import StagedResultRow
from panel_potential_fixtures import session, section, write_source, _PublishedFigurePayload


def test_default_potential_summary_is_read_only_and_keeps_duplicate_records(
        session, section, monkeypatch):
    rows = (
        StagedResultRow("r1", "r1", "spot/a.asc", "spot", 0.1, "PV", 1,
                        "component-0-peak-" + "a" * 64, 2240.0, 12.0, 20.0, 4.0, 1.2, (), None),
        StagedResultRow("r1", "r1", "spot/b.asc", "spot", 0.1, "PV", 1,
                        "component-1", 2241.0, 13.0, None, 4.1, 1.3, (), None),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: rows))
    session.workflow._state.result = SimpleNamespace(
        plan=object(), draft=None,
        raw_records=(SimpleNamespace(filepath="spot/a.asc", metadata={}),
                     SimpleNamespace(filepath="spot/b.asc", metadata={})),
    )
    calls = []
    monkeypatch.setattr(session.workflow, "initialize_joint_from_confirmed_a",
                        lambda: calls.append("joint"))
    section.render()
    summary = section.summary_layout()
    assert summary is not None
    assert len(section.summary_table.value) == 2
    assert list(section.summary_table.value["File"]) == ["a.asc", "b.asc"]
    assert list(section.summary_table.value["Potential (V)"]) == ["0.100 V", "0.100 V"]
    assert section.summary_table.value["Area"].iloc[0] == "20 units unknown·cm⁻¹"
    assert section.summary_table.value["Area"].iloc[1] == "not computable"
    assert list(section.summary_table.value["Uncertainty"]) == ["no uncertainty"] * 2
    assert "spot/a.asc" in section.summary_details.object
    assert "spot/a.asc" not in section.summary_table.value.to_string()
    assert list(section.summary_table.value["Component"]) == ["Component 1", "Component 2"]
    assert "a" * 64 not in section.summary_table.value.to_string()
    assert "a" * 64 in section.summary_details.object
    assert section.joint_button.disabled is False
    assert calls == []
    assert session.workflow.potential_result is None


@pytest.mark.parametrize(("source_units", "display_unit"), [
    (("photons", "photons"), "photons"),
    ((None, None), "units unknown"),
    (("counts", "photons"), "units unknown"),
])
def test_potential_summary_intensities_and_uncertainties_follow_all_a_records(
        session, section, monkeypatch, source_units, display_unit):
    from sers_core.workspace_ux import format_measurement_ko, format_number_ko

    path = "spot/a.asc"
    row = StagedResultRow(
        "r1", "r1", path, "spot", 0.1, "PV", 1, "component-0",
        2240.0, 456.4, 14787.24, 4.0, 1.2, (),
        (("center_cm1", 0.123456), ("height", 0.234567),
         ("area", 1.234567), ("fwhm_cm1", 0.345678)),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows",
                        property(lambda _self: (row,)))
    records = tuple(SimpleNamespace(
        filepath=filepath,
        metadata={"intensity_units": unit} if unit is not None else {},
    ) for filepath, unit in zip((path, "spot/b.asc"), source_units))
    session.workflow._state.result = SimpleNamespace(
        plan=object(), draft=None, raw_records=records)

    section._render_summary()
    cells = section.summary_table.value.iloc[0]
    assert cells["Height"] == format_measurement_ko(row.height, 0.234567, display_unit)[0]
    assert cells["Area"] == format_measurement_ko(row.area, 1.234567, f"{display_unit}·cm⁻¹")[0]
    assert cells["Uncertainty"] == (
        "center_cm1: 0.12 cm⁻¹, "
        f"height: 0.23 {display_unit}, "
        f"area: 1.2 {display_unit}·cm⁻¹, "
        "fwhm_cm1: 0.35 cm⁻¹"
    )
    assert cells["Center (cm⁻¹)"] == format_measurement_ko(row.center_cm1, 0.123456, "cm⁻¹")[0]
    assert cells["Potential (V)"] == format_number_ko(row.potential_v, "voltage")
    assert cells["FWHM (cm⁻¹)"] == format_measurement_ko(row.fwhm_cm1, 0.345678, "cm⁻¹")[0]
    assert cells["Reduced χ²"] == format_number_ko(row.reduced_chi2, "chi2")
    if display_unit == "units unknown":
        assert "counts" not in " ".join(str(cells[name]) for name in ("Height", "Area", "Uncertainty"))


def test_default_a_plot_families_use_resolved_values_without_joint_fit(
        session, section, tmp_path, monkeypatch):
    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result(str(tmp_path / "source.asc"))
    session.workflow._state.result = result
    numerical_runs = []
    monkeypatch.setattr(session.workflow, "run_approved_potential_response",
                        lambda: numerical_runs.append("C"))
    section.render()
    region = result.region_results[0].region.region_id
    section.summary_region.value = region
    assert "data:image/png;base64," in section.summary_plot.object
    section.summary_family.value = "area_fwhm"
    assert "data:image/png;base64," in section.summary_plot.object
    assert len(session.workflow.potential_summary_rows) == 2
    assert section.summary_table.value["Height"].tolist() == [
        "100 units unknown", "70 units unknown"
    ]
    assert all(value.endswith(" units unknown·cm⁻¹")
               for value in section.summary_table.value["Area"])
    assert session.workflow.potential_result is None
    assert numerical_runs == []


def test_joint_save_lane_requires_a_linked_c_result_and_its_own_approval(
        session, section, monkeypatch):
    from sers_core.session_workflow import JointRegionProposal

    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: ()))
    session.workflow._state.result = SimpleNamespace(plan=object(), draft=None, raw_records=())
    session.workflow._state.a_figure_review = object()  # A receipt never authorizes C.
    section.render()
    lane = section.save_layout()
    assert lane.visible is False
    session.workflow._state.potential_result = _PublishedFigurePayload({"groups": []})
    session.workflow.busy = True  # Do not build numerical figures from an empty result.
    section.render()
    assert lane.visible is False  # An independent standalone C result is not linked.
    session.workflow._state.joint_role_proposals = (
        JointRegionProposal("region-1", "region-1", (2200.0, 2280.0), ()),
    )
    section.render()
    assert lane.visible is True
    assert section.approve_figure_button.disabled is True
    assert section.reviewed_export_button.disabled is True
    session.workflow._state.potential_result = None
    section.render()
    assert lane.visible is False


def test_submitting_configures_the_task_when_idle(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    assert session.workflow.potential_source
    assert session.workflow.potential_form_blocked is False


def test_submitting_while_busy_retires_the_generation_instead(session, section, tmp_path):
    """The running fit was launched with settings the analyst has now changed.

    Reconfiguring would leave a result that no longer matches what is on
    screen, so the generation is retired and its evidence cleared instead.
    """
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()

    workflow = session.workflow
    workflow._state.potential_result = object()
    workflow.busy = True
    generation = workflow._generation

    section.form._submit()

    assert workflow._generation == generation + 1
    assert workflow._cancel.is_set()
    assert workflow.potential_result is None
    assert workflow.potential_form_blocked is True


def test_every_action_is_refused_while_the_form_is_blocked(session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    session.workflow.busy = True
    section.form._submit()
    session.workflow.busy = False
    section.render()

    for button in (section.load_button, section.review_button, section.apply_button,
                   section.approve_button, section.run_button,
                   section.validate_button, section.export_button,
                   section.prepare_result_review_button,
                   section.approve_result_review_button):
        assert button.disabled is True, button.label


def test_the_run_is_refused_without_current_approval(session, section):
    """The refusal names the first missing prerequisite, never a generic error."""
    assert session.workflow.potential_approved is False
    section._on_run(None)
    assert session.notice == section.run_blocked_reason()
    assert session.workflow.potential_result is None


def test_the_form_carries_no_approval_control(section):
    """Approval follows applied roles; it is never a box on the intake form."""
    assert "confirm" not in section.form.widgets
    assert not any("pprov" in (getattr(w, "label", "") or "")
                   for w in section.form.widgets.values())


def test_the_run_stays_gated_until_review_settings_and_approval_exist(
        session, section, tmp_path):
    source = write_source(tmp_path)
    section.form.widgets["source"].value = str(source)
    section.form._submit()
    section.render()
    assert session.workflow.potential_review is None
    assert section.apply_button.disabled is True
    assert section.approve_button.disabled is True
    assert section.run_button.disabled is True
    assert "review" in section.run_reason.object
