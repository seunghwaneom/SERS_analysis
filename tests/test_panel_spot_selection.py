"""SPOT membership at the explicit native cohort submission boundary."""

from pathlib import Path

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState
from test_panel_staged import load_cohort, write_cohort


def test_selected_spots_limit_native_records_and_keep_full_admission(tmp_path):
    for name, voltages in (("SPOT1", (-0.4, 0.0)), ("SPOT2", (-0.2, 0.3))):
        folder = tmp_path / name
        folder.mkdir()
        write_cohort(folder, voltages=voltages)
    state = SessionState(SessionWorkflow())
    try:
        section = SourceSection(state)
        load_cohort(state, section, tmp_path)
        checks = tuple(section.spot_selection.checks.values())
        assert len(checks) == 2
        assert "-0.4 to 0 V" in checks[0].label
        assert "-0.2 to 0.3 V" in checks[1].label
        checks[1].value = False
        section.render()
        assert tuple(section.spot_selection.checks.values()) == checks
        assert checks[1].value is False

        section._on_cohort(None)

        assert {Path(record.filepath).parent.name for record in state.workflow.records} == {"SPOT1"}
        assert len(state.workflow.native_admission.records) == 4
        worker = state.workflow._worker
        if worker is not None:
            worker.join(timeout=60)
            assert not worker.is_alive()
        state.refresh(force=True)
        checks[0].value = False
        assert section.cohort_button.disabled
        section._on_cohort(None)
        assert len(state.workflow.records) == 2
        checks[1].value = True
        section._on_cohort(None)
        assert {Path(record.filepath).parent.name for record in state.workflow.records} == {"SPOT2"}
    finally:
        state.workflow.close()


def test_spot_voltage_labels_separate_ocv_and_unknown_from_applied(tmp_path):
    from dataclasses import replace

    from sers_panel.spot_selection import SpotSelection
    from sers_core.io import load_spectral_data

    write_cohort(tmp_path, voltages=(-0.4, 0.2))
    records = load_spectral_data(str(tmp_path)).records
    first = records[0]
    ocv = replace(first, filepath=str(tmp_path / "ocv.asc"), voltage=0.0,
                  metadata={**first.metadata, "voltage_kind": "ocv",
                            "is_voltage_applied": False, "voltage_label": "OCV"})
    unknown = replace(first, filepath=str(tmp_path / "unknown.asc"), voltage=10.0,
                      metadata={**first.metadata, "voltage_kind": "unknown",
                                "is_voltage_applied": False, "voltage_label": "unknown"})
    control = SpotSelection()
    control.set_records((*records, ocv, unknown))
    label = next(iter(control.checks.values())).label
    assert "-0.4 to 0.2 V" in label
    assert "OCV: 1" in label
    assert "10" not in label
    assert len(control.value) == 4
