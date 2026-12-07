"""Display precision must preserve published measurements and selector identities."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_core.staged_result_projection import StagedResultRow
from sers_panel.sections.potential import PotentialResponseSection
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def test_both_result_tables_pair_small_measurements_without_mutating_rows(session, monkeypatch):
    row = StagedResultRow(
        "r", "r", "sample.asc", "S", 0.1, "PV", 1, "component-0",
        2240.123456, 0.234567, 0.012345, 4.123456, 1.2, (),
        (("component_0.center_cm1", 0.000123), ("component_0.height", 0.000234),
         ("area", 0.0000123), ("fwhm_cm1", 0.000345)),
    )
    original = asdict(row)
    results = ResultSection(session)
    potential = PotentialResponseSection(session)
    monkeypatch.setattr(SessionWorkflow, "staged_result_rows", property(lambda _self: (row,)))
    monkeypatch.setattr(SessionWorkflow, "staged_result_failures", property(lambda _self: ()))
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _self: (row,)))
    session.workflow._state.result = SimpleNamespace(
        plan=object(), draft=None, raw_records=(
            SimpleNamespace(filepath=row.filepath, metadata={"intensity_units": "photons"}),),
    )
    results._render_result_rows()
    potential._render_summary()
    actual = results.per_record_table.value.iloc[0]
    summary = potential.summary_table.value.iloc[0]
    for key, title, estimate, error in (
        ("center_cm1", "Center (cm⁻¹)", "2240.12346 cm⁻¹", "0.00012 cm⁻¹"),
        ("height", "Height", "0.23457 photons", "0.00023 photons"),
        ("area", "Area", "0.012345 photons·cm⁻¹", "0.000012 photons·cm⁻¹"),
        ("fwhm_cm1", "FWHM (cm⁻¹)", "4.12346 cm⁻¹", "0.00034 cm⁻¹"),
    ):
        error_key = {"center_cm1": "center_uncertainty", "fwhm_cm1": "fwhm_uncertainty"}.get(
            key, f"{key}_uncertainty")
        assert actual[key] == summary[title] == estimate
        assert actual[error_key] == error
        assert f"{key}: {error}" in summary["Uncertainty"]
    assert asdict(row) == original
    assert session.workflow.staged_result_rows[0] is row
    assert session.workflow.potential_summary_rows[0] is row


def test_potential_selector_retains_collision_values_and_normal_labels(session, monkeypatch):
    from dataclasses import replace

    from tests.test_reporting import _staged_reporting_result

    result = _staged_reporting_result("sample.asc")
    fit = result.region_results[0].fits[0]
    result.region_results[0].fits = tuple(
        replace(fit, voltage=value, filepath=f"sample-{index}.asc")
        for index, value in enumerate((0.1001, 0.1002, 0.2))
    )
    section = ResultSection(session)
    monkeypatch.setattr(section, "render_preview", lambda: None)
    session.workflow._state.result = result
    section.render()
    options = section.voltage_select.options
    assert options == {
        "All potentials": None, "0.1001 V": 0.1001, "0.1002 V": 0.1002, "0.200 V": 0.2,
    }
    for label in ("0.1001 V", "0.1002 V"):
        section.voltage_select.value = options[label]
        assert section.voltage_select.value == float(label.removesuffix(" V"))
        assert section.voltage_select.value in (0.1001, 0.1002)


@pytest.mark.parametrize("error", [None, 0.0])
def test_unknown_center_precision_does_not_merge_distinct_centers(error):
    from sers_core.workspace_ux import format_measurement_ko

    first = format_measurement_ko(2240.123456, error, "cm⁻¹")[0]
    second = format_measurement_ko(2241.123456, error, "cm⁻¹")[0]
    assert (first, second) == ("2240.12 cm⁻¹", "2241.12 cm⁻¹")
    assert format_measurement_ko(0.000123456, error, "cm⁻¹")[0] == "0.000123 cm⁻¹"
