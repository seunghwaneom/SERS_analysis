"""Interactive permission policy keeps diagnostics and publication gates distinct."""

from dataclasses import replace
import xml.etree.ElementTree as ET

import pytest

from sers_core.explorer_redesign import StagedAssessmentCard, build_staged_assessment_table_html
from sers_core.plotting import final_status_rows
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.results import ResultSection
from sers_panel.state import SessionState
from test_fit_status import _assessment
from test_plot_quality_rendering import scientific_result
from test_center_permissions import _region


@pytest.mark.parametrize("warning", [
    "multi_start_no_common_basin", "ill_conditioned_covariance",
    "below_minimum_prominence", "width_out_of_bounds", "active_parameter_bound",
])
def test_comparison_allows_descriptive_centers_without_hiding_numerical_warning(warning):
    assessment = replace(_assessment(), warning_codes=(warning,))
    card = StagedAssessmentCard(
        region_id="region-1", status="recommended",
        recommendation=assessment.choice, assessments=(assessment,),
        rationale="fixture", sensitivity_reasons=(),
    )

    root = ET.fromstring("<div>" + build_staged_assessment_table_html((card,)) + "</div>")

    status, = root.findall(".//div[@data-center-quantification]")
    assert status.attrib["data-center-quantification"] == "allowed"
    assert status.attrib["data-linearity"] == "not_assessed"
    warnings, = root.findall(".//td[@data-warning-count]")
    assert warnings.attrib["data-warning-count"] == "1"


def test_final_view_marks_insufficient_potentials_without_implicit_approval():
    result = scientific_result()
    region = result.region_results[0]
    region.fits[0].warnings = ("ill_conditioned_covariance",)
    workflow = SessionWorkflow()
    try:
        workflow._state.result = result
        section = ResultSection(SessionState(workflow))
        section._status_rows = final_status_rows(result)

        section._render_status_strip(region.region.region_id)

        root = ET.fromstring("<div>" + section.status_strip.object + "</div>")
        permissions = root.findall(".//*[@data-trend-quantification]")
        assert permissions
        assert {row.attrib["data-trend-quantification"] for row in permissions} == {"not_assessed"}
        assert {row.attrib["data-center-quantification"] for row in permissions} == {"allowed"}
        assert section._status_rows[0]["qc_fully_normal"] is False
    finally:
        workflow.close()


def test_final_view_withholds_only_the_affected_component_and_sweep():
    result = scientific_result()
    region = _region(spots=("SPOTA1", "SPOTA2"), components=2)
    for fit in region.fits:
        if "SPOTA1" in fit.filepath:
            fit.components[0].center_cm1 += 3 * fit.voltage ** 2
    result.region_results = (region,)
    workflow = SessionWorkflow()
    try:
        workflow._state.result = result
        section = ResultSection(SessionState(workflow))
        section._status_rows = final_status_rows(result)

        section._render_status_strip(region.region.region_id)

        root = ET.fromstring("<div>" + section.status_strip.object + "</div>")
        rows = root.findall(".//*[@data-trend-quantification]")
        assert len(rows) == 4
        blocked = [row for row in rows if row.attrib["data-trend-quantification"] == "withheld"]
        assert len(blocked) == 1
        assert blocked[0].attrib["data-component-id"] == "component-1"
        assert blocked[0].attrib["data-sweep-id"].endswith("SPOTA1")
        assert all(row.attrib["data-center-quantification"] == "allowed" for row in rows)
        assert sum(row.attrib["data-trend-quantification"] == "allowed" for row in rows) == 3
    finally:
        workflow.close()
