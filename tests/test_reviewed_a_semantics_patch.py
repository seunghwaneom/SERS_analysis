"""Regression checks for applied-potential and withheld-center display semantics."""
from dataclasses import asdict, replace
from io import BytesIO

import numpy as np
import pytest
from pypdf import PdfReader

from sers_core import reviewed_a_publication as api
from sers_core.config import analysis_plan_content_sha256
from sers_core.publication_export import FixedPageSpec
from sers_core.reporting import _plain_json, build_a_references
from sers_core.types import (
    AdmissionLedgerRecord, freeze_json_mapping, native_record_content_sha256,
    verify_record_admission_binding,
)
from tests.test_reporting import _a_reference_result


def _result(*, applied=True, voltage=-0.5, warnings=()):
    result = _a_reference_result("C:/synthetic-only/spot-a/sample.asc")
    record = result.raw_records[0]
    record.voltage = voltage
    record.metadata.update({
        "is_voltage_applied": applied,
        "voltage_kind": "applied" if applied else "none",
        "voltage_label": str(voltage) if applied else "unknown",
    })
    record.admission_binding = replace(
        record.admission_binding,
        native_content_sha256=native_record_content_sha256(record),
    )
    context = _plain_json(result.producer_context)
    context["source_bindings"] = [asdict(record.admission_binding)]
    result.producer_context = freeze_json_mapping(context)
    result.input_admission = replace(
        result.input_admission,
        admitted=(AdmissionLedgerRecord(record.filepath, record.admission_binding),),
    )
    verify_record_admission_binding(record)
    region = result.region_results[0]
    fit = region.fits[0]
    fit.voltage = voltage
    fit.voltage_label = record.metadata["voltage_label"]
    fit.is_voltage_applied = applied
    selected = region.final_decision.choice
    region.recommendation = replace(
        region.recommendation,
        assessments=tuple(
            replace(item, warning_codes=warnings) if item.choice == selected else item
            for item in region.recommendation.assessments
        ),
    )
    plan = replace(result.plan, recommendations=(region.recommendation,))
    result.plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    return result


def _selection(result, family="potential_position_intensity"):
    fit = result.region_results[0].fits[0]
    return api.AFigureSelection(
        family, fit.region_id, f"{fit.model_family}/{len(fit.components)}",
        (fit.filepath,), tuple(range(len(fit.components))),
    )


@pytest.mark.parametrize("family", ["potential_position_intensity", "area_fwhm"])
@pytest.mark.parametrize("placeholder", [0.0, -0.4])
def test_public_preparation_rejects_non_applied_potential_coordinates(family, placeholder):
    result = _result(applied=False, voltage=placeholder)
    references = build_a_references(result)
    with pytest.raises(ValueError, match="applied-potential"):
        api.prepare_a_figure(result, references, _selection(result, family), FixedPageSpec(85, 100))


def test_non_applied_native_rows_keep_spectrum_and_absent_potential():
    result = _result(applied=False, voltage=0.0)
    fit = result.region_results[0].fits[0]
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(result, "native_fit_residual"),
        FixedPageSpec(85, 100),
    )
    assert prepared.rows and all(row.potential_v is None for row in prepared.rows)
    observed = [row for row in prepared.rows if row.series == "observed"]
    np.testing.assert_array_equal([row.x for row in observed], fit.x_roi)
    np.testing.assert_array_equal([row.y for row in observed], fit.y_roi)
    residual = [row.y for row in prepared.rows if row.series == "residual"]
    np.testing.assert_array_equal(residual, fit.y_roi - fit.fitted_y)


@pytest.mark.parametrize("family", ["potential_position_intensity", "area_fwhm"])
def test_explicitly_applied_zero_is_a_valid_potential(family):
    result = _result(applied=True, voltage=0.0)
    rows = api._resolved_rows(result, _selection(result, family))
    assert rows and all(row.potential_v == row.x == 0.0 for row in rows)


@pytest.mark.parametrize("family", ["native_fit_residual", "potential_position_intensity"])
def test_geometry_reuse_rejects_cached_placeholder_coordinates(family):
    result = _result(applied=False, voltage=0.0)
    references = build_a_references(result)
    selection = _selection(result, family)
    # A pre-patch prepared figure could carry the placeholder despite these
    # same result/evidence hashes. Geometry reuse must recheck its coordinates.
    if family == "native_fit_residual":
        rows = tuple(replace(row, potential_v=0.0) for row in api._resolved_rows(result, selection))
    else:
        applied_result = _result(applied=True, voltage=0.0)
        rows = api._resolved_rows(applied_result, _selection(applied_result, family))
    spec = FixedPageSpec(85, 100)
    previous = api.PreparedAFigure(
        selection, spec, references.result_ref, references.evidence_ref, rows,
        tuple(api.PreparedAFigureAsset(format, b"synthetic cached bytes") for format in spec.formats),
    )
    with pytest.raises(ValueError, match="applied-potential"):
        api.prepare_a_figure(result, references, selection, spec, previous=previous)


@pytest.mark.parametrize("withheld", [False, True])
def test_assessment_controls_center_connections_without_changing_points_or_errors(withheld):
    warnings = ("component_identity_ambiguous", "multi_start_no_common_basin") if withheld else ()
    result = _result(warnings=warnings)
    selection = _selection(result)
    rows = api._resolved_rows(result, selection)
    status = api._selected_center_quantification(result, selection)
    assert status.center_quantification == ("withheld" if withheld else "allowed")
    assert status.reasons == warnings
    figure = api._render_figure(selection, rows, FixedPageSpec(85, 100), center_quantification=status)
    try:
        centers, heights = figure.axes
        for axis, series in ((centers, "center_cm1"), (heights, "height")):
            tracks = [line for line in axis.lines if (line.get_gid() or "").startswith("track:")]
            assert len(tracks) == 2
            for component_index, line in enumerate(tracks):
                expected = [row for row in rows if row.series == series and row.component_index == component_index]
                np.testing.assert_array_equal(line.get_xdata(), [row.x for row in expected])
                np.testing.assert_array_equal(line.get_ydata(), [row.y for row in expected])
                assert (line.get_linestyle() == "None") is (withheld and series == "center_cm1")
        assert len(centers.containers) == 2  # Existing local standard errors remain diagnostic.
        text = " ".join(item.get_text() for item in figure.texts)
        assert ("Center quantification withheld" in text) is withheld
        assert all(reason in text for reason in warnings)
    finally:
        figure.clear()


def test_public_standalone_figure_keeps_withholding_and_reason_codes():
    warnings = ("component_identity_ambiguous", "insufficient_component_separation")
    result = _result(warnings=warnings)
    prepared = api.prepare_a_figure(
        result, build_a_references(result), _selection(result), FixedPageSpec(85, 100),
    )
    text = " ".join(page.extract_text() for page in PdfReader(BytesIO(prepared.asset("pdf"))).pages)
    text = " ".join(text.split())
    assert "Center quantification withheld" in text
    assert all(reason in text for reason in warnings)
    assert [row.y for row in prepared.rows if row.series == "center_cm1"] == [2228.0, 2240.0]


def test_stage5_exposes_existing_withholding_for_selected_region():
    from sers_core.session_workflow import SessionWorkflow
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState

    result = _result(warnings=("component_identity_ambiguous",))
    workflow = SessionWorkflow()
    try:
        workflow._state.result = result
        section = PotentialResponseSection(SessionState(workflow))
        section.render()
        assert 'data-center-quantification="withheld"' in section.summary_plot.object
        assert "component_identity_ambiguous" in section.summary_plot.object
        assert "data:image/png;base64," in section.summary_plot.object
        assert workflow.result is result
        assert workflow.potential_result is None
        section.summary_family.value = "area_fwhm"
        assert 'data-center-quantification="withheld"' not in section.summary_plot.object
    finally:
        workflow.close()
