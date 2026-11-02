"""Regressions for derived uncertainty and unknown-potential display projections."""
from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest

from sers_core.models import component_parameter_names
from sers_core.nir_publication_quantities import publication_quantities
from sers_core.staged_result_projection import staged_result_rows
from sers_core.types import ParameterUncertainty
from tests.test_reporting import _staged_reporting_result
from tests.test_spot_summary import _record


def _result_with_covariance():
    result = _staged_reporting_result("C:/synthetic-only/derived-width.asc")
    region = result.region_results[0]
    base = region.fits[0]
    order = component_parameter_names(base.model_family, len(base.components))
    fit = replace(
        base, parameter_order=order,
        covariance=np.diag([0.25, 0.01, 0.04, 0.0004] * len(base.components)),
    )
    quantities = publication_quantities(fit, fit.region_bounds_cm1)
    fit = replace(fit, components=tuple(
        replace(component, fwhm_cm1=quantity.fwhm_cm1)
        for component, quantity in zip(fit.components, quantities.components, strict=True)
    ))
    region.fits = (fit,)
    return result, fit, quantities


def test_staged_rows_retain_derived_width_and_area_standard_errors() -> None:
    result, fit, quantities = _result_with_covariance()
    # A pre-existing derived entry must not leave duplicate names in the row.
    fit.components[0].standard_errors = (
        *fit.components[0].standard_errors,
        ParameterUncertainty("fwhm_cm1", -999.0),
    )
    rows = staged_result_rows(result)
    for row, quantity in zip(rows, quantities.components, strict=True):
        assert quantity.standard_errors is not None
        errors = dict(row.standard_errors or ())
        assert len(errors) == len(row.standard_errors)
        assert errors["fwhm_cm1"] == quantity.standard_errors[1] > 0
        assert errors["area"] == quantity.standard_errors[3] > 0
        assert row.fwhm_cm1 == quantity.fwhm_cm1


@pytest.mark.parametrize("covariance", [None, np.zeros((8, 8))])
def test_unavailable_covariance_does_not_fabricate_derived_errors(covariance) -> None:
    result, fit, _ = _result_with_covariance()
    result.region_results[0].fits = (replace(fit, covariance=covariance),)
    for row in staged_result_rows(result):
        errors = dict(row.standard_errors or ())
        assert "fwhm_cm1" not in errors
        assert "area" not in errors
        if covariance is None:
            assert row.standard_errors is None


def test_result_table_renders_the_projected_fwhm_error() -> None:
    from sers_core.session_workflow import SessionWorkflow
    from sers_core.workspace_ux import format_number_ko
    from sers_panel.sections.results import ResultSection
    from sers_panel.state import SessionState

    result, _, quantities = _result_with_covariance()
    workflow = SessionWorkflow()
    try:
        state = SessionState(workflow)
        section = ResultSection(state)
        workflow._state.result = result
        section._render_result_rows()
        assert section.per_record_table.value["fwhm_uncertainty"].tolist() == [
            f"{format_number_ko(quantity.standard_errors[1], 'uncertainty')} cm⁻¹"
            for quantity in quantities.components
        ]
    finally:
        workflow.close()


def _potential_records():
    # These are the intake metadata categories, including the missing-token case.
    conditions = (
        ("none", "unknown"), ("none", "none"), ("ocv", "OCV"), ("applied", "0 V"),
    )
    return [
        _record("A", 0.0, np.arange(7) + 10 * index, kind=kind, repeat=index,
                metadata={"voltage_label": label})
        for index, (kind, label) in enumerate(conditions)
    ]


def _assert_potential_labels(summary) -> None:
    from sers_core.spot_summary import _summary_ko_csv, build_spot_mean_figure

    assert {curve.condition for curve in summary.curves} == {
        ("unknown", False, 0.0), ("none", False, 0.0),
        ("ocv", False, 0.0), ("applied", True, 0.0),
    }
    figure = build_spot_mean_figure(summary)
    try:
        assert {line.get_label() for line in figure.axes[0].lines} == {
            "Unknown potential", "No applied potential", "OCV", "0 V",
        }
    finally:
        figure.clear()
    rows = csv.DictReader(StringIO(_summary_ko_csv(summary).decode("utf-8-sig")))
    assert {(row["조건"], row["전위 (V)"]) for row in rows} == {
        ("전위 미상", "미상"), ("인가 전위 없음", "해당 없음"),
        ("개방 회로", "해당 없음"), ("인가 전위", "0.000"),
    }


def test_raw_summary_preserves_unknown_separately_from_declared_non_applied() -> None:
    from sers_core.spot_summary import summarize_spots

    records = _potential_records()
    metadata = [dict(record.metadata) for record in records]
    summary = summarize_spots(records)
    _assert_potential_labels(summary)
    assert [record.metadata for record in records] == metadata
    assert len(summary.curves) == 4
    assert all(curve.replicate_counts == (1,) for curve in summary.curves)
    assert {tuple(member["condition"]) for member in summary.provenance["members"]} == {
        curve.condition for curve in summary.curves
    }


def test_corrected_summary_uses_metadata_without_reclassifying_native_traces() -> None:
    from sers_core.discovery_background import (
        DiscoveryBackground, DiscoveryBackgroundTrace, summarize_discovery_background,
    )
    from sers_core.spot_combination import _condition, spot_record_id

    records = _potential_records()
    traces = tuple(DiscoveryBackgroundTrace(
        record_id=record.filepath, filepath=record.filepath,
        spot_id=spot_record_id(record), voltage=record.voltage,
        x_context=record.wavenumbers, corrected_context=record.intensities,
        baseline=np.zeros(7), search_mask=np.ones(7, dtype=bool),
        converged=True, termination="tolerance", reason=None,
        condition=_condition(record),
    ) for record in records)
    background = DiscoveryBackground(
        "synthetic", (), "arpls", (0.0, 6.0), (0.0, 6.0), traces, (),
        working_records=tuple(records),
    )
    summary = summarize_discovery_background(background)
    _assert_potential_labels(summary)
    assert traces[0].condition == ("none", False, 0.0)
    assert all(curve.replicate_counts == (1,) for curve in summary.curves)
    for curve in summary.curves:
        matching = next(record for record in records if (
            record.metadata["voltage_label"] == "unknown" if curve.condition[0] == "unknown"
            else record.metadata["voltage_kind"] == curve.condition[0]
            and record.metadata["voltage_label"] != "unknown"
        ))
        np.testing.assert_array_equal(curve.mean, matching.intensities)
