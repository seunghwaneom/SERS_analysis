from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import get_args

import numpy as np
import pytest

from sers_core.types import (
    AggregateSlopeResult,
    AggregateSlopeStatus,
    AssessmentOperationStatus,
    AssessmentOperationResult,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    DecisionStatus,
    FitStatus,
    GalleryBuildResult,
    GalleryManifestEntry,
    GalleryOmission,
    GalleryStatus,
    AnalysisResult,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    MatrixExclusionStatus,
    MatrixFitProvenance,
    ModelAssessment,
    ModelChoice,
    RegionAnalysisResult,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    QCCellStatus,
    SlopeCovariance,
    SlopeCovarianceOrderEntry,
    SlopeStatus,
    SpotSlopeResult,
    VoltageMatrixExclusion,
    VoltageMatrixInputError,
    VoltageMatrixQCCell,
    VoltageMatrixRow,
    VoltageMatrixRowStatus,
    VoltageMatrixStatus,
    VoltageSetMatrix,
)


HEX64 = "a" * 64
HEX64_B = "b" * 64


def _row(status: str = "included_global", *, record_id: str = "r-1") -> VoltageMatrixRow:
    return VoltageMatrixRow(
        matrix_id=HEX64,
        spot_id="A",
        voltage=0.0,
        record_id=record_id,
        canonical_filepath=f"c:/data/{record_id}.txt",
        row_status=status,
    )


def _matrix(**changes: object) -> VoltageSetMatrix:
    values: dict[str, object] = {
        "matrix_id": HEX64,
        "matrix_input_sha256": HEX64_B,
        "region_id": "region-1",
        "region_bounds_cm1": (2100.0, 2300.0),
        "canonical_parent": "c:/data",
        "selected_candidate_ids": ("candidate-1",),
        "rows": (_row(),),
        "exclusions": (),
        "qc_cells": (
            VoltageMatrixQCCell(
                matrix_id=HEX64,
                spot_id="A",
                voltage=0.0,
                status="observed",
                record_ids=("r-1",),
            ),
        ),
        "status": "global_ineligible_insufficient_voltage",
        "input_errors": (),
        "x": np.array([[1.0, 2.0, np.nan]]),
        "y": np.array([[3.0, 4.0, np.nan]]),
        "sigma": np.array([[0.5, 0.5, np.nan]]),
        "active_mask": np.array([[True, True, False]]),
    }
    values.update(changes)
    return VoltageSetMatrix(**values)


def test_voltage_matrix_status_and_exclusion_vocabularies_are_typed_and_complete() -> None:
    assert set(get_args(VoltageMatrixRowStatus)) == {
        "included_global",
        "duplicate_replicate",
        "individual_only_non_applied",
        "individual_only_nonfinite_voltage",
    }
    assert set(get_args(MatrixExclusionStatus)) == {"excluded_missing_record"}
    assert set(get_args(VoltageMatrixStatus)) == {
        "global_eligible",
        "global_ineligible_insufficient_voltage",
        "input_integrity_error",
    }
    assert set(get_args(QCCellStatus)) == {
        "observed",
        "duplicate_replicate",
        "missing_expected_voltage",
    }
    assert set(get_args(FitStatus)) == {"fit_success", "fit_failed"}

    for status in get_args(VoltageMatrixRowStatus):
        assert _row(status).row_status == status
    exclusion = VoltageMatrixExclusion(
        region_id="region-1",
        canonical_parent="c:/data",
        reference_id="missing-r",
        status="excluded_missing_record",
        reason="cohort reference has no loaded record",
    )
    assert exclusion.status == "excluded_missing_record"
    for status in get_args(QCCellStatus):
        record_ids = {
            "observed": ("r-1",),
            "duplicate_replicate": ("r-1", "r-2"),
            "missing_expected_voltage": (),
        }[status]
        cell = VoltageMatrixQCCell(HEX64, "A", 0.0, status, record_ids)
        assert cell.status == status
    for status in get_args(VoltageMatrixStatus):
        kwargs: dict[str, object] = {"status": status}
        if status == "input_integrity_error":
            kwargs.update(
                matrix_input_sha256=None,
                input_errors=(VoltageMatrixInputError("c:/data", "r-1", "sigma", "non-positive"),),
            )
        assert _matrix(**kwargs).status == status

    with pytest.raises(ValueError, match="row_status"):
        _row("excluded_missing_record")
    with pytest.raises(ValueError, match="status"):
        VoltageMatrixExclusion("region-1", "c:/data", "r", "observed", "missing")
    with pytest.raises(ValueError, match="status"):
        _matrix(status="fit_success")


def test_decision_and_assessment_operation_domains_are_typed_separate_and_complete() -> None:
    assert set(get_args(DecisionStatus)) == {
        "recommended", "review_required_no_finite_aicc", "fit_failed",
        "ambiguous", "no_eligible_model",  # archived v1 statuses
    }
    assert set(get_args(AssessmentOperationStatus)) == {
        "ready",
        "peak_selection_required",
        "unsupported_selection",
        "running",
        "failed",
        "cancelled",
        "stale_discarded",
    }
    assert not set(get_args(DecisionStatus)) & set(get_args(AssessmentOperationStatus))
    for status in get_args(AssessmentOperationStatus):
        result = AssessmentOperationResult(
            region_id="region-1",
            status=status,
            generation=1,
            assessment_input_sha256=HEX64 if status in {"ready", "running"} else None,
            message="status detail",
        )
        assert result.status == status
    with pytest.raises(ValueError, match="decision_status"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_1",
            fit_status="fit_success",
            decision_status="running",
            objective_row_ids=((HEX64, "A", "0x0.0p+0", "r-1"),),
            center_covariance=None,
            covariance_method=None,
            covariance_source=None,
            used_all_active_native_points=True,
        )


def test_voltage_matrix_contract_owns_readonly_arrays_and_uses_scalar_identity() -> None:
    source_x = np.array([[1.0, 2.0, np.nan]])
    source_y = np.array([[3.0, 4.0, np.nan]])[:, ::-1][:, ::-1]
    source_sigma = np.array([[0.5, 0.5, np.nan]])
    source_mask = np.array([[True, True, False]])
    matrix = _matrix(x=source_x, y=source_y, sigma=source_sigma, active_mask=source_mask)

    for array, dtype in (
        (matrix.x, np.float64),
        (matrix.y, np.float64),
        (matrix.sigma, np.float64),
        (matrix.active_mask, np.bool_),
    ):
        assert array.dtype == np.dtype(dtype)
        assert array.flags.c_contiguous
        assert array.flags.owndata
        assert not array.flags.writeable
    source_x[:] = 8
    source_y[:, :2] = 8
    source_sigma[:, :2] = 8
    source_mask[:] = False
    assert np.array_equal(matrix.x, [[1.0, 2.0, np.nan]], equal_nan=True)
    assert np.array_equal(matrix.y, [[3.0, 4.0, np.nan]], equal_nan=True)
    assert matrix.scalar_identity == (HEX64, HEX64_B)
    assert matrix != _matrix()
    with pytest.raises(ValueError, match="read-only"):
        matrix.x[0, 0] = 7.0
    with pytest.raises(FrozenInstanceError):
        matrix.status = "global_eligible"

    for bad in (
        {"x": np.array([1.0, 2.0])},
        {"y": np.array([[3.0, np.inf, np.nan]])},
        {"sigma": np.array([[0.5, 0.0, np.nan]])},
        {"active_mask": np.array([[False, False, False]])},
        {"x": np.array([[1.0, 2.0, 3.0]])},
        {"region_bounds_cm1": (2300.0, 2100.0)},
    ):
        with pytest.raises(ValueError):
            _matrix(**bad)


def test_center_and_slope_covariance_contracts_require_canonical_order_shape_and_provenance() -> None:
    center_order = (
        CenterCovarianceOrderEntry(HEX64, "B", "0x1.0000000000000p+0", "r-2", "candidate-2", "component-2"),
        CenterCovarianceOrderEntry(HEX64, "B", "0x1.0000000000000p+0", "r-2", "candidate-1", "component-1"),
        CenterCovarianceOrderEntry(HEX64, "A", "0x0.0p+0", "r-1", "candidate-2", "component-2"),
        CenterCovarianceOrderEntry(HEX64, "A", "0x0.0p+0", "r-1", "candidate-1", "component-1"),
    )
    source = np.diag([4.0, 9.0, 16.0, 25.0])
    covariance = CenterCovariance(
        values=source,
        order=center_order,
        source="winning_full_native_grid_weighted_jacobian",
        method="dense_normal_matrix_pinv",
        condition_number=10.0,
    )
    source[:] = 0.0
    assert np.array_equal(covariance.values, np.diag([4.0, 9.0, 16.0, 25.0]))
    assert covariance.values.flags.owndata and covariance.values.flags.c_contiguous
    assert not covariance.values.flags.writeable

    slope_order = (
        SlopeCovarianceOrderEntry("region-1", HEX64, "pseudo_voigt_1", "candidate-2", "component-2", "B"),
        SlopeCovarianceOrderEntry("region-1", HEX64, "pseudo_voigt_1", "candidate-1", "component-1", "A"),
    )
    slope_covariance = SlopeCovariance(
        values=np.array([[0.04, 0.01], [0.01, 0.09]]),
        order=slope_order,
        source="center_covariance_gls_propagation",
        interval_type="local-linear correlated-covariance 95% interval",
    )
    assert slope_covariance.scalar_identity == tuple(entry.identity for entry in slope_order)
    with pytest.raises(ValueError, match="shape"):
        CenterCovariance(np.eye(1), center_order, "winning_full_native_grid_weighted_jacobian", "dense", 1.0)
    with pytest.raises(ValueError, match="canonical"):
        CenterCovariance(np.eye(2), (center_order[0], center_order[0]), "winning_full_native_grid_weighted_jacobian", "dense", 1.0)
    with pytest.raises(ValueError, match="symmetric"):
        SlopeCovariance(np.array([[1.0, 2.0], [0.0, 1.0]]), slope_order, "center_covariance_gls_propagation", "local-linear correlated-covariance 95% interval")
    with pytest.raises(ValueError, match="source"):
        SlopeCovariance(np.eye(2), slope_order, "diagonalized", "local-linear correlated-covariance 95% interval")

    provenance = MatrixFitProvenance(
        matrix_id=HEX64,
        matrix_input_sha256=HEX64_B,
        assessment_input_sha256="c" * 64,
        choice_id="pseudo_voigt_1",
        fit_status="fit_success",
        decision_status="recommended",
        objective_row_ids=tuple(dict.fromkeys(entry.identity[:4] for entry in center_order)),
        center_covariance=covariance,
        covariance_method=covariance.method,
        covariance_source=covariance.source,
        used_all_active_native_points=True,
        center_covariance_axis_ids=tuple(entry.identity for entry in center_order),
    )
    assert provenance.objective_row_ids == tuple(
        dict.fromkeys(entry.identity[:4] for entry in center_order)
    )
    with pytest.raises(ValueError, match="objective_row_ids"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_1",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=((HEX64, "Z", "0x0.0p+0", "other"),),
            center_covariance=covariance,
            covariance_method=covariance.method,
            covariance_source=covariance.source,
            used_all_active_native_points=True,
            center_covariance_axis_ids=tuple(entry.identity for entry in center_order),
        )

    mismatched_suffix_order = (
        center_order[0],
        center_order[1],
        center_order[3],
        center_order[2],
    )
    mismatched_covariance = CenterCovariance(
        np.eye(4),
        mismatched_suffix_order,
        covariance.source,
        covariance.method,
        1.0,
    )
    with pytest.raises(ValueError, match="candidate/component"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_2",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=tuple(dict.fromkeys(entry.identity[:4] for entry in center_order)),
            center_covariance=mismatched_covariance,
            covariance_method=mismatched_covariance.method,
            covariance_source=mismatched_covariance.source,
            used_all_active_native_points=True,
            center_covariance_axis_ids=tuple(entry.identity for entry in mismatched_suffix_order),
        )

    short_second_row = center_order[:3]
    short_covariance = CenterCovariance(
        np.eye(3), short_second_row, covariance.source, covariance.method, 1.0
    )
    with pytest.raises(ValueError, match="candidate/component"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_2",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=tuple(dict.fromkeys(entry.identity[:4] for entry in center_order)),
            center_covariance=short_covariance,
            covariance_method=short_covariance.method,
            covariance_source=short_covariance.source,
            used_all_active_native_points=True,
            center_covariance_axis_ids=tuple(entry.identity for entry in short_second_row),
        )

    with pytest.raises(ValueError, match="axis provenance"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_2",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=tuple(dict.fromkeys(entry.identity[:4] for entry in center_order)),
            center_covariance=covariance,
            covariance_method=covariance.method,
            covariance_source=covariance.source,
            used_all_active_native_points=True,
            center_covariance_axis_ids=tuple(sorted(entry.identity for entry in center_order)),
        )

    with pytest.raises(ValueError, match="axis provenance"):
        MatrixFitProvenance(
            matrix_id=HEX64,
            matrix_input_sha256=HEX64_B,
            assessment_input_sha256="c" * 64,
            choice_id="pseudo_voigt_2",
            fit_status="fit_success",
            decision_status="recommended",
            objective_row_ids=(),
            center_covariance=None,
            covariance_method=None,
            covariance_source=None,
            used_all_active_native_points=True,
            center_covariance_axis_ids=(center_order[0].identity,),
        )


def test_collection_valued_contract_fields_are_defensively_tuple_copied() -> None:
    selected_candidate_ids = ["candidate-1"]
    rows = [_row()]
    exclusions = [
        VoltageMatrixExclusion(
            "region-1",
            "c:/data",
            "missing-r",
            "excluded_missing_record",
            "cohort reference has no loaded record",
        )
    ]
    qc_cells = [VoltageMatrixQCCell(HEX64, "A", 0.0, "observed", ["r-1"])]
    input_errors: list[VoltageMatrixInputError] = []
    matrix = _matrix(
        selected_candidate_ids=selected_candidate_ids,
        rows=rows,
        exclusions=exclusions,
        qc_cells=qc_cells,
        input_errors=input_errors,
    )

    selected_candidate_ids.append("candidate-2")
    rows.clear()
    exclusions.clear()
    qc_cells.clear()
    input_errors.append(VoltageMatrixInputError("c:/data", "r-2", "sigma", "bad"))
    assert matrix.selected_candidate_ids == ("candidate-1",)
    assert matrix.rows == (_row(),)
    assert len(matrix.exclusions) == 1
    assert len(matrix.qc_cells) == 1
    assert matrix.qc_cells[0].record_ids == ("r-1",)
    assert matrix.input_errors == ()
    assert all(
        isinstance(value, tuple)
        for value in (
            matrix.selected_candidate_ids,
            matrix.rows,
            matrix.exclusions,
            matrix.qc_cells,
            matrix.input_errors,
        )
    )

    manifest = [GalleryManifestEntry("region-1", "voltage-matrix-qc", True, True)]
    omissions = [GalleryOmission("region-1", "representative-fit-residual", "not available", False)]
    gallery = GalleryBuildResult("complete", {}, manifest, omissions)
    manifest.clear()
    omissions.clear()
    assert len(gallery.ordered_manifest) == 1
    assert len(gallery.omissions) == 1
    assert isinstance(gallery.ordered_manifest, tuple)
    assert isinstance(gallery.omissions, tuple)

    with pytest.raises(TypeError, match="rows"):
        _matrix(rows=[object()])
    with pytest.raises(TypeError, match="ordered_manifest"):
        GalleryBuildResult("complete", {}, [object()], ())


def test_extended_output_collections_are_typed_immutable_snapshots() -> None:
    choice = ModelChoice("pseudo_voigt", 1)
    residual = ResidualDiagnostics(0.0, 1.0, None, 2.0, 0, ())
    provenance = MatrixFitProvenance(
        matrix_id=HEX64,
        matrix_input_sha256=HEX64_B,
        assessment_input_sha256="c" * 64,
        choice_id="pseudo_voigt_1",
        fit_status="fit_failed",
        decision_status="no_eligible_model",
        objective_row_ids=(),
        center_covariance=None,
        covariance_method=None,
        covariance_source=None,
        used_all_active_native_points=False,
    )
    rejection_reasons = ["failed"]
    residuals = [residual]
    provenance_items = [provenance]
    assessment = ModelAssessment(
        choice, 1, 3, 2, None, None, None, None, None, False,
        rejection_reasons, residuals, matrix_fit_provenance=provenance_items,
    )
    assessments = [assessment]
    recommendation = ComponentRecommendation(
        "region-1", "no_eligible_model", None, assessments, "failed"
    )

    region = SelectedRegion(
        "region-1", (2100.0, 2300.0), ("candidate-1",), "manual", "test"
    )
    decision = FinalRegionDecision(
        "region-1", choice, "analyst_accept", None, None, None
    )
    fit = FitResult(
        filepath="c:/data/r-1.txt",
        region_id="region-1",
        region_bounds_cm1=region.bounds_cm1,
        model_family="pseudo_voigt",
        components=(),
        parameter_order=(),
        covariance=None,
        success=False,
        error="failed",
    )
    spot_slope = SpotSlopeResult(
        "region-1", HEX64, "pseudo_voigt_1", "candidate-1", "component-1", "A",
        "slope_ci_unavailable", "descriptive_ols", 3, slope=1.0,
        uncertainty_unavailable_reason="correlated_covariance_unavailable",
    )
    aggregate_slope = AggregateSlopeResult(
        "region-1", "candidate-1", "component-1",
        "aggregate_slope_ci_unavailable", "descriptive_mean", 1, 1,
        mean_slope=1.0, uncertainty_unavailable_reason="correlated_covariance_unavailable",
    )
    fits = [fit]
    summaries = {"status": "failed"}
    voltage_matrix = _matrix()
    voltage_matrices = [voltage_matrix]
    spot_slopes = [spot_slope]
    aggregate_slopes = [aggregate_slope]
    region_result = RegionAnalysisResult(
        region, recommendation, decision, fits, summaries,
        voltage_matrices, spot_slopes, None, aggregate_slopes,
    )
    record = SpectralRecord(
        "c:/data/r-1.txt", None, 0.0, 1, "A", "A",
        np.array([1.0, 2.0]), np.array([3.0, 4.0]),
    )
    records = [record]
    raw_records = [record]
    region_results = [region_result]
    diagnostics = {"status": "complete"}
    result = AnalysisResult(
        records, raw_records, None,
        SimpleNamespace(selected_regions=(region,)),
        region_results, diagnostics,
    )

    rejection_reasons.clear()
    residuals.clear()
    provenance_items.clear()
    assessments.clear()
    fits.clear()
    summaries["later"] = True
    voltage_matrices.clear()
    spot_slopes.clear()
    aggregate_slopes.clear()
    records.clear()
    raw_records.clear()
    region_results.clear()
    diagnostics["later"] = True

    assert assessment.rejection_reasons == ("failed",)
    assert assessment.residuals == (residual,)
    assert assessment.matrix_fit_provenance == (provenance,)
    assert recommendation.assessments == (assessment,)
    assert region_result.fits == (fit,)
    assert dict(region_result.summaries) == {"status": "failed"}
    assert region_result.voltage_matrices == (voltage_matrix,)
    assert region_result.spot_slopes == (spot_slope,)
    assert region_result.aggregate_slopes == (aggregate_slope,)
    assert result.records == (record,)
    assert result.raw_records == (record,)
    assert result.region_results == (region_result,)
    assert dict(result.diagnostics) == {"status": "complete"}
    with pytest.raises(TypeError):
        region_result.summaries["new"] = "value"
    with pytest.raises(TypeError):
        result.diagnostics["new"] = "value"

    base_assessment = dict(
        choice=choice, record_count=1, n_points=3, n_parameters=2,
        neg2_log_likelihood=None, aic=None, aicc=None, bic=None,
        covariance_condition=None, eligible=False,
        rejection_reasons=(), residuals=(),
    )
    for name, value in (
        ("rejection_reasons", [object()]),
        ("residuals", [object()]),
        ("matrix_fit_provenance", [object()]),
    ):
        with pytest.raises(TypeError, match=name):
            ModelAssessment(**(base_assessment | {name: value}))
    with pytest.raises(TypeError, match="assessments"):
        ComponentRecommendation("region-1", "no_eligible_model", None, [object()], "bad")

    region_values = dict(
        region=region, recommendation=recommendation, final_decision=decision,
        fits=(), summaries={}, voltage_matrices=(), spot_slopes=(),
        slope_covariance=None, aggregate_slopes=(),
    )
    for name, value in (
        ("fits", [object()]),
        ("summaries", {1: "bad"}),
        ("voltage_matrices", [object()]),
        ("spot_slopes", [object()]),
        ("aggregate_slopes", [object()]),
    ):
        with pytest.raises(TypeError, match=name):
            RegionAnalysisResult(**(region_values | {name: value}))

    analysis_values = dict(
        records=(), raw_records=(), draft=object(), plan=None,
        region_results=(), diagnostics={},
    )
    for name, value in (
        ("records", [object()]),
        ("raw_records", [object()]),
        ("region_results", [object()]),
        ("diagnostics", {1: "bad"}),
    ):
        with pytest.raises(TypeError, match=name):
            AnalysisResult(**(analysis_values | {name: value}))


def test_slope_and_aggregate_status_contracts_validate_optional_values() -> None:
    identity = ("region-1", HEX64, "pseudo_voigt_1", "candidate-1", "component-1", "A")
    included = SpotSlopeResult(
        *identity,
        status="slope_included",
        method="correlated_gls",
        voltage_count=3,
        slope=1.5,
        standard_error=0.2,
        interval_95=(1.1080072030919892, 1.8919927969080108),
        interval_type="local-linear correlated-covariance 95% interval",
        uncertainty_unavailable_reason=None,
    )
    assert included.identity == identity
    unavailable = SpotSlopeResult(
        *identity,
        status="slope_ci_unavailable",
        method="descriptive_ols",
        voltage_count=3,
        slope=1.5,
        uncertainty_unavailable_reason="correlated_covariance_unavailable",
    )
    assert unavailable.standard_error is None and unavailable.interval_95 is None
    for status in get_args(SlopeStatus):
        assert status in {
            "slope_included",
            "slope_ineligible_insufficient_voltage",
            "slope_ineligible_candidate_identity",
            "slope_ci_unavailable",
        }
    with pytest.raises(ValueError, match="finite"):
        SpotSlopeResult(*identity, status="slope_included", method="correlated_gls", voltage_count=3, slope=np.nan, standard_error=0.2, interval_95=(0.0, 1.0), interval_type="local-linear correlated-covariance 95% interval")
    with pytest.raises(ValueError, match="standard_error"):
        SpotSlopeResult(*identity, status="slope_ci_unavailable", method="descriptive_ols", voltage_count=3, slope=1.0, standard_error=0.2, uncertainty_unavailable_reason="bad covariance")

    available = AggregateSlopeResult(
        region_id="region-1",
        candidate_id="candidate-1",
        component_id="component-1",
        status="aggregate_slope_available",
        method="correlated_gls_spot_slopes",
        valid_spot_count=2,
        total_spot_count=2,
        mean_slope=1.4,
        standard_error=0.1,
        interval_95=(1.2040036015459946, 1.5959963984540053),
        interval_type="local-linear correlated-covariance 95% interval",
        uncertainty_unavailable_reason=None,
        between_spot_sd=0.2,
    )
    assert available.valid_spot_count == 2
    for status in get_args(AggregateSlopeStatus):
        assert status in {
            "aggregate_slope_available",
            "aggregate_slope_single_spot",
            "aggregate_slope_ci_unavailable",
            "aggregate_slope_unavailable_no_valid_spots",
        }
    with pytest.raises(ValueError, match="no_valid_spot_slopes"):
        AggregateSlopeResult("region-1", "candidate-1", "component-1", "aggregate_slope_unavailable_no_valid_spots", "none", 0, 2)
    with pytest.raises(ValueError, match="interval"):
        AggregateSlopeResult("region-1", "candidate-1", "component-1", "aggregate_slope_available", "correlated_gls_spot_slopes", 2, 2, mean_slope=1.0, standard_error=0.1)


def test_gallery_result_contract_has_exact_status_manifest_and_omission_domains() -> None:
    assert set(get_args(GalleryStatus)) == {
        "complete",
        "gallery_budget_insufficient",
        "empty",
        "cancelled",
        "failed",
    }
    manifest = (
        GalleryManifestEntry("region-1", "voltage-matrix-qc", True, True),
        GalleryManifestEntry("region-1", "representative-fit-residual", False, False),
    )
    omission = GalleryOmission("region-1", "representative-fit-residual", "no_eligible_representative_fit", False)
    figure = object()
    result = GalleryBuildResult("complete", {("region-1", "voltage-matrix-qc"): figure}, manifest, (omission,))
    assert result.figures[("region-1", "voltage-matrix-qc")] is figure
    with pytest.raises(TypeError):
        result.figures[("region-2", "voltage-matrix-qc")] = object()
    with pytest.raises(ValueError, match="status"):
        GalleryBuildResult("ready", {}, (), ())
    with pytest.raises(ValueError, match="mandatory"):
        GalleryManifestEntry("region-1", "voltage-matrix-qc", False, True)


def test_existing_outputs_accept_backward_compatible_defaults() -> None:
    from sers_core.types import ComponentRecommendation, ModelAssessment, ModelChoice

    assessment = ModelAssessment(
        choice=ModelChoice("pseudo_voigt", 1),
        record_count=2,
        n_points=20,
        n_parameters=6,
        neg2_log_likelihood=10.0,
        aic=22.0,
        aicc=25.0,
        bic=28.0,
        covariance_condition=2.0,
        eligible=True,
        rejection_reasons=(),
        residuals=(),
    )
    recommendation = ComponentRecommendation("region-1", "recommended", assessment.choice, (assessment,), "clear")
    assert assessment.fit_status is None
    assert assessment.matrix_fit_provenance == ()
    assert recommendation.assessment_operation == "ready"
    assert recommendation.assessment_input_sha256 is None
