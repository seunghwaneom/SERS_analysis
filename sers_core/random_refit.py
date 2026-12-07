"""Bounded final-matrix retries selected only by the original native objective."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from math import fsum, isfinite
from typing import Callable

import numpy as np

from .analysis import build_group_maps, build_summaries, compute_correlated_slope_inference
from .center_permissions import region_center_permissions
from .config import AnalysisConfig, validate_resolved_analysis_plan
from .fitters import (
    DEFAULT_COVARIANCE_CONDITIONING,
    DEFAULT_RESIDUAL_BACKGROUND,
    DEFAULT_VOLTAGE_SOLVER,
    DEFAULT_WIDTH_PARAMETRIZATION,
    STAGED_FIT_POLICY,
    RegionModelInput,
    StagedRegionFitter,
    _region_assessment_input_digest,
    _validated_voltage_matrix_input_indices,
)
from .pipeline import (
    _assessment_bundle_matches_current_inputs,
    _build_staged_region_inputs,
    _check_staged_cancel,
    _validate_staged_plan_config,
    _validate_staged_working_evidence,
    _with_staged_record_metadata,
)
from .preprocess import ProjectBaselineProvider
from .types import AnalysisResult, CancelCheck, FitResult, RegionAnalysisResult, VoltageSetMatrix


class RetryUnavailable(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _matrix_fits(
    region: RegionAnalysisResult, matrix: VoltageSetMatrix,
) -> tuple[FitResult, ...]:
    rows = tuple(
        row for row in matrix.rows
        if row.row_status in ("included_global", "duplicate_replicate")
    )
    by_path = {fit.filepath: fit for fit in region.fits}
    if len(by_path) != len(region.fits) or any(row.record_id not in by_path for row in rows):
        raise ValueError("Retry input integrity mismatch: missing or duplicate fitted rows.")
    fits = tuple(by_path[row.record_id] for row in rows)
    if any(fit.global_fit_id != matrix.matrix_id for fit in fits):
        raise ValueError("Retry input integrity mismatch: fitted matrix identity.")
    return fits


def _objective(matrix: VoltageSetMatrix, fits: tuple[FitResult, ...]) -> float | None:
    """Evaluate the stored full native weighted residual, including every row."""
    if not fits or not all(fit.success for fit in fits):
        return None
    rows = tuple(
        index for index, row in enumerate(matrix.rows)
        if row.row_status in ("included_global", "duplicate_replicate")
    )
    if len(fits) != len(rows):
        raise ValueError("Retry input integrity mismatch: incomplete objective.")
    losses = []
    for index, fit in zip(rows, fits, strict=True):
        active = matrix.active_mask[index]
        x, y, sigma = matrix.x[index, active], matrix.y[index, active], matrix.sigma[index, active]
        if any(
            actual is None or not np.array_equal(np.asarray(actual), expected)
            for actual, expected in ((fit.x_roi, x), (fit.y_roi, y), (fit.sigma, sigma))
        ):
            raise ValueError("Retry input integrity mismatch: fitted native arrays.")
        prediction = np.asarray(fit.fitted_y, dtype=float)
        if prediction.shape != y.shape:
            raise ValueError("Retry input integrity mismatch: prediction shape.")
        if not np.all(np.isfinite(prediction)):
            return None
        residual = (prediction - y) / sigma
        losses.append(float(residual @ residual))
    objective = fsum(losses)
    return objective if isfinite(objective) else None


def _audits(result: AnalysisResult) -> dict[tuple[str, str], dict]:
    final = result.diagnostics.get("final_optimization_audit", {})
    if final.get("schema") != "sers-a-optimization-audit/v2":
        raise RetryUnavailable("unsupported_result", "Retry requires the current final-fit optimization audit.")
    entries = [
        ((region["region_id"], matrix["matrix_id"]), matrix)
        for region in final.get("regions", ())
        for matrix in region.get("matrices", ())
    ]
    if len(dict(entries)) != len(entries):
        raise ValueError("Retry input integrity mismatch: duplicate matrix audits.")
    return dict(entries)


def retry_targets(result: AnalysisResult) -> tuple[tuple[str, str], ...]:
    """Read-only eligibility; withheld quantification is unrelated to holdouts."""
    if result.plan is None or result.draft is not None:
        raise RetryUnavailable("no_final_result", "Run final analysis before retrying withheld fits.")
    validate_resolved_analysis_plan(result.plan)
    audits = _audits(result)
    targets = []
    planned_regions = {item.region_id: item for item in result.plan.selected_regions}
    planned_decisions = {item.region_id: item for item in result.plan.final_decisions}
    planned_recommendations = {item.region_id: item for item in result.plan.recommendations}
    for region in result.region_results:
        region_id = region.region.region_id
        if (
            region.region != planned_regions[region_id]
            or region.final_decision != planned_decisions[region_id]
            or region.recommendation != planned_recommendations[region_id]
        ):
            raise ValueError("Retry input integrity mismatch: final result and selected plan differ.")
        permissions = region_center_permissions(region)
        if any("integrity" in reason for item in permissions for reason in item.reasons):
            raise ValueError("Retry disabled: input integrity must be restored first.")
        withheld_ids = {
            item.matrix_id for item in permissions
            if item.center_quantification == "withheld" or item.trend_quantification == "withheld"
        }
        for matrix in region.voltage_matrices:
            if matrix.status == "input_integrity_error":
                raise ValueError("Retry disabled: matrix input integrity error.")
            # Validate the matrix's scalar and native-array digest without
            # redoing baseline estimation merely to render button eligibility.
            companion = RegionModelInput(
                record_ids=tuple(row.record_id for row in matrix.rows),
                filepaths=tuple(row.canonical_filepath for row in matrix.rows),
                x_values=tuple(matrix.x),
                corrected_y_values=tuple(matrix.y),
                fit_masks=tuple(matrix.active_mask),
                sigma_values=tuple(matrix.sigma),
                baseline_values=tuple(np.zeros_like(row) for row in matrix.x),
                selected_candidates=tuple(
                    candidate for candidate_id in region.region.candidate_ids
                    for candidate in result.plan.candidates.candidates
                    if candidate.candidate_id == candidate_id
                ),
                baseline_provenance=(),
            )
            _validated_voltage_matrix_input_indices(matrix, region.region, companion)
            if matrix.matrix_id not in withheld_ids or matrix.status != "global_eligible":
                continue
            key = (region.region.region_id, matrix.matrix_id)
            if key not in audits:
                raise ValueError("Retry disabled: final matrix audit is unavailable.")
            provenance = tuple(
                item for item in region.final_fit_provenance if item.matrix_id == matrix.matrix_id
            )
            if len(provenance) != 1:
                raise ValueError("Retry disabled: final matrix provenance is unavailable.")
            if provenance[0].matrix_input_sha256 != matrix.matrix_input_sha256:
                raise ValueError("Retry input integrity mismatch: matrix provenance.")
            _objective(matrix, _matrix_fits(region, matrix))
            targets.append(key)
    if not targets:
        raise RetryUnavailable(
            "no_withheld_targets",
            "No withheld, integrity-valid final voltage matrix is available to retry.",
        )
    return tuple(targets)


def _permissions(region: RegionAnalysisResult, matrix_id: str) -> list[dict]:
    return [
        {
            "spot_id": item.spot_id,
            "sweep_id": item.sweep_id,
            "candidate_id": item.candidate_id,
            "component_id": item.component_id,
            "center_quantification": item.center_quantification,
            "trend_quantification": item.trend_quantification,
            "reasons": list(item.reasons),
        }
        for item in region_center_permissions(region) if item.matrix_id == matrix_id
    ]


def retry_withheld_matrices(
    original: AnalysisResult,
    config: AnalysisConfig,
    *,
    seed: int,
    cancel_check: CancelCheck | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[AnalysisResult, dict]:
    """Retry only withheld coupled matrices; never select a fit by permission."""
    targets = retry_targets(original)
    plan = original.plan
    assert plan is not None
    _check_staged_cancel(cancel_check)
    _validate_staged_plan_config(plan, config, require_scientific_provenance=True)
    _validate_staged_working_evidence(list(original.raw_records), list(original.records), plan)
    inputs = _build_staged_region_inputs(
        list(original.records), plan, ProjectBaselineProvider(), cancel_check=cancel_check,
    )
    audits = _audits(original)
    # Keep screening's seed and settings fixed. Each new final bundle gets its
    # own digest from the new seed, not a forged screening digest.
    sample_audit = next(iter(audits.values()))
    options = {
        "voltage_solver": sample_audit.get("voltage_solver", {}).get("requested", DEFAULT_VOLTAGE_SOLVER),
        "covariance_conditioning": sample_audit.get("covariance_conditioning", DEFAULT_COVARIANCE_CONDITIONING),
        "width_parametrization": sample_audit.get("width_parametrization", DEFAULT_WIDTH_PARAMETRIZATION),
    }
    if not _assessment_bundle_matches_current_inputs(
        plan, inputs, list(original.records), config, **options,
    ):
        raise ValueError("Retry input integrity mismatch: screening inputs changed; reassess the plan.")
    for region in original.region_results:
        for matrix in region.voltage_matrices:
            _validated_voltage_matrix_input_indices(matrix, region.region, inputs[region.region.region_id])
    record_by_id = {record.filepath: record for record in original.records}
    groups = build_group_maps(list(original.records), config.group_kinds)
    selected_regions = []
    receipt_rows = []
    replacement_audits = {}
    replacement_traces: dict = {}
    completed = 0
    for region in original.region_results:
        region_id = region.region.region_id
        chosen_by_path = {}
        chosen_provenance = {}
        region_receipts = []
        for matrix in region.voltage_matrices:
            key = (region_id, matrix.matrix_id)
            if key not in targets:
                continue
            _check_staged_cancel(cancel_check)
            if progress_callback is not None:
                progress_callback("random_refit", completed, len(targets))
            audit = audits[key]
            original_provenance = next(
                item for item in region.final_fit_provenance if item.matrix_id == matrix.matrix_id
            )
            original_seed = config.random_seed
            for prior_receipt in original.diagnostics.get("random_refit_history", ()):
                if any(
                    row["region_id"] == region_id and row["matrix_id"] == matrix.matrix_id
                    and row["selected"] == "retry" for row in prior_receipt["rows"]
                ):
                    original_seed = prior_receipt["seed"]
            digest = _region_assessment_input_digest(
                region.region, inputs[region_id], plan.acquisition_profile, region.voltage_matrices,
                random_seed=original_seed, fit_attempts=config.fit_attempts,
                fit_maxfev=config.fit_maxfev, fit_tolerance=1e-12,
                policy=STAGED_FIT_POLICY, **options,
            )
            if digest != original_provenance.assessment_input_sha256:
                raise ValueError("Retry input integrity mismatch: final optimizer settings changed.")
            if audit.get("residual_background", DEFAULT_RESIDUAL_BACKGROUND) != DEFAULT_RESIDUAL_BACKGROUND:
                raise ValueError("Retry requires the recorded staged final background model.")
            fitter = StagedRegionFitter(
                region.region, plan.acquisition_profile,
                fit_attempts=config.fit_attempts, fit_maxfev=config.fit_maxfev,
                fit_tolerance=1e-12, random_seed=seed, randomize_initial_start=True,
                **options,
            )
            before = _objective(matrix, _matrix_fits(region, matrix))
            fitted, provenance = fitter.fit_voltage_matrix(
                matrix, inputs[region_id], region.final_decision.choice,
                assessment_matrices=region.voltage_matrices, cancel_check=cancel_check,
            )
            fitted = tuple(
                _with_staged_record_metadata(fit, record_by_id[fit.filepath]) for fit in fitted
            )
            after = _objective(matrix, fitted)
            adopted = after is not None and (before is None or after < before)
            new_audit = deepcopy(fitter._last_voltage_fit_diagnostics["optimization_audit"])
            new_audit["randomize_initial_start"] = True
            if adopted:
                chosen_by_path.update((fit.filepath, fit) for fit in fitted)
                chosen_provenance[matrix.matrix_id] = replace(
                    provenance, decision_status=region.recommendation.status,
                )
                replacement_audits[key] = new_audit
                replacement_traces[key] = fitter._last_iteration_traces
            region_receipts.append({
                "region_id": region_id,
                "matrix_id": matrix.matrix_id,
                "prior_loss": before,
                "retry_loss": after,
                "selected_loss": after if adopted else before,
                "selected": "retry" if adopted else "prior",
                "before_permissions": _permissions(region, matrix.matrix_id),
                "rng_seed": new_audit["rng"]["seed"],
                "audit": new_audit,
            })
            completed += 1
        selected_region = region
        if chosen_by_path:
            fits = tuple(chosen_by_path.get(fit.filepath, fit) for fit in region.fits)
            provenance = tuple(
                chosen_provenance.get(item.matrix_id, item) for item in region.final_fit_provenance
            )
            choice = region.final_decision.choice
            slopes, covariance, aggregate = compute_correlated_slope_inference(
                region_id, f"{choice.family}_{choice.component_count}", fits, provenance,
                location_free_order=True,
            )
            selected_region = replace(
                region, fits=fits, final_fit_provenance=provenance,
                summaries=build_summaries(groups, fits), spot_slopes=slopes,
                slope_covariance=covariance, aggregate_slopes=aggregate,
            )
        # Permission is evidence about the selected solution, never a selector.
        # Original screening blockers remain attached to the unchanged plan.
        for row in region_receipts:
            row["after_permissions"] = _permissions(selected_region, row["matrix_id"])
        receipt_rows.extend(region_receipts)
        selected_regions.append(selected_region)
    _check_staged_cancel(cancel_check)
    if progress_callback is not None:
        progress_callback("random_refit", completed, len(targets))
    receipt = {
        "schema": "sers-random-refit/v1",
        "seed": seed,
        "attempts": config.fit_attempts,
        "target_count": len(targets),
        "adopted": bool(replacement_audits),
        "selection": "minimum_native_weighted_sse_including_original",
        "rows": receipt_rows,
    }
    if not replacement_audits:
        return original, receipt
    final_audit = deepcopy(original.diagnostics["final_optimization_audit"])
    for region_audit in final_audit["regions"]:
        region_audit["matrices"] = [
            replacement_audits.get((region_audit["region_id"], matrix["matrix_id"]), matrix)
            for matrix in region_audit["matrices"]
        ]
    diagnostics = {
        **original.diagnostics,
        "success_count": sum(fit.success for region in selected_regions for fit in region.fits),
        "final_optimization_audit": final_audit,
        "random_refit_history": [
            *deepcopy(original.diagnostics.get("random_refit_history", [])), deepcopy(receipt),
        ],
    }
    # An adopted retry owns its matrix's convergence traces; an original without
    # traces stays "unavailable" rather than gaining a partial set.
    traces = original.optimizer_traces
    if traces is not None:
        traces = tuple(
            trace for trace in traces
            if (trace.region_id, trace.matrix_id) not in replacement_traces
        ) + tuple(item for group in replacement_traces.values() for item in group)
    return replace(
        original, region_results=tuple(selected_regions), diagnostics=diagnostics, gallery_result=None,
        optimizer_traces=traces,
    ), receipt
