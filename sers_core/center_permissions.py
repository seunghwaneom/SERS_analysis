"""Descriptive center and conditional residual permissions for live results.

These permissions do not alter fitted values, stored slopes, or immutable
publication acceptance. Missing covariance never becomes independent SEs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import re
from typing import Literal

import numpy as np

from .fit_status import descriptive_assessment_status, descriptive_final_fit_status
from .stark_trend_diagnostics import TrendInput, project_trend
from .types import FitResult, PeakComponentFit, RegionAnalysisResult


@dataclass(frozen=True, slots=True)
class CenterTrendPermission:
    matrix_id: str | None
    spot_id: str
    sweep_id: str
    candidate_id: str | None
    component_id: str
    record_ids: tuple[str, ...]
    center_quantification: Literal["allowed", "withheld"]
    trend_quantification: Literal["allowed", "withheld", "not_assessed"]
    reasons: tuple[str, ...]
    residual_rmse_cm1: float | None
    residual_p_value: float | None
    distinct_voltage_count: int


def _spot_sweep(
    record_id: str, spot_folder: str, spot_letter: str = "",
) -> tuple[str, str]:
    path = PurePosixPath(record_id.replace("\\", "/"))
    folder = spot_folder.strip().replace("\\", "/").rstrip("/")
    spot = PurePosixPath(folder).name if folder else next(
        (part for part in reversed(path.parts[:-1])
         if re.match(r"^spot(?:\s|[_-]|[a-z0-9])", part, re.IGNORECASE)),
        spot_letter,
    )
    # The actual folder/path carries the repeat identity that spot_letter loses.
    # With no folder evidence, keep records separate rather than pool strangers.
    sweep = str(path.parent) if str(path.parent) != "." else folder or record_id
    return spot, sweep


def region_center_permissions(
    region: RegionAnalysisResult,
) -> tuple[CenterTrendPermission, ...]:
    """Assess each matrix, actual SPOT/sweep and component independently.

    The free-intercept GLS uses all applied finite centers and their exact full
    covariance axes. Five distinct voltages are required. Only p < 0.001 AND
    ordinary residual RMSE > 1 cm-1 withhold a trend; centers remain diagnostic.
    """
    matrices = {matrix.matrix_id: matrix for matrix in region.voltage_matrices}
    assessment = next((
        item for item in region.recommendation.assessments
        if item.choice == region.final_decision.choice
    ), None)
    assessment_reasons = (
        descriptive_assessment_status(assessment, region.recommendation.recommendation).reasons
        if assessment is not None else ()
    )
    provenance_by_id = {}
    for provenance in region.final_fit_provenance:
        provenance_by_id.setdefault(provenance.matrix_id, []).append(provenance)
    fit_matrix_ids = {}
    for fit in region.fits:
        matching = [
            matrix.matrix_id for matrix in region.voltage_matrices
            if any(row.record_id == fit.filepath for row in matrix.rows)
        ]
        fit_matrix_ids[id(fit)] = (
            fit.global_fit_id or (matching[0] if len(matching) == 1 else None)
        )
    suffixes = {}
    for fit in region.fits:
        for component in fit.components:
            suffixes.setdefault(fit_matrix_ids[id(fit)], {}).setdefault(
                (component.candidate_id, component.component_id), None,
            )
    for provenance in region.final_fit_provenance:
        for axis in provenance.center_covariance_axis_ids:
            suffixes.setdefault(provenance.matrix_id, {}).setdefault(axis[4:], None)

    # Members include failed fits and absent components; they are never filtered
    # out before the hard-blocker decision.
    groups: dict[
        tuple[str | None, str, str, str | None, str],
        list[tuple[FitResult | None, PeakComponentFit | None, str]],
    ] = {}
    for fit in region.fits:
        matrix_id = fit_matrix_ids[id(fit)]
        spot, sweep = _spot_sweep(
            fit.filepath, fit.spot_folder, fit.spot_letter or "",
        )
        expected = tuple(suffixes.get(matrix_id, ())) or ((None, ""),)
        for candidate_id, component_id in expected:
            matching_components = [
                component for component in fit.components
                if (component.candidate_id, component.component_id)
                == (candidate_id, component_id)
            ]
            key = (matrix_id, spot, sweep, candidate_id, component_id)
            for component in matching_components or [None]:
                groups.setdefault(key, []).append((fit, component, fit.filepath))

    # Matrix rows remain authoritative even if a provenance row is missing.
    required_rows = dict.fromkeys(
        row.identity for matrix in region.voltage_matrices for row in matrix.rows
        if row.row_status != "individual_only_non_applied"
    )
    required_rows.update(dict.fromkeys(
        row for provenance in region.final_fit_provenance
        for row in provenance.objective_row_ids
    ))
    for matrix_id, spot_id, _, record_id in required_rows:
        if any(
            fit.filepath == record_id and fit_matrix_ids[id(fit)] == matrix_id
            for fit in region.fits
        ):
            continue
        spot, sweep = _spot_sweep(record_id, "", spot_id)
        for candidate_id, component_id in tuple(suffixes.get(matrix_id, ())) or ((None, ""),):
            key = (matrix_id, spot, sweep, candidate_id, component_id)
            groups.setdefault(key, []).append((None, None, record_id))

    results = []
    for (matrix_id, spot, sweep, candidate_id, component_id), members in groups.items():
        fits = tuple(fit for fit, _, _ in members if fit is not None)
        reasons = list(dict.fromkeys((
            *assessment_reasons, *descriptive_final_fit_status(fits).reasons,
        )))
        if any(fit is None for fit, _, _ in members):
            reasons.append("input_integrity_mismatch")
        if any(component is None for _, component, _ in members):
            reasons.append("component_identity_ambiguous")
        record_ids = tuple(record_id for _, _, record_id in members)
        if len(record_ids) != len(set(record_ids)):
            reasons.append("component_identity_ambiguous")
        choice = region.final_decision.choice
        if any(fit.success and (
            fit.model_family != choice.family or len(fit.components) != choice.component_count
        ) for fit in fits):
            reasons.append("input_integrity_mismatch")
        matrix = matrices.get(matrix_id)
        provenances = provenance_by_id.get(matrix_id, ())
        provenance = provenances[0] if len(provenances) == 1 else None
        if len(provenances) > 1 or (
            provenance is None and matrix_id is not None and region.final_fit_provenance
            and any(fit.fit_strategy == "global_voltage_set" for fit in fits)
        ):
            reasons.append("input_integrity_mismatch")
        if matrix is not None and matrix.status == "input_integrity_error":
            reasons.append("input_integrity_error")
        if provenance is not None:
            if matrix is not None and set(provenance.objective_row_ids) != {
                row.identity for row in matrix.rows
                if row.row_status in ("included_global", "duplicate_replicate")
            }:
                reasons.append("input_integrity_mismatch")
            if provenance.fit_status == "fit_failed":
                reasons.append("matrix_fit_failed")
            if (
                provenance.choice_id
                != f"{region.final_decision.choice.family}_{region.final_decision.choice.component_count}"
                or (matrix is not None
                    and matrix.matrix_input_sha256 != provenance.matrix_input_sha256)
            ):
                reasons.append("input_integrity_mismatch")

        applied = []
        axis_indices = []
        covariance = None if provenance is None else provenance.center_covariance
        axes = {} if covariance is None else {
            axis: index for index, axis in enumerate(provenance.center_covariance_axis_ids)
        }
        for fit, component, _ in members:
            if fit is None or component is None:
                continue
            matrix_rows = () if matrix is None else tuple(
                row for row in matrix.rows if row.record_id == fit.filepath
            )
            objective_member = provenance is not None and any(
                row[3] == fit.filepath for row in provenance.objective_row_ids
            )
            if (
                not fit.is_voltage_applied and (
                    objective_member or any(row.row_status != "individual_only_non_applied"
                                            for row in matrix_rows)
                )
                or fit.is_voltage_applied and any(
                    row.row_status == "individual_only_non_applied" for row in matrix_rows
                )
            ):
                reasons.append("input_integrity_mismatch")
            if not fit.is_voltage_applied:
                continue
            if not np.isfinite(fit.voltage):
                reasons.append("input_integrity_error")
                continue
            voltage_hex = float(0.0 if fit.voltage == 0 else fit.voltage).hex()
            row_id = (
                matrix_id, (fit.spot_letter or fit.spot_folder).strip(),
                voltage_hex, fit.filepath,
            )
            if provenance is not None and row_id not in provenance.objective_row_ids:
                reasons.append("input_integrity_mismatch")
            if matrix is not None and not any(row.identity == row_id for row in matrix.rows):
                reasons.append("input_integrity_mismatch")
            axis = row_id + (candidate_id, component_id)
            if covariance is not None:
                if axis not in axes:
                    reasons.append("component_identity_ambiguous")
                else:
                    axis_indices.append(axes[axis])
            if np.isfinite(component.center_cm1):
                applied.append((fit, component))

        distinct_count = len({fit.voltage for fit, _ in applied})
        hard_reasons = tuple(dict.fromkeys(reasons))
        trend: Literal["allowed", "withheld", "not_assessed"] = "not_assessed"
        rmse = p_value = None
        if hard_reasons:
            trend = "withheld"
        elif distinct_count < 5:
            reasons.append("requires_five_distinct_applied_voltages")
        elif covariance is None:
            reasons.append("center_covariance_unavailable")
        elif not spot:
            reasons.append("spot_sweep_identity_unavailable")
        else:
            values = covariance.values[np.ix_(axis_indices, axis_indices)]
            try:
                data = TrendInput(
                    record_ids=tuple(fit.filepath for fit, _ in applied),
                    potentials_v=tuple(float(fit.voltage) for fit, _ in applied),
                    centers_cm1=tuple(component.center_cm1 for _, component in applied),
                    covariance_cm2=values,
                    center_definition="component_model_maximum",
                    covariance_source=covariance.source,
                )
                projection = project_trend(data)
            except ValueError:
                reasons.append("center_covariance_invalid")
            else:
                rmse, p_value = projection.rmse_cm1, projection.residual_p_value
                if projection.unavailable_reason or projection.uncertainty_unavailable_reason:
                    reasons.append(
                        projection.unavailable_reason
                        or projection.uncertainty_unavailable_reason
                    )
                elif p_value is not None and rmse is not None:
                    trend = "withheld" if p_value < 0.001 and rmse > 1.0 else "allowed"
                    if trend == "withheld":
                        reasons.append("severe_linear_inadequacy")
        results.append(CenterTrendPermission(
            matrix_id, spot, sweep, candidate_id, component_id, record_ids,
            "withheld" if hard_reasons else "allowed", trend,
            tuple(dict.fromkeys(reasons)), rmse, p_value, distinct_count,
        ))
    return tuple(results)
