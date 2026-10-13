"""Opt-in relaxation of SPOT-shared widths or asymmetry on frozen native inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
import json
from typing import Any, Callable, cast

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from .background_projection import build_background_basis
from .background_sensitivity import _record_trial
from .background_sensitivity_types import RecordTrialResult
from .fit_status import assessment_status
from .fitters import (
    DEFAULT_COVARIANCE_CONDITIONING,
    DEFAULT_VOLTAGE_SOLVER,
    DEFAULT_WIDTH_PARAMETRIZATION,
    STAGED_FIT_POLICY,
    RegionModelInput,
    StagedRegionFitter,
    _component_fwhm_cm1,
    _pooled_global_assessment,
    _validated_voltage_matrix_input_indices,
    build_voltage_matrices,
)
from .models import _pseudo_voigt_value_and_jacobian
from .shape_sensitivity_types import (
    ComponentSlope,
    ShapeChoice,
    ShapeSensitivitySpec,
    ShapeTrial,
)
from .types import (
    AcquisitionProfile,
    FitResult,
    ModelChoice,
    ModelFamily,
    SelectedRegion,
    SpectralRecord,
)


def shape_parameter_count(record_count: int, choice: ShapeChoice) -> int:
    """Count all local and shared parameters, without counting noise again."""
    shared_size = 3 if choice.family == "asymmetric_pseudo_voigt" else 2
    if choice.variant == "shared":
        return (2 * record_count + shared_size) * choice.component_count
    if choice.variant == "width_free":
        return (3 * record_count + shared_size - 1) * choice.component_count
    if choice.variant == "asymmetry_free":
        return (3 * record_count + 2) * choice.component_count
    raise ValueError(f"Unknown shape variant: {choice.variant!r}.")


class _ShapeObjective:
    """Map local/shared coordinates to physical component vectors and derivatives."""

    def __init__(
        self,
        x_values: Sequence[np.ndarray],
        y_values: Sequence[np.ndarray],
        sigma_values: Sequence[np.ndarray],
        choice: ShapeChoice,
        shared_parameters: np.ndarray,
        region_bounds: tuple[float, float],
        sigma_bounds: tuple[float, float],
    ) -> None:
        self.x_values = x_values
        self.y_values = y_values
        self.sigma_values = sigma_values
        self.choice = choice
        self.family: ModelFamily = cast(ModelFamily, choice.family)
        records = len(x_values)
        count = choice.component_count
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        shared_size = block_size - 2
        expected = 2 * records * count + shared_size * count
        if shared_parameters.shape != (expected,) or not np.all(np.isfinite(shared_parameters)):
            raise ValueError("Shared optimum has an invalid physical parameter layout.")
        local_offsets = (
            (0, 1) if choice.variant == "shared"
            else (0, 1, 2) if choice.variant == "width_free"
            else (0, 1, 4)
        )
        shared_offsets = tuple(offset for offset in range(block_size) if offset not in local_offsets)
        self.indices = np.empty((records, count, block_size), dtype=int)
        cursor = 0
        for record in range(records):
            for component in range(count):
                for offset in local_offsets:
                    self.indices[record, component, offset] = cursor
                    cursor += 1
        for component in range(count):
            for offset in shared_offsets:
                self.indices[:, component, offset] = cursor
                cursor += 1
        self.initial = np.empty(cursor)
        self.lower = np.empty(cursor)
        self.upper = np.empty(cursor)
        physical = np.empty((records, count, block_size))
        physical[:, :, :2] = shared_parameters[:2 * records * count].reshape(records, count, 2)
        physical[:, :, 2:] = shared_parameters[2 * records * count:].reshape(count, shared_size)
        lower = (0.0, region_bounds[0], sigma_bounds[0], 0.0, -0.85)
        upper = (1e9, region_bounds[1], sigma_bounds[1], 1.0, 0.85)
        for record in range(records):
            for component in range(count):
                columns = self.indices[record, component]
                self.initial[columns] = physical[record, component]
                self.lower[columns] = lower[:block_size]
                self.upper[columns] = upper[:block_size]
        if np.any(self.initial < self.lower) or np.any(self.initial > self.upper):
            raise ValueError("Shared optimum is outside the inherited physical bounds.")
        self.n_points = sum(x.size for x in x_values)

    def residuals(self, parameters: np.ndarray) -> np.ndarray:
        residuals = []
        physical = parameters[self.indices]
        for row, (x, y, sigma) in enumerate(zip(
            self.x_values, self.y_values, self.sigma_values, strict=True,
        )):
            prediction = np.zeros_like(x)
            for component in physical[row]:
                value, _ = _pseudo_voigt_value_and_jacobian(x, component, family=self.family)
                prediction += value
            residuals.append((prediction - y) / sigma)
        return np.concatenate(residuals)

    def jacobian(self, parameters: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((self.n_points, parameters.size))
        physical = parameters[self.indices]
        start = 0
        for row, (x, sigma) in enumerate(zip(self.x_values, self.sigma_values, strict=True)):
            stop = start + x.size
            for component in range(self.choice.component_count):
                _, derivatives = _pseudo_voigt_value_and_jacobian(
                    x, physical[row, component], family=self.family,
                )
                jacobian[start:stop, self.indices[row, component]] = derivatives / sigma[:, None]
            start = stop
        return jacobian

    def independent_start(self, random_seed: int, spot_id: str, start_index: int) -> np.ndarray:
        key = (
            f"{random_seed}\0{spot_id}\0{self.choice.family}\0"
            f"{self.choice.component_count}\0{self.choice.variant}\0{start_index}"
        ).encode("utf-8")
        rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))
        start = self.initial.copy()
        for offset in range(self.indices.shape[-1]):
            columns = np.unique(self.indices[:, :, offset])
            if offset == 0:
                start[columns] *= 1.0 + rng.normal(0.0, 0.1, columns.size)
            elif offset == 1:
                start[columns] += rng.normal(0.0, 0.5, columns.size)
            elif offset == 2:
                start[columns] *= 1.0 + rng.normal(0.0, 0.1, columns.size)
            elif offset == 3:
                start[columns] += rng.normal(0.0, 0.1, columns.size)
            else:
                # A zero shared asymmetry must still produce distinct starts.
                scale = np.maximum(np.abs(start[columns]), 0.1)
                start[columns] += rng.normal(0.0, 0.1, columns.size) * scale
        return np.minimum(np.maximum(start, self.lower), self.upper)


def _fit_relaxed(
    objective: _ShapeObjective,
    *,
    fit_attempts: int,
    fit_maxfev: int,
    fit_tolerance: float,
    random_seed: int,
    spot_id: str,
) -> tuple[np.ndarray, str, bool, tuple[tuple[str, str], ...]]:
    attempts: list[tuple[float, np.ndarray, str, OptimizeResult]] = []
    audit: list[dict[str, Any]] = []
    incumbent_residual = objective.residuals(objective.initial)
    incumbent_chi2 = float(incumbent_residual @ incumbent_residual)
    if not np.isfinite(incumbent_chi2):
        raise FloatingPointError("Non-finite expanded shared objective.")
    # scipy-stubs omits callable Jacobians; retain the real callable contract.
    solve = cast(Callable[..., OptimizeResult], least_squares)
    for index in range(fit_attempts):
        source = "incumbent" if index == 0 else f"independent_start_{index}"
        start = objective.initial.copy() if index == 0 else objective.independent_start(
            random_seed, spot_id, index,
        )
        event: dict[str, Any] = {"source": source, "initial_parameters": start.tolist()}
        try:
            result = solve(
                objective.residuals, start, jac=objective.jacobian,
                bounds=(objective.lower, objective.upper), method="trf", loss="linear",
                x_scale="jac", tr_solver="exact", max_nfev=fit_maxfev,
                ftol=fit_tolerance, xtol=fit_tolerance, gtol=fit_tolerance,
            )
            parameters = np.asarray(result.x, dtype=float)
            residual = objective.residuals(parameters)
            chi2 = float(residual @ residual)
            finite = bool(np.all(np.isfinite(parameters)) and np.isfinite(chi2))
            event.update(
                status=int(result.status), termination=str(result.message),
                nfev=int(result.nfev), converged=bool(result.success and finite),
                chi2=chi2 if finite else None,
            )
            if result.success and finite:
                attempts.append((chi2, parameters, source, result))
        except Exception as exc:
            event.update(converged=False, reason=f"{type(exc).__name__}: {exc}")
        audit.append(event)
    if not attempts:
        raise RuntimeError("No finite relaxed start converged. " + json.dumps(audit, allow_nan=False))
    chi2, parameters, source, result = min(attempts, key=lambda item: item[0])
    if chi2 > incumbent_chi2:
        # Retain the exact feasible incumbent instead of numerical worsening.
        parameters, source, chi2 = objective.initial.copy(), "incumbent", incumbent_chi2
        termination = "expanded_shared_optimum_retained"
    else:
        termination = str(result.message)
    common = sum(
        abs(value - chi2) <= 1e-6 * max(1.0, abs(chi2))
        for value, _, _, _ in attempts
    )
    optimization = (
        ("optimization_termination", termination),
        ("termination_status", str(result.status)),
        ("successful_full_grid_attempt_count", str(len(attempts))),
        ("common_basin_start_count", str(common)),
        ("used_all_active_native_points", "True"),
        ("starts", json.dumps(audit, allow_nan=False, sort_keys=True)),
    )
    return parameters, source, common >= 2, optimization


def _center_slopes(records: Sequence[RecordTrialResult], count: int) -> tuple[ComponentSlope, ...]:
    eligible = tuple(record for record in records if record.voltage is not None)
    voltages = np.asarray([record.voltage for record in eligible], dtype=float)
    if np.unique(voltages).size < 3:
        return tuple(ComponentSlope(index, None, "fewer_than_three_distinct_voltages") for index in range(count))
    centered = voltages - np.mean(voltages)
    denominator = float(centered @ centered)
    return tuple(
        ComponentSlope(
            index, float(centered @ np.asarray([record.centers_cm1[index] for record in eligible]) / denominator),
        )
        for index in range(count)
    )


def _trial_records(
    objective: _ShapeObjective,
    parameters: np.ndarray,
    shared_results: Sequence[FitResult],
    record_ids: Sequence[str],
    voltages: Sequence[float],
    bounds: tuple[float, float],
) -> tuple[tuple[RecordTrialResult, ...], float, float, str]:
    record_trials = []
    physical_audit = []
    chi2 = likelihood = 0.0
    for row, (record_id, voltage, x, y, sigma, template) in enumerate(zip(
        record_ids, voltages, objective.x_values, objective.y_values,
        objective.sigma_values, shared_results, strict=True,
    )):
        physical = parameters[objective.indices[row]]
        physical = physical[np.argsort(physical[:, 1], kind="stable")]
        components = tuple(
            replace(
                template.components[index], height=float(values[0]),
                center_cm1=float(values[1]), sigma_cm1=float(values[2]), eta=float(values[3]),
                asymmetry=float(values[4]) if values.size == 5 else None,
                fwhm_cm1=_component_fwhm_cm1(
                    float(values[2]), float(values[3]), float(values[4]) if values.size == 5 else None,
                ),
                standard_errors=(),
            )
            for index, values in enumerate(physical)
        )
        fitted = replace(template, components=components)
        record, value, log_likelihood = _record_trial(
            record_id, voltage, x, y, sigma,
            build_background_basis(x, sigma, bounds, "none"), bounds, fitted,
        )
        if not all(np.isfinite(number) for number in (
            value, log_likelihood, record.band_area, record.peak_max_over_sigma,
            *record.centers_cm1, *record.heights, *record.fwhm_cm1,
        ) if number is not None) or (
            record.band_centroid_cm1 is not None and not np.isfinite(record.band_centroid_cm1)
        ):
            raise FloatingPointError("Non-finite record fit diagnostics.")
        record_trials.append(replace(
            record, background_b0=None, background_b1_per_cm1=None,
            background_z_offset=None, background_z_span=None, background_z_rms=None,
        ))
        chi2 += value
        likelihood += log_likelihood
        physical_audit.append({"record_id": record_id, "parameters": physical.tolist()})
    return tuple(record_trials), chi2, likelihood, json.dumps(physical_audit, allow_nan=False, sort_keys=True)


def run_shape_sensitivity(
    inputs: RegionModelInput,
    region: SelectedRegion,
    profile: AcquisitionProfile,
    records_by_id: Mapping[str, SpectralRecord],
    *,
    fit_attempts: int = 2,
    fit_maxfev: int = 1200,
    fit_tolerance: float = 1e-8,
    random_seed: int = 0,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    spec: ShapeSensitivitySpec = ShapeSensitivitySpec(),
) -> tuple[ShapeTrial, ...]:
    """Return every requested SPOT/model/variant, preserving failures as rows."""
    matrices = build_voltage_matrices(region, inputs, records_by_id)
    if not matrices:
        raise ValueError("The parent region has no SPOT voltage matrices.")
    if spec.background_mode != "none":
        raise ValueError("Shape sensitivity requires background fixed to none.")
    trials: list[ShapeTrial] = []
    starts = max(spec.minimum_starts, fit_attempts)
    for matrix in matrices:
        rows = tuple(row for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate"))
        record_count = len(rows)
        n = sum(
            int(np.count_nonzero(inputs.fit_masks[inputs.record_ids.index(row.record_id)]))
            for row in rows
        )
        spot_id = matrix.rows[0].spot_id
        for count in spec.component_counts:
            for family in spec.families:
                try:
                    model_choice = ModelChoice(cast(ModelFamily, family), count)
                    fitter = StagedRegionFitter(
                        region, profile, fit_attempts=starts, fit_maxfev=fit_maxfev,
                        fit_tolerance=fit_tolerance, random_seed=random_seed,
                        assessment_max_rounds=1, policy=policy, voltage_solver=voltage_solver,
                        covariance_conditioning=covariance_conditioning,
                        width_parametrization=width_parametrization, residual_background="none",
                    )
                    indices = _validated_voltage_matrix_input_indices(matrix, region, inputs)
                    x_values, y_values, sigma_values = [
                        [np.asarray(values[index])[inputs.fit_masks[index]] for index in indices]
                        for values in (inputs.x_values, inputs.corrected_y_values, inputs.sigma_values)
                    ]
                    results, provenance = fitter.fit_voltage_matrix(
                        matrix, inputs, model_choice, assessment_matrices=matrices,
                    )
                    if len(results) != record_count or not all(result.success for result in results):
                        reasons = "; ".join(result.error or "fit_failed" for result in results if not result.success)
                        raise RuntimeError(reasons or "Incomplete shared SPOT fit.")
                    diagnostics = fitter._last_voltage_fit_diagnostics
                    shared_parameters = np.asarray(diagnostics["parameters"], dtype=float)
                    assessment, _ = _pooled_global_assessment(
                        inputs, region, profile, model_choice,
                        ((matrix, results, provenance, diagnostics),), policy=policy,
                    )
                    shared_confirmed = assessment_status(assessment, None).optimization == "repeat_convergence_confirmed"
                    ambiguous = "component_identity_ambiguous" in (
                        assessment.warning_codes + tuple(code for result in results for code in result.warnings)
                    )
                except Exception as exc:
                    for variant in spec.variants:
                        choice = ShapeChoice(family, count, variant)
                        not_applicable = variant == "asymmetry_free" and family == "pseudo_voigt"
                        trials.append(ShapeTrial(
                            region_id=region.region_id, spot_id=spot_id, choice=choice,
                            n_points=n, k_total=shape_parameter_count(record_count, choice),
                            status="not_applicable" if not_applicable else "failed",
                            reason=(
                                "symmetric_family_has_no_asymmetry_parameter" if not_applicable
                                else f"RuntimeError: Shared control failed: {type(exc).__name__}: {exc}"
                            ),
                            chi2=None, neg2_log_likelihood=None,
                            repeat_convergence_confirmed=None if not_applicable else False,
                        ))
                    continue
                for variant in spec.variants:
                    choice = ShapeChoice(family, count, variant)
                    fields: dict[str, Any] = {
                        "region_id": region.region_id, "spot_id": spot_id, "choice": choice,
                        "n_points": n, "k_total": shape_parameter_count(record_count, choice),
                    }
                    if variant == "asymmetry_free" and family == "pseudo_voigt":
                        trials.append(ShapeTrial(
                            **fields, status="not_applicable", reason="symmetric_family_has_no_asymmetry_parameter",
                            chi2=None, neg2_log_likelihood=None,
                        ))
                        continue
                    try:
                        objective = _ShapeObjective(
                            x_values, y_values, sigma_values, choice, shared_parameters,
                            region.bounds_cm1, fitter._sigma_bounds(model_choice),
                        )
                        if variant == "shared":
                            parameters = objective.initial
                            winner = "independent_starts_only"
                            confirmed = shared_confirmed
                            optimization = tuple(
                                (name, str(diagnostics[name]))
                                for name in (
                                    "optimization_termination", "successful_full_grid_attempt_count",
                                    "common_basin_start_count", "stronger_unconverged_start",
                                )
                                if name in diagnostics
                            )
                        else:
                            parameters, winner, confirmed, optimization = _fit_relaxed(
                                objective, fit_attempts=starts, fit_maxfev=fit_maxfev,
                                fit_tolerance=fit_tolerance, random_seed=random_seed, spot_id=spot_id,
                            )
                        records, chi2, likelihood, physical = _trial_records(
                            objective, parameters, results, tuple(row.record_id for row in rows),
                            tuple(row.voltage for row in rows), region.bounds_cm1,
                        )
                        trials.append(ShapeTrial(
                            **fields, status="ok", reason=None, chi2=chi2, neg2_log_likelihood=likelihood,
                            repeat_convergence_confirmed=confirmed, identity_ambiguous=ambiguous,
                            winner_source=winner, records=records, center_slopes=_center_slopes(records, count),
                            optimization=optimization + (("record_parameters", physical),),
                        ))
                    except Exception as exc:
                        trials.append(ShapeTrial(
                            **fields, status="failed", reason=f"{type(exc).__name__}: {exc}",
                            chi2=None, neg2_log_likelihood=None, repeat_convergence_confirmed=False,
                        ))
    return tuple(trials)
