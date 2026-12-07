from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import combinations
from math import fsum, sqrt
from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter
import struct
import threading
from typing import Callable, Final, Iterable, Iterator, Literal, Mapping, Optional, Sequence, assert_never
import unicodedata

import numpy as np
from scipy.optimize import OptimizeResult, brentq, curve_fit, least_squares, linear_sum_assignment
from scipy.optimize._numdiff import approx_derivative
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.sparse import csr_matrix, issparse

from .background_projection import (
    BACKGROUND_MODES,
    DEFAULT_RESIDUAL_BACKGROUND,
    BackgroundBasis,
    background_coefficients,
    background_prediction,
    build_background_basis,
    physical_coefficients,
    project_jacobian,
    project_residual,
)
from .config import acquisition_profile_sha256
from .models import (
    FWHM_MODEL_FAMILIES,
    MODEL_FAMILIES,
    _pseudo_voigt_value_and_jacobian,
    asymmetric_pseudo_voigt,
    component_parameter_names,
    component_fields,
    component_parameters,
    composite_pseudo_voigt,
    pseudo_voigt,
    shape_bounds,
    shape_default,
)
from .preprocess import (
    extract_roi,
    first_difference_mad_sigma,
    prepare_full_range_spectrum,
    sort_spectrum,
)
from .types import (
    AcquisitionProfile,
    OptimizerIterationTrace,
    CancelCheck,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    DecisionStatus,
    FitResult,
    FrozenJsonMap,
    ModelAssessment,
    ModelChoice,
    MatrixFitProvenance,
    ParameterUncertainty,
    PeakCandidate,
    PeakComponentFit,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    VoltageMatrixExclusion,
    VoltageMatrixInputError,
    VoltageMatrixQCCell,
    VoltageMatrixRow,
    VoltageSetMatrix,
    WarningEvidence,
    freeze_json_mapping,
    is_numerically_recoverable,
    peak_candidate_content_key,
)


def _compute_fit_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    n_params: int = 0,
) -> tuple[float, float, float | None, float, float]:
    """Compute RMSE, R²-like, reduced chi-square, AIC, and BIC.

    Reduced chi-square is unavailable without independently supplied noise.
    """
    residual = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residual**2)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 0:
        r2_like = 1.0 if rmse <= 1e-12 else 0.0
    else:
        r2_like = 1.0 - float(np.sum(residual**2) / denom)
    reduced_chi2 = None
    if sigma is not None and sigma.size == residual.size:
        chi2 = float(np.sum((residual / sigma) ** 2))
        dof = max(residual.size - n_params, 1)
        reduced_chi2 = chi2 / dof
    rss = max(float(np.sum(residual**2)), 1e-12)
    n_obs = max(int(residual.size), 1)
    aic = float(n_obs * np.log(rss / n_obs) + 2.0 * max(n_params, 1))
    bic = float(n_obs * np.log(rss / n_obs) + np.log(n_obs) * max(n_params, 1))
    return rmse, r2_like, reduced_chi2, aic, bic


def _background_quality_score(y_corrected: np.ndarray) -> float:
    """Estimate how well the local baseline was removed.

    Higher is better and the practical range is ~0..1 for normal inputs.
    """
    if y_corrected.size < 6:
        return 0.0
    edge_count = max(2, int(round(y_corrected.size * 0.1)))
    edges = np.concatenate([y_corrected[:edge_count], y_corrected[-edge_count:]])
    peak_span = max(float(np.max(y_corrected) - np.min(y_corrected)), 1e-6)
    edge_median = abs(float(np.median(edges)))
    negative_fraction = float(np.mean(y_corrected < 0))
    penalty = (edge_median / peak_span) + 0.5 * negative_fraction
    return float(max(0.0, 1.0 - penalty))


def _clip_to_bounds(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(values, lower), upper)


def _roi_union_mask(x: np.ndarray, rois: tuple[tuple[float, float], ...] | None) -> np.ndarray:
    if not rois:
        return np.ones(x.size, dtype=bool)
    mask = np.zeros(x.size, dtype=bool)
    for low, high in rois:
        mask |= (x >= float(low)) & (x <= float(high))
    return mask


STAGED_FIT_POLICY = "best_finite_native_chi2_aicc/v2"
LEGACY_FIT_POLICY = "legacy_eligibility_v1"

# Legacy unselected-region choices; selected candidate pools search all counts.
STAGED_MODEL_CHOICES = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
    ModelChoice("pseudo_voigt", 2),
    ModelChoice("asymmetric_pseudo_voigt", 2),
)


def assessment_policy_for_selected_peaks(
    region: SelectedRegion,
    *,
    legacy_component_count: int | None = None,
    policy: str = STAGED_FIT_POLICY,
) -> tuple[str, tuple[ModelChoice, ...], str]:
    selected_count = len(region.candidate_ids)
    if selected_count == 0:
        if policy != LEGACY_FIT_POLICY and getattr(region, "selection_origin", None) == "manual":
            if legacy_component_count is not None and legacy_component_count != 1:
                return (
                    "unsupported_selection",
                    (),
                    f"Legacy requested component count {legacy_component_count} is "
                    "outside the manual single-component range 1..1.",
                )
            return (
                "ready",
                tuple(ModelChoice(family, 1) for family in MODEL_FAMILIES),
                "Compare all four model families at 1 component in the analyst-defined manual region.",
            )
        return (
            "peak_selection_required",
            (),
            "Select one or more peak candidates before assessing model families.",
        )
    if (
        legacy_component_count is not None
        and not 1 <= legacy_component_count <= selected_count
    ):
        return (
            "unsupported_selection",
            (),
            "Legacy requested component count "
            f"{legacy_component_count} is outside the selected candidate pool "
            f"range 1..{selected_count}.",
        )
    counts = (
        (legacy_component_count,)
        if legacy_component_count is not None
        else range(1, selected_count + 1)
    )
    families = (
        ("pseudo_voigt", "asymmetric_pseudo_voigt")
        if policy == LEGACY_FIT_POLICY else MODEL_FAMILIES
    )
    family_description = (
        "both legacy model families" if policy == LEGACY_FIT_POLICY
        else "all four model families"
    )
    return (
        "ready",
        tuple(
            ModelChoice(family, count)
            for count in counts
            for family in families
        ),
        f"Compare {family_description} across every supported count in the selected "
        "candidate pool."
        if legacy_component_count is None
        else f"Compare {family_description} at the explicitly requested legacy count.",
    )


_ELIGIBILITY_PROMINENCE_RATIO_FACTOR = 0.5
# Sufficient resolved-pair exception; configured broad-pair acceptance is retained.
RESOLVED_COMPONENT_SEPARATION_FWHM_FACTOR: Final = 2.0
GLOBAL_VOLTAGE_FIT_MAX_POINTS_PER_RECORD = 601
GLOBAL_VOLTAGE_LSMR_TOLERANCE = 1e-12
VOLTAGE_SOLVERS = ("lsmr", "dense_exact")
DEFAULT_VOLTAGE_SOLVER = "lsmr"
COVARIANCE_CONDITIONINGS = ("raw", "column_scaled")
DEFAULT_COVARIANCE_CONDITIONING = "raw"
WIDTH_PARAMETRIZATIONS = ("sigma", "fwhm")
DEFAULT_WIDTH_PARAMETRIZATION = "sigma"
NOISE_MODELS = ("roi_first_diff_mad", "flank_ar1_profile")
DEFAULT_NOISE_MODEL = "roi_first_diff_mad"
GLOBAL_VOLTAGE_DENSE_SOLVER_PARAMETER_LIMIT = 1000
GLOBAL_VOLTAGE_DENSE_SOLVER_ELEMENT_LIMIT = 4_000_000
GLOBAL_VOLTAGE_DENSE_COVARIANCE_PARAMETER_LIMIT = 48
GLOBAL_VOLTAGE_COMMON_BASIN_DELTA_CHI2 = 1.0
GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS = 3
GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS = 6


_VOLTAGE_PATH_SNAPSHOT: ContextVar[dict[str, str] | None] = ContextVar(
    "voltage_path_snapshot", default=None
)


def _resolve_voltage_path(value: str | Path) -> str:
    resolved = str(Path(value).resolve(strict=False))
    normalized = os.path.normcase(os.path.normpath(unicodedata.normalize("NFC", resolved)))
    rendered = normalized.replace("\\", "/")
    if len(rendered) > 1 and rendered.endswith("/") and not Path(rendered).anchor == rendered:
        rendered = rendered.rstrip("/")
    return rendered


def _canonical_voltage_path(value: str | Path) -> str:
    snapshot = _VOLTAGE_PATH_SNAPSHOT.get()
    cached = None if snapshot is None else snapshot.get(str(value))
    return _resolve_voltage_path(value) if cached is None else cached


@contextmanager
def _voltage_path_snapshot(paths: Iterable[str]) -> Iterator[None]:
    """Freeze admitted path identities for this run, not source freshness checks."""
    snapshot: dict[str, str] = {}
    for path in paths:
        canonical = _resolve_voltage_path(path)
        snapshot[path] = canonical
        snapshot[canonical] = canonical
        parent = str(Path(canonical).parent)
        if parent not in snapshot:
            snapshot[parent] = _resolve_voltage_path(parent)
    token = _VOLTAGE_PATH_SNAPSHOT.set(snapshot)
    try:
        yield
    finally:
        _VOLTAGE_PATH_SNAPSHOT.reset(token)


def _normalized_voltage(value: float) -> np.float64:
    normalized = np.float64(value)
    return np.float64(0.0) if normalized == 0.0 else normalized


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _binary_frame(tag: str, payload: bytes) -> bytes:
    encoded = tag.encode("ascii")
    return struct.pack("<H", len(encoded)) + encoded + struct.pack("<Q", len(payload)) + payload


def _voltage_matrix_input_digest(
    canonical: bytes,
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    active_mask: np.ndarray,
) -> str:
    input_bytes = b"sers-voltage-input/v1\0" + _binary_frame("matrix-json", canonical)
    input_bytes += _binary_frame("shape", struct.pack("<QQ", *x.shape))
    for row_index in range(x.shape[0]):
        mask = active_mask[row_index]
        input_bytes += _binary_frame("row-index", struct.pack("<Q", row_index))
        input_bytes += _binary_frame("active-mask", mask.astype(np.uint8).tobytes(order="C"))
        for tag, values in (
            ("x-active", x[row_index]),
            ("y-active", y[row_index]),
            ("sigma-active", sigma[row_index]),
        ):
            input_bytes += _binary_frame(
                tag,
                np.asarray(values[mask], dtype="<f8").tobytes(order="C"),
            )
    return sha256(input_bytes).hexdigest()


FIT_SEED_DERIVATION: Final = "fitted_content_region_bounds/v1"


def _fit_content_seed(
    random_seed: int,
    bounds_cm1: Iterable[float],
    family: str,
    component_count: int,
    inputs: RegionModelInput,
    indices: Iterable[int],
    *,
    scope: str,
) -> int:
    """Seed multistart draws from the fitted arrays and settings only.

    Record paths, record ids, region ordinals and matrix ids are labels, so
    byte-identical spectra fitted from another folder or under another region
    number must draw the same starts.
    """
    seed_bytes = b"sers-fit-seed/v1\0" + _binary_frame("scope", scope.encode("ascii"))
    seed_bytes += _binary_frame("random-seed", str(int(random_seed)).encode("ascii"))
    seed_bytes += _binary_frame(
        "region-bounds",
        np.asarray(tuple(bounds_cm1), dtype="<f8").tobytes(order="C"),
    )
    seed_bytes += _binary_frame("family", family.encode("utf-8"))
    seed_bytes += _binary_frame("component-count", str(int(component_count)).encode("ascii"))
    for index in indices:
        mask = np.asarray(inputs.fit_masks[index], dtype=bool)
        seed_bytes += _binary_frame("active-mask", mask.astype(np.uint8).tobytes(order="C"))
        for tag, values in (
            ("x-active", inputs.x_values[index]),
            ("y-active", inputs.corrected_y_values[index]),
            ("sigma-active", inputs.sigma_values[index]),
        ):
            seed_bytes += _binary_frame(
                tag,
                np.asarray(values, dtype="<f8")[mask].tobytes(order="C"),
            )
    return int.from_bytes(sha256(seed_bytes).digest()[:8], "little")


def _assessment_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _assessment_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        if type(value).__name__ == "_FrozenJsonObject" or (
            type(value) is tuple
            and bool(value)
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {
                item[0]: _assessment_json_value(item[1])
                for item in value
            }
        return [_assessment_json_value(item) for item in value]
    if isinstance(value, list):
        return [_assessment_json_value(item) for item in value]
    if isinstance(value, (float, np.floating)):
        normalized = float(np.float64(value))
        if not np.isfinite(normalized):
            raise ValueError("assessment input requires finite nested floats")
        return normalized.hex()
    return value


def _region_assessment_input_digest(
    region: SelectedRegion,
    inputs: RegionModelInput,
    profile: AcquisitionProfile,
    matrices: tuple[VoltageSetMatrix, ...],
    *,
    random_seed: int,
    fit_attempts: int,
    fit_tolerance: float,
    fit_maxfev: int,
    assessment_max_rounds: int = GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    residual_background: str = DEFAULT_RESIDUAL_BACKGROUND,
) -> str:
    if policy not in (STAGED_FIT_POLICY, LEGACY_FIT_POLICY):
        raise ValueError("Unknown staged fit policy.")
    if voltage_solver not in VOLTAGE_SOLVERS:
        raise ValueError(f"voltage_solver must be one of {VOLTAGE_SOLVERS}.")
    if covariance_conditioning not in COVARIANCE_CONDITIONINGS:
        raise ValueError(f"covariance_conditioning must be one of {COVARIANCE_CONDITIONINGS}.")
    if width_parametrization not in WIDTH_PARAMETRIZATIONS:
        raise ValueError(f"width_parametrization must be one of {WIDTH_PARAMETRIZATIONS}.")
    if residual_background not in BACKGROUND_MODES:
        raise ValueError(f"residual_background must be one of {BACKGROUND_MODES}.")
    domain = "sers-region-assessment/v1" if policy == LEGACY_FIT_POLICY else "sers-region-assessment/v2"
    selected_candidate_ids = list(region.candidate_ids)
    _, choices, _ = assessment_policy_for_selected_peaks(region, policy=policy)
    payload = {
        "schema": domain,
        "region_id": region.region_id,
        "region_bounds_hex": [
            float(np.float64(value)).hex() for value in region.bounds_cm1
        ],
        "selected_candidate_ids": selected_candidate_ids,
        "matrix_refs": [
            {
                "matrix_id": matrix.matrix_id,
                "matrix_input_sha256": matrix.matrix_input_sha256,
            }
            for matrix in sorted(
                matrices,
                key=lambda item: (item.canonical_parent, item.matrix_id),
            )
        ],
        "choices": [
            {
                "choice_id": f"{choice.family}_{choice.component_count}",
                "family": choice.family,
                "component_count": choice.component_count,
                "selected_candidate_ids": selected_candidate_ids,
            }
            for choice in choices
        ],
        "model_search_policy": (
            "manual_bounds_single_component/v1"
            if (
                not selected_candidate_ids
                and getattr(region, "selection_origin", None) == "manual"
                and policy != LEGACY_FIT_POLICY
            )
            else "selected_candidate_pool_counts_1_through_n/v1"
        ),
        "provenance": {
            "acquisition_profile_sha256": acquisition_profile_sha256(profile),
            "baseline_provenance": _assessment_json_value(
                inputs.baseline_provenance
            ),
            "likelihood": inputs.likelihood,
        },
        "optimizer": {
            "center_constraint_policy": "region_bounds_with_postfit_identity_and_separation/v1",
            "component_separation_policy": "configured_spacing_or_resolved_fwhm_pair/v1",
            "resolved_component_separation_fwhm_factor_hex": float(
                RESOLVED_COMPONENT_SEPARATION_FWHM_FACTOR
            ).hex(),
            "start_component_alignment": "matrix_median_center/v1",
            "candidate_pool_start_policy": "bounded_lexicographic_subsets_then_jitter/v1",
            "common_basin_delta_chi2_hex": float(GLOBAL_VOLTAGE_COMMON_BASIN_DELTA_CHI2).hex(),
            "seed": random_seed,
            "attempt_count": fit_attempts,
            "ftol_hex": float(np.float64(fit_tolerance)).hex(),
            "xtol_hex": float(np.float64(fit_tolerance)).hex(),
            "gtol_hex": float(np.float64(fit_tolerance)).hex(),
            "max_nfev": fit_maxfev,
            "x_scale": "jac",
            "jacobian_policy": "analytic_csr/v1",
            "same_grid_warm_reuse_policy": "finite_final_gradient/v1",
            "warm_start_continuation_policy": "finite_budget_limited_iterate/v1",
            "assessment_reoptimization_policy": (
                "scientific_gates_retained_independent_starts/v2"
                if policy == LEGACY_FIT_POLICY else STAGED_FIT_POLICY
            ),
            "assessment_max_rounds": assessment_max_rounds,
            "round_total_start_count": "requested_attempt_count_times_round",
            "round_max_nfev": "requested_max_nfev_times_round",
            "round_continuation_policy": "best_finite_native_iterate_per_independent_start/v1",
            "tr_solver": "lsmr",
            "lsmr_atol_hex": float(GLOBAL_VOLTAGE_LSMR_TOLERANCE).hex(),
            "lsmr_btol_hex": float(GLOBAL_VOLTAGE_LSMR_TOLERANCE).hex(),
            "warm_start_max_points_per_record": (
                GLOBAL_VOLTAGE_FIT_MAX_POINTS_PER_RECORD
            ),
            "final_grid": "all_active_native_points",
        },
    }
    if policy != LEGACY_FIT_POLICY:
        payload["optimizer"]["seed_derivation"] = FIT_SEED_DERIVATION
    if voltage_solver != DEFAULT_VOLTAGE_SOLVER:
        payload["optimizer"]["voltage_solver"] = voltage_solver
    if covariance_conditioning != DEFAULT_COVARIANCE_CONDITIONING:
        payload["optimizer"]["covariance_conditioning"] = covariance_conditioning
    if width_parametrization != DEFAULT_WIDTH_PARAMETRIZATION:
        payload["optimizer"]["width_parametrization"] = width_parametrization
    if residual_background != DEFAULT_RESIDUAL_BACKGROUND:
        payload["optimizer"]["residual_background"] = residual_background
    if inputs.noise_model != DEFAULT_NOISE_MODEL:
        payload["optimizer"]["noise_model"] = inputs.noise_model
    return sha256(
        domain.encode("ascii") + b"\0" + _canonical_json_bytes(payload)
    ).hexdigest()


def build_region_assessment_scope(
    region: SelectedRegion,
    inputs: RegionModelInput,
    profile: AcquisitionProfile,
    records_by_id: Mapping[str, SpectralRecord],
    *,
    random_seed: int,
    fit_attempts: int,
    fit_tolerance: float,
    fit_maxfev: int,
    assessment_max_rounds: int = GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    residual_background: str = DEFAULT_RESIDUAL_BACKGROUND,
) -> tuple[tuple[VoltageSetMatrix, ...], tuple[VoltageSetMatrix, ...], str]:
    matrices = build_voltage_matrices(region, inputs, records_by_id)
    assessment_input_sha256 = _region_assessment_input_digest(
        region,
        inputs,
        profile,
        matrices,
        random_seed=random_seed,
        fit_attempts=fit_attempts,
        fit_tolerance=fit_tolerance,
        fit_maxfev=fit_maxfev,
        assessment_max_rounds=assessment_max_rounds,
        policy=policy,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
        residual_background=residual_background,
    )
    eligible = tuple(
        matrix for matrix in matrices if matrix.status == "global_eligible"
    )
    return matrices, eligible, assessment_input_sha256


@dataclass(slots=True)
class _VoltageSourceRow:
    index: int
    record_id: str
    canonical_filepath: str
    canonical_parent: str
    spot_id: str
    voltage: np.float64
    applied: bool
    row_status: str = "included_global"


def _matrix_payload(
    region: SelectedRegion,
    canonical_parent: str,
    sources: Iterable[_VoltageSourceRow],
) -> dict[str, object]:
    return {
        "schema": "sers-voltage-matrix/v1",
        "region_id": region.region_id,
        "region_bounds_hex": [float(np.float64(value)).hex() for value in region.bounds_cm1],
        "canonical_parent": canonical_parent,
        "selected_candidate_ids": list(region.candidate_ids),
        "rows": [
            {
                "spot_id": source.spot_id,
                "voltage_hex": float(source.voltage).hex(),
                "record_id": source.record_id,
                "canonical_filepath": source.canonical_filepath,
                "row_status": source.row_status,
            }
            for source in sources
        ],
    }


def _invalid_voltage_matrix(
    *,
    matrix_id: str,
    region: SelectedRegion,
    canonical_parent: str,
    rows: tuple[VoltageMatrixRow, ...],
    exclusions: tuple[VoltageMatrixExclusion, ...],
    errors: tuple[VoltageMatrixInputError, ...],
) -> VoltageSetMatrix:
    matrix = object.__new__(VoltageSetMatrix)
    values = {
        "matrix_id": matrix_id,
        "matrix_input_sha256": None,
        "region_id": region.region_id,
        "region_bounds_cm1": tuple(region.bounds_cm1),
        "canonical_parent": canonical_parent,
        "selected_candidate_ids": tuple(region.candidate_ids),
        "rows": rows,
        "exclusions": exclusions,
        "qc_cells": (),
        "status": "input_integrity_error",
        "input_errors": errors,
        "x": np.empty((0, 0), dtype=np.float64),
        "y": np.empty((0, 0), dtype=np.float64),
        "sigma": np.empty((0, 0), dtype=np.float64),
        "active_mask": np.empty((0, 0), dtype=np.bool_),
    }
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
        object.__setattr__(matrix, name, value)
    return matrix


def build_voltage_matrices(
    region: SelectedRegion,
    inputs: RegionModelInput,
    records_by_id: Mapping[str, SpectralRecord],
    *,
    exclusions: Iterable[VoltageMatrixExclusion] = (),
) -> tuple[VoltageSetMatrix, ...]:
    supplied_exclusions = tuple(exclusions)
    sources_by_parent: dict[str, list[_VoltageSourceRow]] = {}
    generated_exclusions: list[VoltageMatrixExclusion] = []
    count = len(inputs.record_ids)
    for index in range(count):
        record_id = str(inputs.record_ids[index])
        filepath = str(inputs.filepaths[index]) if index < len(inputs.filepaths) else record_id
        canonical_filepath = _canonical_voltage_path(filepath)
        canonical_parent = _canonical_voltage_path(Path(canonical_filepath).parent)
        record = records_by_id.get(record_id)
        if record is None:
            generated_exclusions.append(
                VoltageMatrixExclusion(
                    region.region_id,
                    canonical_parent,
                    record_id,
                    "excluded_missing_record",
                    "Source record metadata is unavailable.",
                )
            )
            continue
        record_path = _canonical_voltage_path(record.filepath)
        canonical_filepath = _canonical_voltage_path(filepath or record_path)
        canonical_parent = _canonical_voltage_path(Path(canonical_filepath).parent)
        spot_value = next(
            (
                str(value).strip()
                for value in (record.spot_letter, record.spot_folder, Path(canonical_parent).name)
                if value is not None and str(value).strip()
            ),
            Path(canonical_parent).name,
        )
        source = _VoltageSourceRow(
            index=index,
            record_id=record_id,
            canonical_filepath=canonical_filepath,
            canonical_parent=canonical_parent,
            spot_id=unicodedata.normalize("NFC", spot_value),
            voltage=_normalized_voltage(record.voltage),
            applied=bool(record.metadata.get("is_voltage_applied", True)),
        )
        sources_by_parent.setdefault(canonical_parent, []).append(source)

    all_sources = tuple(source for values in sources_by_parent.values() for source in values)
    region_voltages = sorted(
        {
            float(source.voltage)
            for source in all_sources
            if source.applied and np.isfinite(source.voltage)
        }
    )
    matrices: list[VoltageSetMatrix] = []
    all_exclusions = supplied_exclusions + tuple(generated_exclusions)
    for canonical_parent, unordered_sources in sources_by_parent.items():
        integrity_errors: list[VoltageMatrixInputError] = []
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        for source in unordered_sources:
            if source.record_id in seen_ids:
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "record_id", "duplicate_within_matrix"))
            else:
                seen_ids.add(source.record_id)
            if source.canonical_filepath in seen_paths:
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "canonical_filepath", "duplicate_within_matrix"))
            else:
                seen_paths.add(source.canonical_filepath)

        applied_groups: dict[tuple[str, str], list[_VoltageSourceRow]] = {}
        for source in unordered_sources:
            if not np.isfinite(source.voltage):
                source.row_status = "individual_only_nonfinite_voltage"
            elif not source.applied:
                source.row_status = "individual_only_non_applied"
            else:
                applied_groups.setdefault((source.spot_id, float(source.voltage).hex()), []).append(source)
        for members in applied_groups.values():
            members.sort(key=lambda item: (item.canonical_filepath, item.record_id))
            for offset, source in enumerate(members):
                source.row_status = "included_global" if offset == 0 else "duplicate_replicate"
        sources = tuple(
            sorted(
                unordered_sources,
                key=lambda item: (
                    2 if not np.isfinite(item.voltage) else (1 if not item.applied else 0),
                    float(item.voltage) if np.isfinite(item.voltage) else 0.0,
                    item.canonical_filepath,
                    item.record_id,
                ),
            )
        )
        payload = _matrix_payload(region, canonical_parent, sources)
        canonical = _canonical_json_bytes(payload)
        matrix_id = sha256(b"sers-voltage-matrix/v1\0" + canonical).hexdigest()
        rows = tuple(
            VoltageMatrixRow(
                matrix_id,
                source.spot_id,
                float(source.voltage),
                source.record_id,
                source.canonical_filepath,
                source.row_status,  # type: ignore[arg-type]
            )
            for source in sources
        )
        matrix_exclusions = tuple(
            item for item in all_exclusions
            if item.region_id == region.region_id and item.canonical_parent == canonical_parent
        )

        bounds = tuple(region.bounds_cm1)
        if len(bounds) != 2 or not all(np.isfinite(value) for value in bounds) or not bounds[0] < bounds[1]:
            integrity_errors.append(VoltageMatrixInputError(canonical_parent, region.region_id, "region_bounds_cm1", "finite_increasing_bounds_required"))
        validated: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for source in sources:
            fields: dict[str, np.ndarray] = {}
            for name, collection, dtype in (
                ("x", inputs.x_values, float),
                ("y", inputs.corrected_y_values, float),
                ("active_mask", inputs.fit_masks, None),
                ("sigma", inputs.sigma_values, float),
            ):
                try:
                    value = np.asarray(collection[source.index], dtype=dtype)
                except (IndexError, TypeError, ValueError):
                    integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, name, "unreadable_array"))
                    continue
                fields[name] = value
                if value.ndim != 1:
                    integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, name, "one_dimensional_required"))
                elif value.size == 0:
                    integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, name, "nonempty_required"))
            if len(fields) != 4 or any(value.ndim != 1 for value in fields.values()):
                continue
            lengths = {value.size for value in fields.values()}
            if len(lengths) != 1:
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "shape", "equal_lengths_required"))
                continue
            raw_mask = fields["active_mask"]
            if raw_mask.dtype != np.bool_:
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "active_mask", "boolean_dtype_required"))
                continue
            mask = np.asarray(raw_mask, dtype=bool)
            if not np.any(mask):
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "active_mask", "active_point_required"))
                continue
            invalid_active = False
            for name in ("x", "y", "sigma"):
                if not np.all(np.isfinite(fields[name][mask])):
                    integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, name, "finite_active_values_required"))
                    invalid_active = True
            if np.any(fields["sigma"][mask] <= 0.0):
                integrity_errors.append(VoltageMatrixInputError(canonical_parent, source.record_id, "sigma", "positive_active_values_required"))
                invalid_active = True
            if not invalid_active:
                validated[source.index] = (fields["x"], fields["y"], fields["sigma"], mask)

        if integrity_errors:
            matrices.append(
                _invalid_voltage_matrix(
                    matrix_id=matrix_id,
                    region=region,
                    canonical_parent=canonical_parent,
                    rows=rows,
                    exclusions=matrix_exclusions,
                    errors=tuple(integrity_errors),
                )
            )
            continue
        max_points = max(validated[source.index][0].size for source in sources)
        x = np.full((len(sources), max_points), np.nan, dtype=np.float64)
        y = np.full_like(x, np.nan)
        sigma = np.full_like(x, np.nan)
        active_mask = np.zeros(x.shape, dtype=bool)
        for row_index, source in enumerate(sources):
            source_x, source_y, source_sigma, source_mask = validated[source.index]
            length = source_x.size
            active_mask[row_index, :length] = source_mask
            x[row_index, :length][source_mask] = source_x[source_mask]
            y[row_index, :length][source_mask] = source_y[source_mask]
            sigma[row_index, :length][source_mask] = source_sigma[source_mask]
        input_digest = _voltage_matrix_input_digest(
            canonical,
            x,
            y,
            sigma,
            active_mask,
        )
        qc_cells: list[VoltageMatrixQCCell] = []
        for spot_id in sorted({source.spot_id for source in sources}):
            for voltage in region_voltages:
                members = sorted(
                    (
                        source for source in sources
                        if source.spot_id == spot_id and source.applied and np.isfinite(source.voltage) and float(source.voltage) == voltage
                    ),
                    key=lambda item: (item.canonical_filepath, item.record_id),
                )
                status = "missing_expected_voltage" if not members else ("observed" if len(members) == 1 else "duplicate_replicate")
                qc_cells.append(VoltageMatrixQCCell(matrix_id, spot_id, voltage, status, tuple(item.record_id for item in members)))  # type: ignore[arg-type]
        objective = [row for row in rows if row.row_status in ("included_global", "duplicate_replicate")]
        distinct_voltages = {row.voltage_hex for row in objective}
        status = "global_eligible" if len(objective) >= 2 and len(distinct_voltages) >= 2 else "global_ineligible_insufficient_voltage"
        matrices.append(
            VoltageSetMatrix(
                matrix_id, input_digest, region.region_id, tuple(region.bounds_cm1), canonical_parent,
                tuple(region.candidate_ids), rows, matrix_exclusions, tuple(qc_cells), status, (),
                x, y, sigma, active_mask,
            )
        )
    return tuple(sorted(matrices, key=lambda item: (item.canonical_parent, item.matrix_id)))


def _validated_voltage_matrix_input_indices(
    matrix: VoltageSetMatrix,
    region: SelectedRegion,
    inputs: RegionModelInput,
) -> tuple[int, ...]:
    def fail(reason: str) -> None:
        raise ValueError(f"matrix input integrity mismatch: {reason}")

    if matrix.region_id != region.region_id:
        fail("region identity")
    if tuple(matrix.region_bounds_cm1) != tuple(region.bounds_cm1):
        fail("region bounds")
    if tuple(matrix.selected_candidate_ids) != tuple(region.candidate_ids):
        fail("selected candidate ids")
    input_candidate_ids = tuple(item.candidate_id for item in inputs.selected_candidates)
    if input_candidate_ids != tuple(matrix.selected_candidate_ids):
        fail("companion candidate ids")

    payload = {
        "schema": "sers-voltage-matrix/v1",
        "region_id": matrix.region_id,
        "region_bounds_hex": [
            float(np.float64(value)).hex() for value in matrix.region_bounds_cm1
        ],
        "canonical_parent": matrix.canonical_parent,
        "selected_candidate_ids": list(matrix.selected_candidate_ids),
        "rows": [
            {
                "spot_id": row.spot_id,
                "voltage_hex": row.voltage_hex,
                "record_id": row.record_id,
                "canonical_filepath": row.canonical_filepath,
                "row_status": row.row_status,
            }
            for row in matrix.rows
        ],
    }
    canonical = _canonical_json_bytes(payload)
    if sha256(b"sers-voltage-matrix/v1\0" + canonical).hexdigest() != matrix.matrix_id:
        fail("matrix scalar digest")

    matrix_arrays = (
        np.asarray(matrix.x),
        np.asarray(matrix.y),
        np.asarray(matrix.sigma),
        np.asarray(matrix.active_mask),
    )
    if (
        any(value.ndim != 2 for value in matrix_arrays)
        or len({value.shape for value in matrix_arrays}) != 1
        or matrix.x.shape[0] != len(matrix.rows)
        or matrix.active_mask.dtype != np.bool_
    ):
        fail("matrix array shape")
    if _voltage_matrix_input_digest(canonical, *matrix_arrays) != matrix.matrix_input_sha256:
        fail("matrix numerical digest")

    identity_to_index: dict[tuple[str, str], int] = {}
    for index, (record_id, filepath) in enumerate(
        zip(inputs.record_ids, inputs.filepaths, strict=True)
    ):
        identity = (record_id, _canonical_voltage_path(filepath))
        if identity in identity_to_index:
            fail("duplicate companion row identity")
        identity_to_index[identity] = index

    companion_x = np.full(matrix.x.shape, np.nan, dtype=np.float64)
    companion_y = np.full(matrix.y.shape, np.nan, dtype=np.float64)
    companion_sigma = np.full(matrix.sigma.shape, np.nan, dtype=np.float64)
    companion_mask = np.zeros(matrix.active_mask.shape, dtype=np.bool_)
    ordered_indices: list[int] = []
    for row_index, row in enumerate(matrix.rows):
        identity = (row.record_id, row.canonical_filepath)
        if identity not in identity_to_index:
            fail("missing companion row identity")
        index = identity_to_index[identity]
        ordered_indices.append(index)
        values = (
            np.asarray(inputs.x_values[index], dtype=np.float64),
            np.asarray(inputs.corrected_y_values[index], dtype=np.float64),
            np.asarray(inputs.sigma_values[index], dtype=np.float64),
            np.asarray(inputs.fit_masks[index]),
        )
        if any(value.ndim != 1 for value in values):
            fail("companion row dimensionality")
        if len({value.size for value in values}) != 1 or values[0].size == 0:
            fail("companion row shape")
        if values[3].dtype != np.bool_ or values[0].size > matrix.x.shape[1]:
            fail("companion active mask")
        length = values[0].size
        companion_mask[row_index, :length] = values[3]
        for target, source in zip(
            (companion_x, companion_y, companion_sigma),
            values[:3],
            strict=True,
        ):
            target[row_index, :length][values[3]] = source[values[3]]
        if not np.array_equal(companion_mask[row_index], matrix.active_mask[row_index]):
            fail("active mask drift")
        active = matrix.active_mask[row_index]
        for field_name, companion, stored in (
            ("x", companion_x, matrix.x),
            ("y", companion_y, matrix.y),
            ("sigma", companion_sigma, matrix.sigma),
        ):
            if not np.array_equal(companion[row_index, active], stored[row_index, active]):
                fail(f"{field_name} array drift")

    companion_digest = _voltage_matrix_input_digest(
        canonical,
        companion_x,
        companion_y,
        companion_sigma,
        companion_mask,
    )
    if companion_digest != matrix.matrix_input_sha256:
        fail("companion numerical digest")
    objective_statuses = {"included_global", "duplicate_replicate"}
    return tuple(
        index
        for index, row in zip(ordered_indices, matrix.rows, strict=True)
        if row.row_status in objective_statuses
    )


def _bounded_voltage_fit_grid(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    *,
    max_points: int = GLOBAL_VOLTAGE_FIT_MAX_POINTS_PER_RECORD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x.size <= max_points:
        return x, y, sigma
    indices = np.unique(
        np.linspace(0, x.size - 1, max_points, dtype=np.int64)
    )
    return x[indices], y[indices], sigma[indices]


def _global_voltage_jacobian_sparsity(
    residual_sizes: tuple[int, ...],
    *,
    local_size: int,
    shared_size: int,
) -> csr_matrix:
    """Describe the independent-record/shared-shape Jacobian structure."""
    record_count = len(residual_sizes)
    local_parameter_count = record_count * local_size
    total_parameters = local_parameter_count + shared_size
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    row_offset = 0
    shared_columns = np.arange(local_parameter_count, total_parameters, dtype=int)
    for record_offset, residual_size in enumerate(residual_sizes):
        row_indices = np.arange(row_offset, row_offset + residual_size, dtype=int)
        local_columns = np.arange(
            record_offset * local_size,
            (record_offset + 1) * local_size,
            dtype=int,
        )
        rows.append(np.repeat(row_indices, local_size + shared_size))
        columns.append(
            np.tile(
                np.concatenate((local_columns, shared_columns)),
                residual_size,
            )
        )
        row_offset += residual_size
    if not rows:
        return csr_matrix((0, total_parameters), dtype=bool)
    return csr_matrix(
        (
            np.ones(sum(row.size for row in rows), dtype=bool),
            (np.concatenate(rows), np.concatenate(columns)),
        ),
        shape=(row_offset, total_parameters),
        dtype=bool,
    )


class _VoltageFitEvaluation:
    def __init__(
        self,
        x_values: list[np.ndarray],
        y_values: list[np.ndarray],
        sigma_values: list[np.ndarray],
        choice: ModelChoice,
        *,
        analytic: bool,
        cancel_check: CancelCheck | None = None,
        residual_background: str = DEFAULT_RESIDUAL_BACKGROUND,
        bounds: tuple[float, float] | None = None,
    ) -> None:
        if residual_background not in BACKGROUND_MODES:
            raise ValueError(f"residual_background must be one of {BACKGROUND_MODES}.")
        self.background_bases: tuple[BackgroundBasis, ...] = ()
        if residual_background != DEFAULT_RESIDUAL_BACKGROUND:
            if bounds is None:
                raise ValueError("Residual background projection requires region bounds.")
            self.background_bases = tuple(
                build_background_basis(x, sigma, bounds, residual_background)
                for x, sigma in zip(x_values, sigma_values, strict=True)
            )
        self.choice = choice
        self.analytic = analytic
        self.cancel_check = cancel_check
        self.record_count = len(x_values)
        self.local_size = 2 * choice.component_count
        self.block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        self.shared_size = (self.block_size - 2) * choice.component_count
        sizes = tuple(values.size for values in x_values)
        self.sparsity = _global_voltage_jacobian_sparsity(
            sizes, local_size=self.local_size, shared_size=self.shared_size,
        )
        offsets = np.cumsum((0,) + sizes)
        groups: dict[bytes, list[int]] = {}
        for index, x in enumerate(x_values):
            groups.setdefault(x.tobytes(), []).append(index)
        self.batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for group in groups.values():
            x = x_values[group[0]]
            batch_size = max(1, 262_144 // max(1, x.size * choice.component_count))
            for start in range(0, len(group), batch_size):
                indices = np.asarray(group[start:start + batch_size], dtype=int)
                rows = offsets[indices, None] + np.arange(x.size)[None, :]
                self.batches.append((
                    indices, x,
                    np.stack([y_values[index] for index in indices]),
                    np.stack([sigma_values[index] for index in indices]), rows,
                ))
        self._vector: np.ndarray | None = None
        self._residual: np.ndarray | None = None
        self._jacobian: csr_matrix | None = None
        self.residual_calls = 0
        self.jacobian_calls = 0
        self.model_evaluations = 0
        self.residual_seconds = 0.0
        self.jacobian_seconds = 0.0

    def _evaluate(self, vector: np.ndarray) -> None:
        if self.cancel_check is not None:
            self.cancel_check()
        if self._vector is not None and np.array_equal(vector, self._vector):
            return
        count = self.choice.component_count
        boundary = self.record_count * self.local_size
        local = vector[:boundary].reshape(self.record_count, count, 2)
        shared = vector[boundary:].reshape(count, self.block_size - 2)
        residual = np.empty(self.sparsity.shape[0], dtype=float)
        data = np.empty((residual.size, self.local_size + self.shared_size), dtype=float) if self.analytic else None
        for indices, x, y, sigma, rows in self.batches:
            if self.cancel_check is not None:
                self.cancel_check()
            parameters = np.empty((indices.size, count, 1, self.block_size))
            parameters[:, :, 0, :2] = local[indices]
            parameters[:, :, 0, 2:] = shared
            if self.analytic:
                assert data is not None
                values, derivatives = _pseudo_voigt_value_and_jacobian(
                    x[None, None, :], parameters, family=self.choice.family,
                )
                prediction = values.sum(axis=1)
                weighted = derivatives.swapaxes(1, 2) / sigma[:, :, None, None]
                data[rows, :self.local_size] = weighted[..., :2].reshape(indices.size, x.size, self.local_size)
                data[rows, self.local_size:] = weighted[..., 2:].reshape(indices.size, x.size, self.shared_size)
            else:
                prediction = np.stack([
                    composite_pseudo_voigt(x, row.reshape(-1), family=self.choice.family, component_count=count)
                    for row in parameters[:, :, 0, :]
                ])
            residual[rows] = (prediction - y) / sigma
            if self.background_bases:
                for batch_index, record_index in enumerate(indices):
                    basis = self.background_bases[record_index]
                    record_rows = rows[batch_index]
                    residual[record_rows] = project_residual(basis, residual[record_rows])
                    if data is not None:
                        data[record_rows] = project_jacobian(basis, data[record_rows])
        self._vector = np.asarray(vector, dtype=float).copy()
        self._residual = residual
        self._jacobian = (
            csr_matrix((data.ravel(), self.sparsity.indices, self.sparsity.indptr), shape=self.sparsity.shape)
            if data is not None else None
        )
        self.model_evaluations += 1

    def residuals(self, vector: np.ndarray) -> np.ndarray:
        started = perf_counter()
        self.residual_calls += 1
        self._evaluate(vector)
        self.residual_seconds += perf_counter() - started
        assert self._residual is not None
        return self._residual

    def jacobian(self, vector: np.ndarray) -> csr_matrix:
        started = perf_counter()
        self.jacobian_calls += 1
        self._evaluate(vector)
        self.jacobian_seconds += perf_counter() - started
        assert self._jacobian is not None
        return self._jacobian


def _validated_covariance_matrix(covariance: np.ndarray) -> np.ndarray | None:
    value = np.asarray(covariance, dtype=float)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not np.all(np.isfinite(value)):
        return None
    value = (value + value.T) / 2.0
    if np.any(np.diag(value) < 0.0):
        return None
    eigenvalues = np.linalg.eigvalsh(value)
    tolerance = -1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.any(eigenvalues < tolerance):
        return None
    return value


def _validated_covariance_from_normal(
    normal: np.ndarray,
    *,
    conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> tuple[np.ndarray | None, float]:
    value = np.asarray(normal, dtype=float)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not np.all(np.isfinite(value)):
        return None, float("inf")
    try:
        if conditioning == "column_scaled":
            diagonal = np.diag(value)
            if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
                return None, float("inf")
            scale = 1.0 / np.sqrt(diagonal)
            scaled = scale[:, None] * value * scale[None, :]
            condition = float(np.linalg.cond(scaled))
            if (
                np.linalg.matrix_rank(scaled) != scaled.shape[0]
                or not np.isfinite(condition)
                or condition > 1e12
            ):
                return None, condition
            covariance = scale[:, None] * np.linalg.pinv(scaled) * scale[None, :]
            return _validated_covariance_matrix(covariance), condition
        condition = float(np.linalg.cond(value))
        if (
            np.linalg.matrix_rank(value) != value.shape[0]
            or not np.isfinite(condition)
            or condition > 1e12
        ):
            return None, condition
        return _validated_covariance_matrix(np.linalg.pinv(value)), condition
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None, float("inf")


@dataclass(frozen=True, slots=True)
class _VoltageCovariance:
    records: tuple[np.ndarray, ...]
    centers: np.ndarray | None
    method: str | None
    condition: float
    normal_rank: int | None


def _global_voltage_covariance(
    jacobian: np.ndarray | csr_matrix,
    residual_sizes: tuple[int, ...],
    *,
    local_size: int,
    shared_size: int,
    component_count: int,
    dense_parameter_limit: int = GLOBAL_VOLTAGE_DENSE_COVARIANCE_PARAMETER_LIMIT,
    conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> _VoltageCovariance:
    record_count = len(residual_sizes)
    local_count = record_count * local_size
    total_count = local_count + shared_size
    result_size = local_size + shared_size
    nan_records = tuple(np.full((result_size, result_size), np.nan) for _ in residual_sizes)
    if jacobian.shape != (sum(residual_sizes), total_count):
        return _VoltageCovariance(nan_records, None, None, float("inf"), None)
    method = "dense" if total_count <= dense_parameter_limit else "schur"
    condition = float("inf")
    rank = 0
    component_size = shared_size // component_count
    source = np.asarray([
        index for component in range(component_count)
        for index in (component * 2, component * 2 + 1,
                      *range(local_size + component * component_size,
                             local_size + (component + 1) * component_size))
    ], dtype=int)
    center_source = np.arange(1, local_size, 2)
    try:
        if method == "dense":
            normal = jacobian.T @ jacobian
            normal = normal.toarray() if issparse(normal) else np.asarray(normal, dtype=float)
            if not np.all(np.isfinite(normal)):
                return _VoltageCovariance(nan_records, None, method, condition, rank)
            rank_normal = normal
            if conditioning == "column_scaled":
                diagonal = np.diag(normal)
                if np.any(diagonal <= 0.0):
                    return _VoltageCovariance(nan_records, None, method, condition, rank)
                scale = 1.0 / np.sqrt(diagonal)
                rank_normal = scale[:, None] * normal * scale[None, :]
            rank = int(np.linalg.matrix_rank(rank_normal))
            covariance, condition = _validated_covariance_from_normal(
                normal, conditioning=conditioning,
            )
            if covariance is None:
                return _VoltageCovariance(nan_records, None, method, condition, rank)
            records = []
            for offset in range(record_count):
                joined_source = np.concatenate((
                    np.arange(offset * local_size, (offset + 1) * local_size),
                    np.arange(local_count, total_count),
                ))[source]
                records.append(covariance[np.ix_(joined_source, joined_source)])
            center_indices = np.concatenate([
                offset * local_size + center_source for offset in range(record_count)
            ])
            centers = covariance[np.ix_(center_indices, center_indices)]
        else:
            global_scale = np.ones(total_count, dtype=float)
            if conditioning == "column_scaled":
                if issparse(jacobian):
                    col_sq = np.asarray(csr_matrix(jacobian).power(2).sum(axis=0)).ravel()
                else:
                    col_sq = np.sum(np.asarray(jacobian, dtype=float) ** 2, axis=0)
                if (
                    col_sq.shape != (total_count,)
                    or not np.all(np.isfinite(col_sq))
                    or np.any(col_sq <= 0.0)
                ):
                    return _VoltageCovariance(nan_records, None, method, float("inf"), None)
                global_scale = 1.0 / np.sqrt(col_sq)
            shared_scale = global_scale[local_count:]
            local_inverses = []
            local_transfers = []
            schur = np.zeros((shared_size, shared_size), dtype=float)
            conditions = []
            row_offset = 0
            for offset, size in enumerate(residual_sizes):
                start = offset * local_size
                local = jacobian[row_offset:row_offset + size, start:start + local_size]
                shared = jacobian[row_offset:row_offset + size, local_count:]
                local = local.toarray() if issparse(local) else np.asarray(local, dtype=float)
                shared = shared.toarray() if issparse(shared) else np.asarray(shared, dtype=float)
                if not np.all(np.isfinite(local)) or not np.all(np.isfinite(shared)):
                    return _VoltageCovariance(nan_records, None, method, float("inf"), None)
                local_scale = global_scale[start:start + local_size]
                if conditioning == "column_scaled":
                    local = local * local_scale[None, :]
                    shared = shared * shared_scale[None, :]
                normal = local.T @ local
                local_rank = int(np.linalg.matrix_rank(normal))
                rank += local_rank
                condition = float(np.linalg.cond(normal))
                if local_rank != local_size or not np.isfinite(condition) or condition > 1e12:
                    return _VoltageCovariance(nan_records, None, method, condition, None)
                inverse = np.linalg.inv(normal)
                cross = local.T @ shared
                transfer = inverse @ cross
                schur += shared.T @ shared - cross.T @ transfer
                if conditioning == "column_scaled":
                    inverse = local_scale[:, None] * inverse * local_scale[None, :]
                    transfer = local_scale[:, None] * transfer * (1.0 / shared_scale)[None, :]
                local_inverses.append(inverse)
                local_transfers.append(transfer)
                conditions.append(condition)
                row_offset += size
            schur = (schur + schur.T) / 2.0
            schur_norm_scale = np.ones(shared_size, dtype=float)
            if conditioning == "column_scaled":
                diagonal = np.diag(schur)
                if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
                    return _VoltageCovariance(nan_records, None, method, float("inf"), rank)
                schur_norm_scale = 1.0 / np.sqrt(diagonal)
                schur = schur_norm_scale[:, None] * schur * schur_norm_scale[None, :]
            schur_rank = int(np.linalg.matrix_rank(schur))
            rank += schur_rank
            condition = float(np.linalg.cond(schur))
            if schur_rank != shared_size or not np.isfinite(condition) or condition > 1e12:
                return _VoltageCovariance(nan_records, None, method, condition, rank)
            shared_inverse = np.linalg.inv(schur)
            if conditioning == "column_scaled":
                shared_inverse = (
                    schur_norm_scale[:, None] * shared_inverse * schur_norm_scale[None, :]
                )
                shared_inverse = shared_scale[:, None] * shared_inverse * shared_scale[None, :]
            shared_covariance = _validated_covariance_matrix(shared_inverse)
            if shared_covariance is None:
                return _VoltageCovariance(nan_records, None, method, condition, rank)
            condition = max(conditions + [condition])
            records = []
            for inverse, transfer in zip(local_inverses, local_transfers, strict=True):
                cross = -transfer @ shared_covariance
                local_covariance = inverse + transfer @ shared_covariance @ transfer.T
                joined = _validated_covariance_matrix(np.block([
                    [local_covariance, cross], [cross.T, shared_covariance],
                ]))
                if joined is None:
                    return _VoltageCovariance(nan_records, None, method, condition, rank)
                records.append(joined[np.ix_(source, source)])
            center_transfer = np.concatenate([transfer[center_source] for transfer in local_transfers])
            centers = center_transfer @ shared_covariance @ center_transfer.T
            for offset, inverse in enumerate(local_inverses):
                target = slice(offset * component_count, (offset + 1) * component_count)
                centers[target, target] += inverse[np.ix_(center_source, center_source)]
        centers = _validated_covariance_matrix(centers)
        if centers is None:
            return _VoltageCovariance(nan_records, None, method, condition, rank)
        return _VoltageCovariance(tuple(records), centers, method, condition, rank)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return _VoltageCovariance(nan_records, None, method, float("inf"), rank)


def _global_voltage_record_covariances(
    jacobian: np.ndarray | csr_matrix,
    residual_sizes: tuple[int, ...],
    *,
    local_size: int,
    shared_size: int,
    component_count: int,
    conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> tuple[np.ndarray, ...]:
    return _global_voltage_covariance(
        jacobian, residual_sizes, local_size=local_size,
        shared_size=shared_size, component_count=component_count,
        conditioning=conditioning,
    ).records


def _global_voltage_center_covariance_values(
    jacobian: np.ndarray | csr_matrix,
    residual_sizes: tuple[int, ...],
    *,
    local_size: int,
    shared_size: int,
    component_count: int,
    dense_parameter_limit: int = GLOBAL_VOLTAGE_DENSE_COVARIANCE_PARAMETER_LIMIT,
    conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> tuple[np.ndarray | None, str | None, float]:
    result = _global_voltage_covariance(
        jacobian, residual_sizes, local_size=local_size,
        shared_size=shared_size, component_count=component_count,
        dense_parameter_limit=dense_parameter_limit,
        conditioning=conditioning,
    )
    return result.centers, result.method, result.condition


@dataclass(frozen=True, slots=True)
class RegionModelInput:
    record_ids: tuple[str, ...]
    filepaths: tuple[str, ...]
    x_values: tuple[np.ndarray, ...]
    corrected_y_values: tuple[np.ndarray, ...]
    fit_masks: tuple[np.ndarray, ...]
    sigma_values: tuple[np.ndarray, ...]
    baseline_values: tuple[np.ndarray, ...]
    selected_candidates: tuple[PeakCandidate, ...]
    baseline_provenance: FrozenJsonMap
    likelihood: str = "estimated_noise_gaussian"
    noise_model: str = DEFAULT_NOISE_MODEL
    ar1_rhos: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        count = len(self.record_ids)
        if self.noise_model not in NOISE_MODELS:
            raise ValueError(f"Unsupported noise model: {self.noise_model!r}.")
        if len(self.ar1_rhos) not in (0, count):
            raise ValueError(
                "RegionModelInput.ar1_rhos must be empty or match record_ids length."
            )
        normalized_rhos: list[float] = []
        for rho in self.ar1_rhos:
            if (
                isinstance(rho, bool)
                or not isinstance(rho, (int, float, np.floating, np.integer))
                or not np.isfinite(float(rho))
                or not (-1.0 < float(rho) < 1.0)
            ):
                raise ValueError(
                    "RegionModelInput.ar1_rhos entries must be finite values in (-1, 1)."
                )
            normalized_rhos.append(float(rho))
        object.__setattr__(self, "ar1_rhos", tuple(normalized_rhos))
        fields = (
            ("filepaths", self.filepaths),
            ("x_values", self.x_values),
            ("corrected_y_values", self.corrected_y_values),
            ("fit_masks", self.fit_masks),
            ("sigma_values", self.sigma_values),
            ("baseline_values", self.baseline_values),
        )
        for name, values in fields:
            if len(values) != count:
                raise ValueError(
                    f"RegionModelInput.{name} must contain one value per record."
                )
        for index in range(count):
            shape = np.asarray(self.x_values[index]).shape
            if len(shape) != 1:
                raise ValueError("RegionModelInput arrays must be one-dimensional.")
            for name, values in fields[2:]:
                if np.asarray(values[index]).shape != shape:
                    raise ValueError(
                        f"RegionModelInput.{name}[{index}] has an incompatible shape."
                    )


@dataclass(frozen=True, slots=True)
class AlternativeFitEvidence:
    choice: ModelChoice
    record_count: int
    n_points: int
    n_parameters: int
    neg2_log_likelihood: float
    chi2: float | None
    chi2_dof: int | None
    all_fits_complete: bool
    all_values_finite: bool
    component_heights: tuple[float, ...]
    component_noise_sigmas: tuple[float, ...]
    component_centers: tuple[float, ...]
    component_fwhm_cm1: tuple[float, ...]
    robust_noise_sigma: float
    covariance: np.ndarray | None
    converged_start_count: int
    center_spans_cm1: tuple[float, ...]
    fwhm_relative_spans: tuple[float, ...]
    residuals: tuple[ResidualDiagnostics, ...]
    selected_candidate_flags: tuple[str, ...]
    # Display names of the fit rows behind the flattened component arrays
    # (record file names or SPOT · voltage); empty when they cannot be aligned.
    row_labels: tuple[str, ...] = ()
    profile_scale_parameter: bool = False


@dataclass(slots=True)
class _ConvergedAttempt:
    parameters: np.ndarray
    covariance: np.ndarray | None
    prediction: np.ndarray
    neg2_log_likelihood: float
    fwhm_cm1: tuple[float, ...]
    budget_limited: bool = False


@dataclass(slots=True)
class _RecordFitDetails:
    result: FitResult
    attempts: tuple[_ConvergedAttempt, ...]
    robust_noise_sigma: float
    residual: ResidualDiagnostics | None
    center_spans_cm1: tuple[float, ...]
    fwhm_relative_spans: tuple[float, ...]


@dataclass(slots=True)
class _VoltageOptimizationState:
    round_number: int = 1
    rng: np.random.Generator | None = None
    attempts: dict[int, tuple[float, OptimizeResult]] = field(default_factory=dict)
    iterates: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    converged_solutions: list[tuple[float, np.ndarray]] = field(default_factory=list)
    audit_rounds: list[dict[str, object]] = field(default_factory=list)
    audit_start_ids: dict[int, str] = field(default_factory=dict)
    audit_seen_slots: set[int] = field(default_factory=set)
    audit_rng_seed: int | None = None
    iteration_traces: list[OptimizerIterationTrace] = field(default_factory=list)


class _IterationRecorder:
    """Collect SciPy's own per-iteration callbacks for one ``least_squares`` call.

    The callback only reads the intermediate result and never raises, so the
    solver path, evaluation order and fitted values are unchanged.
    """

    def __init__(self) -> None:
        self._started = perf_counter()
        self.iterations: list[int] = []
        self.objectives: list[float] = []
        self.elapsed: list[float] = []

    def __call__(self, intermediate_result: OptimizeResult) -> None:
        elapsed = perf_counter() - self._started
        cost = getattr(intermediate_result, "cost", None)
        iteration = getattr(intermediate_result, "nit", None)
        if (
            isinstance(cost, (int, float, np.integer, np.floating))
            and np.isfinite(float(cost))
            and isinstance(iteration, (int, np.integer))
            and not isinstance(iteration, bool)
        ):
            self.iterations.append(int(iteration))
            self.objectives.append(2.0 * float(cost))
            self.elapsed.append(float(elapsed))

    def trace(
        self,
        *,
        region_id: str,
        matrix_id: str,
        round_number: int,
        attempt_index: int,
        phase: str,
        objective_context: str,
    ) -> OptimizerIterationTrace:
        return OptimizerIterationTrace(
            region_id=region_id,
            matrix_id=matrix_id,
            round_number=round_number,
            attempt_index=attempt_index,
            phase=phase,
            objective_context=objective_context,
            iterations=tuple(self.iterations),
            objectives=tuple(self.objectives),
            elapsed_seconds=tuple(self.elapsed),
        )


def _audit_parameters(
    values: object | None,
    *,
    reason: str | None = None,
) -> dict[str, object]:
    """Return a finite, copy-owned parameter snapshot for producer evidence."""
    if values is None:
        return {
            "values": None,
            "availability": "unavailable",
            "reason": reason or "parameters_not_reported",
        }
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        return {
            "values": None,
            "availability": "unavailable",
            "reason": reason or "nonfinite_parameters",
        }
    return {
        "values": [float(value) for value in array.tolist()],
        "availability": "available",
        "reason": None,
    }


def _audit_optional_int(
    value: object,
    *,
    missing_reason: str,
) -> tuple[int | None, str | None]:
    if value is None:
        return None, missing_reason
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None, "invalid_solver_metadata"
    return int(value), None


def _audit_solver_outcome(
    value: object | None,
    *,
    phase: str,
    objective_context: str,
    max_nfev: int,
    executed: bool,
    reuse: bool = False,
    exception: BaseException | None = None,
    nonfinite_reason: str | None = None,
) -> dict[str, object]:
    """Capture only metadata actually returned by one solver boundary."""
    if exception is not None:
        return {
            "phase": phase,
            "objective_kind": "weighted_residual_sse",
            "objective_context": objective_context,
            "executed": executed,
            "reused": reuse,
            "max_nfev": int(max_nfev),
            "status": None,
            "status_reason": "solver_exception",
            "message": None,
            "message_reason": "solver_exception",
            "nfev": None,
            "nfev_reason": "solver_exception",
            "cost": None,
            "failure_reason": "solver_exception",
            "exception": {
                "type": type(exception).__name__,
                "message": " ".join(str(exception).split())[:240],
            },
            "nonfinite_reason": None,
        }
    if not executed:
        return {
            "phase": phase,
            "objective_kind": "weighted_residual_sse",
            "objective_context": objective_context,
            "executed": False,
            "reused": reuse,
            "max_nfev": int(max_nfev),
            "status": (
                int(getattr(value, "status"))
                if value is not None
                and isinstance(getattr(value, "status", None), (int, np.integer))
                and not isinstance(getattr(value, "status", None), bool)
                else None
            ),
            "status_reason": None if value is not None and hasattr(value, "status") else "reused_warm_result",
            "message": (
                str(getattr(value, "message"))
                if value is not None and getattr(value, "message", None) is not None
                else None
            ),
            "message_reason": None if value is not None and hasattr(value, "message") else "reused_warm_result",
            "nfev": None,
            "nfev_reason": "reused_warm_result",
            "cost": (
                float(getattr(value, "cost"))
                if value is not None
                and isinstance(getattr(value, "cost", None), (int, float, np.integer, np.floating))
                and np.isfinite(float(getattr(value, "cost")))
                else None
            ),
            "failure_reason": None,
            "exception": None,
            "nonfinite_reason": None,
        }
    status, status_reason = _audit_optional_int(
        getattr(value, "status", None) if value is not None else None,
        missing_reason="solver_status_unavailable",
    )
    nfev, nfev_reason = _audit_optional_int(
        getattr(value, "nfev", None) if value is not None else None,
        missing_reason="solver_nfev_unavailable",
    )
    message = getattr(value, "message", None) if value is not None else None
    if message is not None and not isinstance(message, str):
        message = str(message)
    cost_value = getattr(value, "cost", None) if value is not None else None
    cost = (
        float(cost_value)
        if isinstance(cost_value, (int, float, np.integer, np.floating))
        and np.isfinite(float(cost_value))
        else None
    )
    return {
        "phase": phase,
        "objective_kind": "weighted_residual_sse",
        "objective_context": objective_context,
        "executed": True,
        "reused": reuse,
        "max_nfev": int(max_nfev),
        "status": status,
        "status_reason": status_reason,
        "message": message,
        "message_reason": None if message is not None else "solver_message_unavailable",
        "nfev": nfev,
        "nfev_reason": nfev_reason,
        "cost": cost,
        "failure_reason": nonfinite_reason,
        "exception": None,
        "nonfinite_reason": nonfinite_reason,
    }


def _voltage_audit_payload(
    *,
    matrix_id: str,
    region_id: str,
    choice: ModelChoice,
    fit_attempts: int,
    fit_maxfev: int,
    random_seed: int | None,
    rounds: list[dict[str, object]],
    execution: str = "executed",
    nonexecution_reason: str | None = None,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    dense_exact_applied: bool = True,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    residual_background: str = DEFAULT_RESIDUAL_BACKGROUND,
) -> dict[str, object]:
    """Build a JSON-safe matrix audit without introducing solver work."""
    payload = {
        "schema": "sers-a-optimization-audit/v1" if policy == LEGACY_FIT_POLICY else "sers-a-optimization-audit/v2",
        "scope": "matrix",
        "matrix_id": matrix_id,
        "region_id": region_id,
        "choice_id": f"{choice.family}_{choice.component_count}",
        "execution": execution,
        "nonexecution_reason": nonexecution_reason,
        "fit_attempts": int(fit_attempts),
        "fit_maxfev": int(fit_maxfev),
        "rng": {
            "kind": "collective_unit_stream",
            "seed": random_seed,
            "seed_reason": None if random_seed is not None else "solver_not_started",
            "schedule": "round_then_attempt_slot",
        },
        "rounds": deepcopy(rounds),
    }
    if voltage_solver != DEFAULT_VOLTAGE_SOLVER:
        payload["voltage_solver"] = {
            "requested": voltage_solver,
            "applied": "dense_exact" if dense_exact_applied else "lsmr_fallback",
            "reason": None if dense_exact_applied else "size_cutoff",
        }
    if covariance_conditioning != DEFAULT_COVARIANCE_CONDITIONING:
        payload["covariance_conditioning"] = covariance_conditioning
    if choice.family in FWHM_MODEL_FAMILIES:
        payload["width_parametrization"] = "fwhm"
    elif width_parametrization != DEFAULT_WIDTH_PARAMETRIZATION:
        payload["width_parametrization"] = width_parametrization
    if residual_background != DEFAULT_RESIDUAL_BACKGROUND:
        payload["residual_background"] = residual_background
    return payload


def estimated_noise_information_criteria(
    y: np.ndarray,
    prediction: np.ndarray,
    sigma: np.ndarray,
    n_parameters: int,
) -> tuple[float, float, float, float]:
    observed = np.asarray(y, dtype=float)
    fitted = np.asarray(prediction, dtype=float)
    uncertainties = np.asarray(sigma, dtype=float)
    if (
        observed.shape != fitted.shape
        or observed.shape != uncertainties.shape
        or observed.ndim != 1
        or observed.size == 0
    ):
        raise ValueError("Estimated-noise likelihood arrays must be non-empty and equal-shaped.")
    if (
        not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(fitted))
        or not np.all(np.isfinite(uncertainties))
        or np.any(uncertainties <= 0.0)
    ):
        raise ValueError("Estimated-noise likelihood requires finite values and positive sigma.")
    if (
        isinstance(n_parameters, bool)
        or not isinstance(n_parameters, (int, np.integer))
        or n_parameters < 0
    ):
        raise ValueError("n_parameters must be a non-negative integer.")

    n_points = int(observed.size)
    k = int(n_parameters)
    standardized = (observed - fitted) / uncertainties
    neg2_log_likelihood = float(
        np.sum(
            np.log(2.0 * np.pi) + 2.0 * np.log(uncertainties)
            + standardized**2
        )
    )
    aic = float(neg2_log_likelihood + 2.0 * k)
    if n_points <= k + 1:
        aicc = float("inf")
    else:
        aicc = float(aic + (2.0 * k * (k + 1)) / (n_points - k - 1))
    bic = float(neg2_log_likelihood + k * np.log(n_points))
    return neg2_log_likelihood, aic, aicc, bic


def profile_ar1_information_criteria(
    observed: np.ndarray | Sequence[np.ndarray],
    prediction: np.ndarray | Sequence[np.ndarray],
    sigma: np.ndarray | Sequence[np.ndarray],
    n_parameters: int,
    rhos: float | Sequence[float] = 0.0,
) -> tuple[float, float, float, float]:
    """Compute profiled Gaussian AR(1) negative 2*log-likelihood, AIC, AICc, BIC.

    Profiles out one global residual scale multiplier across chunks (``k + 1``
    effective parameters) while whitening contiguous samples within each record
    chunk using exact Gaussian AR(1) covariance (clipped ``|rho| <= 0.95``).
    Scaling every ``sigma`` by a common positive constant leaves the criteria invariant.
    """
    if (
        isinstance(n_parameters, bool)
        or not isinstance(n_parameters, (int, np.integer))
        or n_parameters < 0
    ):
        raise ValueError("n_parameters must be a non-negative integer.")

    if isinstance(observed, np.ndarray):
        obs_chunks: tuple[np.ndarray, ...] = (np.asarray(observed, dtype=float),)
        pred_chunks: tuple[np.ndarray, ...] = (np.asarray(prediction, dtype=float),)
        sig_chunks: tuple[np.ndarray, ...] = (np.asarray(sigma, dtype=float),)
    else:
        obs_chunks = tuple(np.asarray(item, dtype=float) for item in observed)
        pred_chunks = tuple(np.asarray(item, dtype=float) for item in prediction)
        sig_chunks = tuple(np.asarray(item, dtype=float) for item in sigma)

    if (
        not obs_chunks
        or len(obs_chunks) != len(pred_chunks)
        or len(obs_chunks) != len(sig_chunks)
    ):
        raise ValueError("Profile AR(1) likelihood requires non-empty equal-count arrays.")

    if isinstance(rhos, (int, float, np.floating, np.integer)) and not isinstance(rhos, bool):
        rho_values = (float(rhos),) * len(obs_chunks)
    else:
        rho_seq = tuple(rhos)  # type: ignore[arg-type]
        if len(rho_seq) != len(obs_chunks):
            raise ValueError("Profile AR(1) likelihood requires one rho per chunk or a scalar.")
        rho_values = tuple(float(item) for item in rho_seq)

    total_n = 0
    q_terms: list[float] = []
    logdet_terms: list[float] = []
    logsigma_terms: list[float] = []
    for obs_chunk, pred_chunk, sig_chunk, rho_raw in zip(
        obs_chunks, pred_chunks, sig_chunks, rho_values, strict=True
    ):
        if (
            obs_chunk.shape != pred_chunk.shape
            or obs_chunk.shape != sig_chunk.shape
            or obs_chunk.ndim != 1
            or obs_chunk.size == 0
        ):
            raise ValueError("Profile AR(1) arrays must be non-empty 1D equal-shaped arrays.")
        if (
            not np.all(np.isfinite(obs_chunk))
            or not np.all(np.isfinite(pred_chunk))
            or not np.all(np.isfinite(sig_chunk))
            or np.any(sig_chunk <= 0.0)
            or not np.isfinite(rho_raw)
        ):
            raise ValueError("Profile AR(1) likelihood requires finite values and positive sigma.")
        rho_clipped = float(np.clip(rho_raw, -0.95, 0.95))
        standardized = (obs_chunk - pred_chunk) / sig_chunk
        n_chunk = int(standardized.size)
        total_n += n_chunk
        if n_chunk > 1:
            one_minus_rho2 = 1.0 - rho_clipped * rho_clipped
            whitened = standardized[1:] - rho_clipped * standardized[:-1]
            q_chunk = float(standardized[0] ** 2 + np.sum(whitened ** 2) / one_minus_rho2)
            logdet_chunk = float((n_chunk - 1) * np.log(one_minus_rho2))
        else:
            q_chunk = float(standardized[0] ** 2)
            logdet_chunk = 0.0
        q_terms.append(q_chunk)
        logdet_terms.append(logdet_chunk)
        logsigma_terms.append(float(2.0 * np.sum(np.log(sig_chunk))))

    q_total = _order_free_sum(q_terms)
    s2 = max(q_total / total_n, float(np.finfo(np.float64).eps))
    k_eff = int(n_parameters) + 1
    neg2_log_likelihood = float(
        total_n * np.log(2.0 * np.pi)
        + _order_free_sum(logsigma_terms)
        + _order_free_sum(logdet_terms)
        + total_n * np.log(s2)
        + total_n
    )
    aic = float(neg2_log_likelihood + 2.0 * k_eff)
    if total_n <= k_eff + 1:
        aicc = float("inf")
    else:
        aicc = float(aic + (2.0 * k_eff * (k_eff + 1)) / (total_n - k_eff - 1))
    bic = float(neg2_log_likelihood + k_eff * np.log(total_n))
    return neg2_log_likelihood, aic, aicc, bic


def assert_comparable_region_inputs(
    reference: RegionModelInput,
    alternative: RegionModelInput,
) -> None:
    scalar_fields = (
        "record_ids",
        "filepaths",
        "selected_candidates",
        "baseline_provenance",
        "likelihood",
        "noise_model",
        "ar1_rhos",
    )
    for name in scalar_fields:
        if getattr(reference, name) != getattr(alternative, name):
            raise ValueError(
                f"Region model inputs are not comparable: {name} differs."
            )

    array_fields = (
        "x_values",
        "corrected_y_values",
        "fit_masks",
        "sigma_values",
        "baseline_values",
    )
    for name in array_fields:
        left = getattr(reference, name)
        right = getattr(alternative, name)
        if len(left) != len(right) or any(
            not np.array_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        ):
            raise ValueError(
                f"Region model inputs are not comparable: {name} differs."
            )


def standardized_residual_diagnostics(
    y: np.ndarray,
    prediction: np.ndarray,
    sigma: np.ndarray,
    *,
    unresolved_peak_count: int = 0,
) -> ResidualDiagnostics:
    observed = np.asarray(y, dtype=float)
    fitted = np.asarray(prediction, dtype=float)
    uncertainties = np.asarray(sigma, dtype=float)
    if (
        observed.shape != fitted.shape
        or observed.shape != uncertainties.shape
        or observed.ndim != 1
        or observed.size == 0
        or not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(fitted))
        or not np.all(np.isfinite(uncertainties))
        or np.any(uncertainties <= 0.0)
    ):
        raise ValueError("Residual diagnostics require finite equal-shaped arrays.")

    standardized = (observed - fitted) / uncertainties
    mean = float(np.mean(standardized))
    std = float(np.std(standardized))
    maximum = float(np.max(np.abs(standardized)))
    lag1: float | None = None
    if standardized.size > 1:
        centered = standardized - mean
        denominator = float(np.sum(centered**2))
        if denominator > 0.0:
            lag1_value = float(
                np.sum(centered[:-1] * centered[1:]) / denominator
            )
            if np.isfinite(lag1_value):
                lag1 = lag1_value

    flags: list[str] = []
    if abs(mean) > _RESIDUAL_MEAN_LIMIT:
        flags.append("residual_mean")
    if std < _RESIDUAL_STD_RANGE[0] or std > _RESIDUAL_STD_RANGE[1]:
        flags.append("residual_std")
    if lag1 is not None and abs(lag1) > _RESIDUAL_LAG1_LIMIT:
        flags.append("residual_lag1_autocorrelation")
    if maximum > _RESIDUAL_MAX_ABS_LIMIT:
        flags.append("residual_max_abs")
    return ResidualDiagnostics(
        mean_standardized=mean,
        std_standardized=std,
        lag1_autocorrelation=lag1,
        max_abs_standardized=maximum,
        unresolved_peak_count=int(unresolved_peak_count),
        flags=tuple(flags),
    )


_RESIDUAL_MEAN_LIMIT = 0.25
_RESIDUAL_STD_RANGE = (0.5, 2.0)
_RESIDUAL_LAG1_LIMIT = 0.30
_RESIDUAL_MAX_ABS_LIMIT = 6.0
_COVARIANCE_CONDITION_LIMIT = 1e12
_FWHM_RELATIVE_SPAN_LIMIT = 0.25


def _measured(
    code: str,
    subject: str,
    quantity: str,
    observed: float,
    lower: float | None = None,
    upper: float | None = None,
) -> WarningEvidence:
    """Evidence for one warning; a non-finite observation is recorded as not computed."""
    value = float(observed)
    if not np.isfinite(value):
        return WarningEvidence(code, subject, quantity, None, lower, upper, "not_computed")
    return WarningEvidence(code, subject, quantity, value, lower, upper)


def _residual_warning_evidence(
    residuals: tuple[ResidualDiagnostics, ...],
    row_labels: tuple[str, ...],
) -> tuple[WarningEvidence, ...]:
    """The value behind each residual flag, one entry per flagged fit row."""
    aligned = len(row_labels) == len(residuals)
    items: list[WarningEvidence] = []
    for index, residual in enumerate(residuals):
        subject = row_labels[index] if aligned else f"residual row {index + 1}"
        for flag in residual.flags:
            if flag == "residual_mean":
                items.append(_measured(
                    flag, subject, "mean_standardized_residual", residual.mean_standardized,
                    -_RESIDUAL_MEAN_LIMIT, _RESIDUAL_MEAN_LIMIT,
                ))
            elif flag == "residual_std":
                items.append(_measured(
                    flag, subject, "std_standardized_residual", residual.std_standardized,
                    *_RESIDUAL_STD_RANGE,
                ))
                if (
                    residual.lag1_autocorrelation is not None
                    and np.isfinite(residual.lag1_autocorrelation)
                ):
                    items.append(_measured(
                        flag,
                        subject,
                        "lag1_adjusted_residual_std",
                        residual.std_standardized
                        * sqrt(max(0.0, 1.0 - residual.lag1_autocorrelation)),
                        *_RESIDUAL_STD_RANGE,
                    ))
            elif flag == "residual_lag1_autocorrelation" and residual.lag1_autocorrelation is not None:
                items.append(_measured(
                    flag, subject, "lag1_autocorrelation", residual.lag1_autocorrelation,
                    -_RESIDUAL_LAG1_LIMIT, _RESIDUAL_LAG1_LIMIT,
                ))
            elif flag == "residual_max_abs":
                items.append(_measured(
                    flag, subject, "max_abs_standardized_residual",
                    residual.max_abs_standardized, None, _RESIDUAL_MAX_ABS_LIMIT,
                ))
    return tuple(items)


def _active_bound_warning_evidence(
    active_bounds: tuple[Mapping[str, object], ...],
    spot_label: str,
) -> tuple[WarningEvidence, ...]:
    """Name, value and reached bound of each non-eta parameter at its limit."""
    items: list[WarningEvidence] = []
    for bound in active_bounds:
        name = str(bound.get("parameter_name", ""))
        if name.endswith(".eta"):
            continue
        side = bound.get("side")
        limit = float(bound.get("bound", float("nan")))  # type: ignore[arg-type]
        items.append(_measured(
            "active_parameter_bound",
            f"{spot_label} · {name or 'parameter'}",
            "parameter_value",
            float(bound.get("value", float("nan"))),  # type: ignore[arg-type]
            limit if side == "lower" and np.isfinite(limit) else None,
            limit if side == "upper" and np.isfinite(limit) else None,
        ))
    return tuple(items)


def _information_criteria_from_evidence(
    evidence: AlternativeFitEvidence,
) -> tuple[float | None, float | None, float | None, float | None]:
    if not np.isfinite(evidence.neg2_log_likelihood) or evidence.n_points <= 0:
        return None, None, None, None
    neg2_log_likelihood = float(evidence.neg2_log_likelihood)
    k = int(evidence.n_parameters) + (1 if evidence.profile_scale_parameter else 0)
    n = int(evidence.n_points)
    aic = float(neg2_log_likelihood + 2.0 * k)
    aicc = (
        float("inf")
        if n <= k + 1
        else float(aic + (2.0 * k * (k + 1)) / (n - k - 1))
    )
    bic = float(neg2_log_likelihood + k * np.log(n))
    return neg2_log_likelihood, aic, aicc, bic


def assess_model_eligibility(
    evidence: AlternativeFitEvidence,
    region: SelectedRegion,
    profile: AcquisitionProfile,
    *,
    policy: str = STAGED_FIT_POLICY,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> ModelAssessment:
    if covariance_conditioning not in COVARIANCE_CONDITIONINGS:
        raise ValueError(
            f"Unsupported covariance conditioning: {covariance_conditioning!r}."
        )
    reasons: list[str] = []
    details: list[WarningEvidence] = []
    count = max(1, evidence.choice.component_count)

    def reject(reason: str, *items: WarningEvidence) -> None:
        if reason not in reasons:
            reasons.append(reason)
        details.extend(items)

    def row_label(row: int) -> str:
        if row < len(evidence.row_labels):
            return evidence.row_labels[row]
        return f"row {row + 1}"

    def component_subject(index: int) -> str:
        return f"{row_label(index // count)} · component {index % count + 1}"

    neg2_log_likelihood, aic, aicc, bic = _information_criteria_from_evidence(
        evidence
    )
    chi2_value = evidence.chi2
    chi2_dof = evidence.chi2_dof
    reduced_chi2: float | None = None
    chi2_p_value: float | None = None
    if (
        chi2_value is None
        or chi2_dof is None
        or not np.isfinite(chi2_value)
        or chi2_value < 0.0
        or chi2_dof <= 0
    ):
        chi2_value = None
        chi2_dof = None
        reject("chi_square_undefined")
    else:
        chi2_value = float(chi2_value)
        chi2_dof = int(chi2_dof)
        reduced_chi2 = float(chi2_value / chi2_dof)
        # Sigma is estimated from the same preprocessed ROI. Reduced chi-square
        # remains useful as a descriptive lack-of-fit diagnostic, but its
        # calibrated survival probability would overstate the evidence.
        chi2_p_value = None
    k_ic = int(evidence.n_parameters) + (1 if evidence.profile_scale_parameter else 0)
    if evidence.n_points <= k_ic + 1:
        reject("aicc_undefined")
    if not evidence.all_fits_complete or not evidence.all_values_finite:
        reject("multi_start_no_common_basin")

    if len(evidence.component_noise_sigmas) != len(evidence.component_heights):
        reject("component_noise_alignment_invalid")
    prominence_threshold = (
        profile.discovery.minimum_prominence_noise_ratio
        * _ELIGIBILITY_PROMINENCE_RATIO_FACTOR
    )
    for index, (height, noise) in enumerate(zip(
        evidence.component_heights,
        evidence.component_noise_sigmas,
    )):
        subject = component_subject(index)
        if not np.isfinite(height) or height <= 0.0:
            reject("nonpositive_height", _measured(
                "nonpositive_height", subject, "height", height, 0.0,
            ))
        elif not np.isfinite(noise) or noise <= 0.0:
            reject("component_noise_invalid", _measured(
                "component_noise_invalid", subject, "noise_sigma", noise, 0.0,
            ))
        elif height / noise < prominence_threshold:
            reject("below_minimum_prominence", _measured(
                "below_minimum_prominence", subject, "height_to_noise",
                height / noise, prominence_threshold,
            ))

    lower_bound, upper_bound = region.bounds_cm1
    lower_epsilon = 1e-6 * max(1.0, abs(lower_bound))
    upper_epsilon = 1e-6 * max(1.0, abs(upper_bound))
    for index, center in enumerate(evidence.component_centers):
        if (
            not np.isfinite(center)
            or center <= lower_bound + lower_epsilon
            or center >= upper_bound - upper_epsilon
        ):
            reject("center_at_or_outside_bound", _measured(
                "center_at_or_outside_bound", component_subject(index), "center_cm1",
                center, lower_bound, upper_bound,
            ))

    minimum_width = profile.discovery.minimum_width_cm1
    maximum_width = profile.discovery.maximum_width_cm1
    for index, width in enumerate(evidence.component_fwhm_cm1):
        if (
            not np.isfinite(width)
            or width < minimum_width
            or (maximum_width is not None and width > maximum_width)
        ):
            reject("width_out_of_bounds", _measured(
                "width_out_of_bounds", component_subject(index), "fwhm_cm1",
                width, minimum_width, maximum_width,
            ))

    if count > 1:
        for offset in range(0, len(evidence.component_centers), count):
            centers = evidence.component_centers[offset : offset + count]
            if len(centers) != count:
                continue
            for index, (left, right) in enumerate(zip(centers, centers[1:])):
                threshold = _component_separation_threshold_cm1(
                    evidence.component_fwhm_cm1[offset + index],
                    evidence.component_fwhm_cm1[offset + index + 1],
                    profile.discovery.minimum_separation_cm1,
                )
                if right - left < threshold:
                    reject("insufficient_component_separation", _measured(
                        "insufficient_component_separation",
                        f"{row_label(offset // count)} · components {index + 1}–{index + 2}",
                        "center_gap_cm1", right - left,
                        threshold if np.isfinite(threshold) else None,
                    ))

    covariance_condition: float | None = None
    covariance = evidence.covariance
    if (
        covariance is None
        or covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or covariance.size == 0
        or not np.all(np.isfinite(covariance))
    ):
        reject("ill_conditioned_covariance", WarningEvidence(
            "ill_conditioned_covariance", "model", "covariance_condition", None,
            None, _COVARIANCE_CONDITION_LIMIT, "covariance_unavailable",
        ))
    else:
        raw_condition = float(np.linalg.cond(covariance))
        raw_rank = int(np.linalg.matrix_rank(covariance))
        diagonal = np.diag(covariance)
        scaled_condition = float("nan")
        scaled_rank = 0
        if np.all(np.isfinite(diagonal)) and np.all(diagonal > 0.0):
            scale = np.sqrt(diagonal)
            correlation = covariance / scale[:, None] / scale[None, :]
            if np.all(np.isfinite(correlation)):
                scaled_condition = float(np.linalg.cond(correlation))
                scaled_rank = int(np.linalg.matrix_rank(correlation))
        if covariance_conditioning == "column_scaled":
            covariance_condition = scaled_condition
            bad_covariance = (
                not np.isfinite(scaled_condition)
                or scaled_rank != covariance.shape[0]
                or scaled_condition > _COVARIANCE_CONDITION_LIMIT
            )
        else:
            covariance_condition = raw_condition
            bad_covariance = (
                not np.isfinite(raw_condition)
                or raw_rank != covariance.shape[0]
                or raw_condition > _COVARIANCE_CONDITION_LIMIT
            )
        if bad_covariance:
            reject("ill_conditioned_covariance", _measured(
                "ill_conditioned_covariance", "model", "covariance_condition",
                raw_condition, None, _COVARIANCE_CONDITION_LIMIT,
            ))
            details.append(_measured(
                "ill_conditioned_covariance", "model", "scaled_covariance_condition",
                scaled_condition, None, _COVARIANCE_CONDITION_LIMIT,
            ))

    if evidence.converged_start_count < 2:
        reject("multi_start_no_common_basin", _measured(
            "multi_start_no_common_basin", "model", "converged_start_count",
            evidence.converged_start_count, 2.0,
        ))
    center_span_limit = min(
        2.0,
        0.5 * profile.discovery.minimum_separation_cm1,
    )
    for index, span in enumerate(evidence.center_spans_cm1):
        if not np.isfinite(span) or span > center_span_limit:
            reject("multi_start_excess_center_spread", _measured(
                "multi_start_excess_center_spread", f"component {index + 1}",
                "center_span_cm1", span, None, center_span_limit,
            ))
    for index, span in enumerate(evidence.fwhm_relative_spans):
        if not np.isfinite(span) or span > _FWHM_RELATIVE_SPAN_LIMIT:
            reject("multi_start_excess_fwhm_spread", _measured(
                "multi_start_excess_fwhm_spread", f"component {index + 1}",
                "fwhm_relative_span", span, None, _FWHM_RELATIVE_SPAN_LIMIT,
            ))
    if "possible_saturation" in evidence.selected_candidate_flags:
        reject("possible_saturation")

    if neg2_log_likelihood is None or not np.isfinite(neg2_log_likelihood):
        neg2_log_likelihood = None
        reject("nonfinite_information_criterion")
    if aic is None or not np.isfinite(aic):
        aic = None
        reject("nonfinite_information_criterion")
    if aicc is None or not np.isfinite(aicc):
        aicc = None
        reject("aicc_undefined")
    if bic is None or not np.isfinite(bic):
        bic = None
        reject("nonfinite_information_criterion")
    if covariance_condition is not None and not np.isfinite(covariance_condition):
        covariance_condition = None
        reject("ill_conditioned_covariance")


    return ModelAssessment(
        choice=evidence.choice,
        record_count=evidence.record_count,
        n_points=evidence.n_points,
        n_parameters=evidence.n_parameters,
        neg2_log_likelihood=neg2_log_likelihood,
        aic=aic,
        aicc=aicc,
        bic=bic,
        chi2=chi2_value,
        chi2_dof=chi2_dof,
        reduced_chi2=reduced_chi2,
        chi2_p_value=chi2_p_value,
        covariance_condition=covariance_condition,
        eligible=(not reasons if policy == LEGACY_FIT_POLICY else evidence.all_values_finite),
        rejection_reasons=tuple(reasons) if policy == LEGACY_FIT_POLICY else (),
        residuals=evidence.residuals,
        fit_status=("fit_success" if evidence.all_values_finite else "fit_failed") if policy != LEGACY_FIT_POLICY else None,
        warning_codes=tuple(reasons) if policy != LEGACY_FIT_POLICY else (),
        warning_evidence=(
            tuple(details) + _residual_warning_evidence(evidence.residuals, evidence.row_labels)
            if policy != LEGACY_FIT_POLICY else ()
        ),
    )


_RECOMMENDATION_BLOCKER_CODES: Final = frozenset(
    {
        "ill_conditioned_covariance",
        "covariance_unavailable",
        "active_parameter_bound",
        "multi_start_no_common_basin",
        "multi_start_excess_center_spread",
        "multi_start_excess_fwhm_spread",
        "component_identity_ambiguous",
        "insufficient_component_separation",
        "nonpositive_height",
        "below_minimum_prominence",
        "center_at_or_outside_bound",
        "width_out_of_bounds",
        "matrix_fit_failed",
    }
)


def recommend_region_model(
    region_id: str,
    assessments: tuple[ModelAssessment, ...],
    *,
    baseline_sensitive: bool = False,
    component_identity_ambiguous: bool = False,
    near_crossing_warning: bool = False,
    warning_policy: Literal["ranked_winner", "all_eligible"] = "ranked_winner",
    policy: str = STAGED_FIT_POLICY,
) -> ComponentRecommendation:
    assessments = tuple(assessments)
    if policy == STAGED_FIT_POLICY:
        fitted = tuple(item for item in assessments if item.fit_status == "fit_success" or item.eligible)
        ranked = sorted(
            (item for item in fitted if item.aicc is not None and np.isfinite(item.aicc)),
            key=lambda item: (float(item.aicc), item.n_parameters, item.choice.family, item.choice.component_count),
        )
        if not ranked:
            return ComponentRecommendation(
                region_id, "review_required_no_finite_aicc" if fitted else "fit_failed",
                None, assessments,
                "유한한 AICc가 없습니다. 피팅된 모델을 직접 검토하세요." if fitted
                else "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
            )
        clean_ranked = tuple(
            item
            for item in ranked
            if not (set(item.warning_codes) & _RECOMMENDATION_BLOCKER_CODES)
        )
        warnings: list[str] = []
        if clean_ranked:
            candidate_pool = clean_ranked
            winner = clean_ranked[0]
            rationale = (
                "Minimum finite AICc among fitted models."
                if winner == ranked[0]
                else "Minimum finite AICc among fitted models without blocking warnings."
            )
        else:
            candidate_pool = tuple(ranked)
            winner = ranked[0]
            warnings.append("recommended_with_blocker_warnings")
            rationale = (
                "Minimum finite AICc among fitted models "
                "(all fitted alternatives carry blocking warnings)."
            )
        if len(candidate_pool) > 1 and float(candidate_pool[1].aicc) - float(winner.aicc) < 2.0:
            warnings.append("aicc_near_tie")
        bic_ranked = sorted(
            (item for item in candidate_pool if item.bic is not None and np.isfinite(item.bic)),
            key=lambda item: (float(item.bic), item.n_parameters, item.choice.family, item.choice.component_count),
        )
        if bic_ranked and bic_ranked[0].choice != winner.choice:
            warnings.append("bic_disagreement")
        if baseline_sensitive:
            warnings.append("baseline_sensitive")
        if component_identity_ambiguous:
            warnings.append("component_identity_ambiguous")
        if near_crossing_warning:
            warnings.append("near_crossing")
        warning_assessments = (winner,) if warning_policy == "ranked_winner" else fitted
        if any(item.chi2_p_value is not None and np.isfinite(item.chi2_p_value)
               and item.chi2_p_value < 0.05 for item in warning_assessments):
            warnings.append("chi_square_lack_of_fit")
        if any(residual.unresolved_peak_count for item in warning_assessments for residual in item.residuals):
            warnings.append("unresolved_residual_peak")
        if any(residual.flags for item in warning_assessments for residual in item.residuals):
            warnings.append("residual_flags")
        return ComponentRecommendation(
            region_id, "recommended", winner.choice, assessments,
            rationale, warning_codes=tuple(warnings),
        )
    if policy != LEGACY_FIT_POLICY:
        raise ValueError("Unknown staged fit policy.")
    eligible = tuple(item for item in assessments if item.eligible)
    if not eligible:
        return ComponentRecommendation(
            region_id=region_id,
            status="no_eligible_model",
            recommendation=None,
            assessments=assessments,
            rationale="No alternative passed all hard eligibility gates.",
        )

    ranking_status: str = "recommended"
    ranking_winner: ModelAssessment | None = None
    ranking_rationale: str
    if len(eligible) == 1:
        ranking_winner = eligible[0]
        ranking_rationale = "Exactly one alternative passed all eligibility gates."
    elif any(
        item.aicc is None
        or item.bic is None
        or not np.isfinite(float(item.aicc))
        or not np.isfinite(float(item.bic))
        for item in eligible
    ):
        ranking_status = "ambiguous"
        ranking_rationale = (
            "AICc/BIC model-selection evidence is unavailable for at least one "
            "eligible alternative."
        )
    else:
        ranked_aicc = sorted(
            eligible,
            key=lambda item: (
                float(item.aicc),
                item.n_parameters,
                item.choice.family,
                item.choice.component_count,
            ),
        )
        ranked_bic = sorted(
            eligible,
            key=lambda item: (
                float(item.bic),
                item.n_parameters,
                item.choice.family,
                item.choice.component_count,
            ),
        )
        ranking_winner = ranked_aicc[0]
        aicc_margin = float(ranked_aicc[1].aicc) - float(ranking_winner.aicc)
        bic_margin = float(ranked_bic[1].bic) - float(ranked_bic[0].bic)
        if ranked_bic[0].choice != ranking_winner.choice:
            ranking_status = "ambiguous"
            ranking_winner = None
            ranking_rationale = (
                "AICc and BIC select different eligible alternatives."
            )
        elif aicc_margin < 2.0 or bic_margin < 2.0:
            ranking_status = "ambiguous"
            ranking_rationale = (
                "The complexity-aware evidence margin is below 2.0 "
                f"(AICc={aicc_margin:.6g}, BIC={bic_margin:.6g})."
            )
        else:
            ranking_rationale = (
                "AICc and BIC agree on the complexity-aware winner with "
                f"margins {aicc_margin:.6g} and {bic_margin:.6g}; reduced "
                "chi-square is retained only as a descriptive adequacy diagnostic."
            )

    recommended_choice = (
        ranking_winner.choice if ranking_winner is not None else None
    )
    match warning_policy:
        case "ranked_winner":
            warning_assessments = (
                (ranking_winner,)
                if ranking_status == "recommended" and ranking_winner is not None
                else eligible
            )
        case "all_eligible":
            # Preserve the frozen ORIGINAL comparator without hiding any evidence.
            warning_assessments = eligible
        case unreachable:
            assert_never(unreachable)
    has_residual_warning = any(
        diagnostic.flags
        for assessment in warning_assessments
        for diagnostic in assessment.residuals
    )
    has_chi_square_lack_of_fit = any(
        assessment.chi2_p_value is not None
        and np.isfinite(float(assessment.chi2_p_value))
        and float(assessment.chi2_p_value) < 0.05
        for assessment in warning_assessments
    )
    has_unresolved_residual_peaks = any(
        diagnostic.unresolved_peak_count > 0
        for assessment in warning_assessments
        for diagnostic in assessment.residuals
    )
    if baseline_sensitive:
        return ComponentRecommendation(
            region_id=region_id,
            status="ambiguous",
            recommendation=recommended_choice,
            assessments=assessments,
            rationale="Primary candidate evidence is baseline-sensitive.",
        )
    soft_warning_rationale: str | None = None
    if has_chi_square_lack_of_fit:
        soft_warning_rationale = (
            "At least one eligible alternative has pooled chi-square "
            "lack-of-fit evidence (p < 0.05)."
        )
    elif has_unresolved_residual_peaks:
        soft_warning_rationale = (
            "At least one eligible alternative has unresolved residual peaks."
        )
    elif component_identity_ambiguous:
        soft_warning_rationale = "Component identity is ambiguous across records."
    elif near_crossing_warning:
        soft_warning_rationale = (
            "At least one eligible alternative has a near-crossing component warning."
        )
    elif has_residual_warning:
        soft_warning_rationale = (
            "At least one eligible alternative has residual warnings."
        )
    if soft_warning_rationale is not None:
        return ComponentRecommendation(
            region_id=region_id,
            status="ambiguous",
            recommendation=recommended_choice,
            assessments=assessments,
            rationale=soft_warning_rationale,
        )
    return ComponentRecommendation(
        region_id=region_id,
        status="ambiguous" if ranking_status == "ambiguous" else "recommended",
        recommendation=recommended_choice,
        assessments=assessments,
        rationale=ranking_rationale,
    )


def _component_fwhm_cm1(
    sigma_cm1: float,
    eta: float,
    asymmetry: float | None,
) -> float:
    sigma = float(sigma_cm1)
    mixture = float(np.clip(eta, 0.0, 1.0))
    asym = 0.0 if asymmetry is None else float(np.clip(asymmetry, -0.95, 0.95))
    if not np.isfinite(sigma) or sigma <= 0.0:
        return float("nan")

    def half_height(distance: float) -> float:
        local_width = 1.0 + asym * np.tanh(distance)
        local_width = max(local_width, np.finfo(np.float64).eps)
        squared = local_width**2
        return (
            mixture * squared / (distance**2 + squared)
            + (1.0 - mixture)
            * np.exp(-(distance**2) / (2.0 * squared))
            - 0.5
        )

    left = brentq(half_height, -20.0, -np.finfo(np.float64).eps)
    right = brentq(half_height, np.finfo(np.float64).eps, 20.0)
    return float((right - left) * sigma)


def _sigma_to_fwhm_parameters(
    parameters: np.ndarray,
    choice: ModelChoice,
    width_indices: tuple[int, ...],
) -> np.ndarray:
    vector = np.asarray(parameters, dtype=float).copy()
    if choice.family in FWHM_MODEL_FAMILIES:
        return vector
    for index in width_indices:
        asymmetry = float(vector[index + 2]) if choice.family == "asymmetric_pseudo_voigt" else None
        vector[index] *= _component_fwhm_cm1(1.0, float(vector[index + 1]), asymmetry)
    return vector


def _fwhm_to_sigma_parameters(
    parameters: np.ndarray,
    choice: ModelChoice,
    width_indices: tuple[int, ...],
) -> np.ndarray:
    vector = np.asarray(parameters, dtype=float).copy()
    if choice.family in FWHM_MODEL_FAMILIES:
        return vector
    for index in width_indices:
        asymmetry = float(vector[index + 2]) if choice.family == "asymmetric_pseudo_voigt" else None
        vector[index] /= _component_fwhm_cm1(1.0, float(vector[index + 1]), asymmetry)
    return vector


def _fwhm_parameter_jacobian(
    parameters: np.ndarray,
    choice: ModelChoice,
    width_indices: tuple[int, ...],
) -> csr_matrix:
    """Return dp/du, with sigma rows coupled to FWHM, eta and asymmetry."""
    vector = np.asarray(parameters, dtype=float)
    rows = list(range(vector.size))
    columns = list(range(vector.size))
    values = [1.0] * vector.size
    if choice.family in FWHM_MODEL_FAMILIES:
        return csr_matrix((values, (rows, columns)), shape=(vector.size, vector.size))
    step = 1e-6
    for index in width_indices:
        width, eta = float(vector[index]), float(vector[index + 1])
        asymmetry = float(vector[index + 2]) if choice.family == "asymmetric_pseudo_voigt" else None
        factor = _component_fwhm_cm1(1.0, eta, asymmetry)
        values[index] = 1.0 / factor
        eta_low, eta_high = max(0.0, eta - step), min(1.0, eta + step)
        derivative = (
            _component_fwhm_cm1(1.0, eta_high, asymmetry)
            - _component_fwhm_cm1(1.0, eta_low, asymmetry)
        ) / (eta_high - eta_low)
        rows.append(index)
        columns.append(index + 1)
        values.append(-width * derivative / factor**2)
        if asymmetry is not None:
            asym_low, asym_high = max(-0.85, asymmetry - step), min(0.85, asymmetry + step)
            derivative = (
                _component_fwhm_cm1(1.0, eta, asym_high)
                - _component_fwhm_cm1(1.0, eta, asym_low)
            ) / (asym_high - asym_low)
            rows.append(index)
            columns.append(index + 2)
            values.append(-width * derivative / factor**2)
    return csr_matrix((values, (rows, columns)), shape=(vector.size, vector.size))


def _fwhm_covariance_to_sigma(
    covariance: np.ndarray,
    parameters: np.ndarray,
    choice: ModelChoice,
    width_indices: tuple[int, ...],
) -> np.ndarray:
    mapping = _fwhm_parameter_jacobian(parameters, choice, width_indices).toarray()
    return mapping @ covariance @ mapping.T


def _count_unresolved_residual_peaks(
    x: np.ndarray,
    residual: np.ndarray,
    profile: AcquisitionProfile,
) -> int:
    if x.size < 3:
        return 0
    noise = first_difference_mad_sigma(residual)
    coordinates = np.arange(x.size, dtype=float)
    retained: list[tuple[float, float]] = []
    for signed_residual in (residual, -residual):
        indices, properties = find_peaks(signed_residual, prominence=0.0)
        if indices.size == 0:
            continue
        widths, _, left_ips, right_ips = peak_widths(
            signed_residual,
            indices,
            rel_height=0.5,
        )
        for item_index, peak_index in enumerate(indices):
            prominence = float(properties["prominences"][item_index])
            if (
                not np.isfinite(prominence)
                or prominence <= 0.0
                or prominence / noise
                < profile.discovery.minimum_prominence_noise_ratio
            ):
                continue
            width = float("nan")
            if np.isfinite(widths[item_index]) and widths[item_index] > 0.0:
                left = float(np.interp(left_ips[item_index], coordinates, x))
                right = float(np.interp(right_ips[item_index], coordinates, x))
                width = right - left
            if (
                not np.isfinite(width)
                or width < profile.discovery.minimum_width_cm1
                or (
                    profile.discovery.maximum_width_cm1 is not None
                    and width > profile.discovery.maximum_width_cm1
                )
            ):
                continue
            retained.append((float(x[peak_index]), prominence))

    selected: list[tuple[float, float]] = []
    for center, prominence in sorted(
        retained,
        key=lambda item: (-item[1], item[0]),
    ):
        if all(
            abs(center - other_center)
            >= profile.discovery.minimum_separation_cm1
            for other_center, _ in selected
        ):
            selected.append((center, prominence))
    return len(selected)


def _ordered_flags(candidates: tuple[PeakCandidate, ...]) -> tuple[str, ...]:
    flags: list[str] = []
    for candidate in candidates:
        for flag in candidate.flags:
            if flag not in flags:
                flags.append(flag)
    return tuple(flags)


def _component_separation_threshold_cm1(
    left_fwhm_cm1: float,
    right_fwhm_cm1: float,
    minimum_separation_cm1: float,
) -> float:
    """Admit resolved narrow pairs without tightening existing broad-pair spacing."""
    if (
        not np.isfinite(left_fwhm_cm1)
        or not np.isfinite(right_fwhm_cm1)
        or left_fwhm_cm1 <= 0.0
        or right_fwhm_cm1 <= 0.0
    ):
        return minimum_separation_cm1
    return min(
        minimum_separation_cm1,
        RESOLVED_COMPONENT_SEPARATION_FWHM_FACTOR * max(left_fwhm_cm1, right_fwhm_cm1),
    )


def _component_separation_flags(
    fitted: tuple[FitResult, ...],
    choice: ModelChoice,
    minimum_separation_cm1: float,
) -> tuple[bool, bool]:
    if choice.component_count < 2:
        return False, False
    hard_failure = False
    near_crossing = False
    for result in fitted:
        if len(result.components) != choice.component_count:
            hard_failure = True
            continue
        for left, right in zip(result.components, result.components[1:]):
            gap = right.center_cm1 - left.center_cm1
            threshold = _component_separation_threshold_cm1(
                left.fwhm_cm1, right.fwhm_cm1, minimum_separation_cm1,
            )
            if not np.isfinite(gap) or gap < threshold:
                hard_failure = True
                continue
            center_errors = tuple(
                float(
                    next(
                        (
                            item.standard_error
                            for item in component.standard_errors
                            if item.name.endswith(".center_cm1")
                        ),
                        float("nan"),
                    )
                )
                for component in (left, right)
            )
            if all(np.isfinite(center_errors)):
                near_crossing = near_crossing or (
                    gap - threshold
                    <= 2.0 * float(np.hypot(*center_errors))
                )
            else:
                near_crossing = near_crossing or (
                    gap < 1.25 * threshold
                )
    return hard_failure, near_crossing


class StagedRegionFitter:
    def __init__(
        self,
        region: SelectedRegion,
        profile: AcquisitionProfile,
        *,
        fit_attempts: int = 6,
        fit_maxfev: int = 6000,
        fit_tolerance: float = 1e-12,
        random_seed: int = 0,
        assessment_max_rounds: int = GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
        policy: str = STAGED_FIT_POLICY,
        voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
        covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
        width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
        residual_background: str = DEFAULT_RESIDUAL_BACKGROUND,
        randomize_initial_start: bool = False,
    ) -> None:
        if policy not in (STAGED_FIT_POLICY, LEGACY_FIT_POLICY):
            raise ValueError("Unknown staged fit policy.")
        if voltage_solver not in VOLTAGE_SOLVERS:
            raise ValueError(f"voltage_solver must be one of {VOLTAGE_SOLVERS}.")
        if covariance_conditioning not in COVARIANCE_CONDITIONINGS:
            raise ValueError(f"covariance_conditioning must be one of {COVARIANCE_CONDITIONINGS}.")
        if width_parametrization not in WIDTH_PARAMETRIZATIONS:
            raise ValueError(f"width_parametrization must be one of {WIDTH_PARAMETRIZATIONS}.")
        if residual_background not in BACKGROUND_MODES:
            raise ValueError(f"residual_background must be one of {BACKGROUND_MODES}.")
        self.policy = policy
        self.voltage_solver = voltage_solver
        self.covariance_conditioning = covariance_conditioning
        self.width_parametrization = width_parametrization
        self.residual_background = residual_background
        self.randomize_initial_start = randomize_initial_start
        if fit_attempts <= 0 or fit_maxfev <= 0:
            raise ValueError("fit_attempts and fit_maxfev must be positive.")
        if not np.isfinite(fit_tolerance) or fit_tolerance <= 0.0:
            raise ValueError("fit_tolerance must be finite and positive.")
        if (
            type(assessment_max_rounds) is not int
            or not 1 <= assessment_max_rounds <= GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS
        ):
            raise ValueError(
                "assessment_max_rounds must be an integer between 1 and "
                f"{GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS}."
            )
        self.region = region
        self.profile = profile
        self.fit_attempts = int(fit_attempts)
        self.fit_maxfev = int(fit_maxfev)
        self.fit_tolerance = float(fit_tolerance)
        self.random_seed = int(random_seed)
        self.assessment_max_rounds = assessment_max_rounds
        self._voltage_jacobian_mode = "analytic"
        self.last_voltage_matrices: tuple[VoltageSetMatrix, ...] = ()
        self.last_matrix_fit_provenance: tuple[MatrixFitProvenance, ...] = ()
        self.last_voltage_audit: dict[str, dict[str, object]] = {}
        self.last_iteration_traces: tuple[OptimizerIterationTrace, ...] = ()
        self._last_iteration_traces: tuple[OptimizerIterationTrace, ...] = ()
        self.last_record_audit: tuple[dict[str, object], ...] = ()
        self._last_record_audits: tuple[dict[str, object], ...] = ()
        self._last_record_fit_audit: dict[str, object] = {}

    def fit(
        self,
        inputs: RegionModelInput,
        choice: ModelChoice,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[FitResult, ...]:
        results, _ = self._fit_choice(inputs, choice, cancel_check=cancel_check)
        return results

    def fit_voltage_sets(
        self,
        inputs: RegionModelInput,
        choice: ModelChoice,
        records_by_id: Mapping[str, SpectralRecord],
        *,
        assessment: ModelAssessment | None = None,
        assessment_input_sha256: str | None = None,
        decision_status: DecisionStatus | None = None,
        cancel_check: CancelCheck | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[FitResult, ...]:
        """Fit native observations, reporting completed records after each fit unit.

        A joint voltage matrix is one indivisible optimization unit; its rows
        count as completed only after the matrix and any row fallbacks return.
        The count includes failed fit results and does not estimate elapsed time.
        """
        if self.policy == STAGED_FIT_POLICY and decision_status in ("ambiguous", "no_eligible_model"):
            raise ValueError("Archived decision status is not valid under the v2 fit policy.")
        self.last_voltage_matrices = ()
        self.last_matrix_fit_provenance = ()
        self.last_voltage_audit = {}
        self.last_iteration_traces = ()
        record_audit_rows: list[dict[str, object]] = []
        self.last_record_audit = ()
        self._validate_inputs(inputs, choice)
        matrices = build_voltage_matrices(self.region, inputs, records_by_id)
        completed_provenance: list[MatrixFitProvenance] = []
        expected_choice_id = f"{choice.family}_{choice.component_count}"
        assessment_provenance: dict[str, MatrixFitProvenance] = {}
        if assessment is not None:
            eligible_matrices = tuple(
                matrix for matrix in matrices if matrix.status == "global_eligible"
            )
            if (
                assessment.choice != choice
                or not assessment.eligible
                or assessment_input_sha256 is None
                or assessment.fit_status != "fit_success"
            ):
                raise ValueError("assessment reuse mismatch: selected choice is not eligible")
            assessment_provenance = {
                provenance.matrix_id: provenance
                for provenance in assessment.matrix_fit_provenance
            }
            if len(assessment_provenance) != len(assessment.matrix_fit_provenance):
                raise ValueError("assessment reuse mismatch: duplicate matrix provenance")
            expected_refs = {
                matrix.matrix_id: matrix.matrix_input_sha256
                for matrix in eligible_matrices
            }
            observed_refs = {
                matrix_id: provenance.matrix_input_sha256
                for matrix_id, provenance in assessment_provenance.items()
            }
            if observed_refs != expected_refs:
                raise ValueError("assessment reuse mismatch: matrix scope changed")
            for matrix in eligible_matrices:
                provenance = assessment_provenance[matrix.matrix_id]
                objective_rows = tuple(
                    row.identity
                    for row in matrix.rows
                    if row.row_status in ("included_global", "duplicate_replicate")
                )
                if (
                    provenance.assessment_input_sha256 != assessment_input_sha256
                    or provenance.choice_id != expected_choice_id
                    or provenance.fit_status != "fit_success"
                    or provenance.objective_row_ids != objective_rows
                ):
                    raise ValueError("assessment reuse mismatch: fitted bundle changed")
        by_index: dict[int, FitResult] = {}

        def publish_progress() -> None:
            if progress_callback is not None:
                if cancel_check is not None:
                    cancel_check()
                progress_callback(len(by_index), len(inputs.record_ids))
                if cancel_check is not None:
                    cancel_check()

        publish_progress()
        index_by_identity = {
            (record_id, _canonical_voltage_path(filepath)): index
            for index, (record_id, filepath) in enumerate(zip(inputs.record_ids, inputs.filepaths, strict=True))
        }
        for matrix in matrices:
            if cancel_check is not None:
                cancel_check()
            objective_results: dict[tuple[str, str], FitResult] = {}
            if matrix.status == "global_eligible":
                fitted, provenance = self.fit_voltage_matrix(
                    matrix,
                    inputs,
                    choice,
                    assessment_input_sha256=(
                        assessment_input_sha256 if assessment is not None else None
                    ),
                    expected_selected_choice_id=(
                        expected_choice_id if assessment is not None else None
                    ),
                    assessment_matrices=matrices,
                    decision_status=decision_status,
                    cancel_check=cancel_check,
                )
                self.last_iteration_traces += self._last_iteration_traces
                matrix_audit = getattr(
                    self,
                    "_last_voltage_fit_diagnostics",
                    {},
                ).get("optimization_audit")
                if isinstance(matrix_audit, Mapping):
                    self.last_voltage_audit[matrix.matrix_id] = {
                        str(key): value for key, value in matrix_audit.items()
                    }
                completed_provenance.append(provenance)
                objective_rows = tuple(
                    row for row in matrix.rows
                    if row.row_status in ("included_global", "duplicate_replicate")
                )
                objective_results = {
                    (row.record_id, row.canonical_filepath): result
                    for row, result in zip(objective_rows, fitted, strict=True)
                }
            else:
                self.last_voltage_audit[matrix.matrix_id] = _voltage_audit_payload(
                    matrix_id=matrix.matrix_id,
                    region_id=self.region.region_id,
                    choice=choice,
                    fit_attempts=self.fit_attempts,
                    fit_maxfev=self.fit_maxfev,
                    random_seed=None,
                    rounds=[],
                    execution="not_executed",
                    nonexecution_reason=f"matrix_status:{matrix.status}",
                    policy=self.policy,
                    voltage_solver=self.voltage_solver,
                    covariance_conditioning=self.covariance_conditioning,
                    width_parametrization=self.width_parametrization,
                    residual_background=self.residual_background,
                )
            for row in matrix.rows:
                index = index_by_identity[(row.record_id, row.canonical_filepath)]
                result = objective_results.get((row.record_id, row.canonical_filepath))
                if result is None:
                    result = self._fit_record(
                        inputs, index, choice, cancel_check=cancel_check
                    ).result
                    record_audit_rows.append(dict(self._last_record_fit_audit))
                by_index[index] = result
                publish_progress()
        for index in range(len(inputs.record_ids)):
            if index not in by_index:
                by_index[index] = self._fit_record(
                    inputs, index, choice, cancel_check=cancel_check
                ).result
                record_audit_rows.append(dict(self._last_record_fit_audit))
                publish_progress()
        self.last_record_audit = tuple(record_audit_rows)
        self.last_voltage_matrices = matrices
        self.last_matrix_fit_provenance = tuple(completed_provenance)
        return tuple(by_index[index] for index in range(len(inputs.record_ids)))

    def fit_voltage_matrix(
        self,
        matrix: VoltageSetMatrix,
        inputs: RegionModelInput,
        choice: ModelChoice,
        *,
        assessment_input_sha256: str | None = None,
        expected_selected_choice_id: str | None = None,
        assessment_matrices: Iterable[VoltageSetMatrix] | None = None,
        decision_status: DecisionStatus | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> tuple[tuple[FitResult, ...], MatrixFitProvenance]:
        if self.policy == STAGED_FIT_POLICY and decision_status in ("ambiguous", "no_eligible_model"):
            raise ValueError("Archived decision status is not valid under the v2 fit policy.")
        self._last_iteration_traces = ()
        self._validate_inputs(inputs, choice)
        if matrix.status != "global_eligible" or matrix.matrix_input_sha256 is None:
            raise ValueError("fit_voltage_matrix requires a globally eligible, integrity-valid matrix.")
        scoped_matrices = (
            tuple(assessment_matrices)
            if assessment_matrices is not None
            else (matrix,)
        )
        if not scoped_matrices or any(
            not isinstance(item, VoltageSetMatrix)
            or item.matrix_input_sha256 is None
            for item in scoped_matrices
        ):
            raise ValueError(
                "assessment input integrity mismatch: invalid matrix scope"
            )
        matrix_refs = tuple(
            (item.matrix_id, item.matrix_input_sha256)
            for item in scoped_matrices
        )
        current_ref = (matrix.matrix_id, matrix.matrix_input_sha256)
        if (
            len(set(matrix_refs)) != len(matrix_refs)
            or matrix_refs.count(current_ref) != 1
        ):
            raise ValueError(
                "assessment input integrity mismatch: matrix scope identity"
            )
        validated_current_indices: tuple[int, ...] | None = None
        for scoped_matrix in scoped_matrices:
            scoped_indices = _validated_voltage_matrix_input_indices(
                scoped_matrix,
                self.region,
                inputs,
            )
            if scoped_matrix is matrix:
                validated_current_indices = scoped_indices
        assessment_digest = _region_assessment_input_digest(
            self.region,
            inputs,
            self.profile,
            scoped_matrices,
            random_seed=self.random_seed,
            fit_attempts=self.fit_attempts,
            fit_tolerance=self.fit_tolerance,
            fit_maxfev=self.fit_maxfev,
            assessment_max_rounds=self.assessment_max_rounds,
            policy=self.policy,
            voltage_solver=self.voltage_solver,
            covariance_conditioning=self.covariance_conditioning,
            width_parametrization=self.width_parametrization,
            residual_background=self.residual_background,
        )
        choice_id = f"{choice.family}_{choice.component_count}"
        selected_choice_id = choice_id
        if assessment_input_sha256 is not None:
            if (
                not isinstance(assessment_input_sha256, str)
                or len(assessment_input_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in assessment_input_sha256
                )
                or assessment_input_sha256 != assessment_digest
            ):
                raise ValueError(
                    "assessment input integrity mismatch: digest"
                )
            if (
                not isinstance(expected_selected_choice_id, str)
                or expected_selected_choice_id != choice_id
            ):
                raise ValueError(
                    "assessment input integrity mismatch: selected choice"
                )
            selected_choice_id = expected_selected_choice_id
        objective_rows = tuple(
            row for row in matrix.rows
            if row.row_status in ("included_global", "duplicate_replicate")
        )
        indices = (
            validated_current_indices
            if validated_current_indices is not None
            else _validated_voltage_matrix_input_indices(matrix, self.region, inputs)
        )
        optimization_state = _VoltageOptimizationState()
        optimization_round_history: list[dict[str, object]] = []
        for round_number in range(1, (self.assessment_max_rounds if self.policy == LEGACY_FIT_POLICY else 1) + 1):
            if cancel_check is not None:
                cancel_check()
            optimization_state.round_number = round_number
            fitted = tuple(
                self._fit_voltage_set(
                    inputs,
                    choice,
                    indices,
                    matrix.matrix_id,
                    cancel_check=cancel_check,
                    optimization_state=optimization_state,
                )
            )
            fitted, provenance = self._voltage_matrix_fit_bundle(
                matrix, inputs, choice, objective_rows, fitted,
                assessment_digest, selected_choice_id, decision_status,
            )
            diagnostics = self._last_voltage_fit_diagnostics
            matrix_audit = diagnostics.get("optimization_audit")
            if isinstance(matrix_audit, dict):
                matrix_audit["matrix_id"] = matrix.matrix_id
                matrix_audit["matrix_input_sha256"] = matrix.matrix_input_sha256
            assessment, _ = _pooled_global_assessment(
                inputs, self.region, self.profile, choice,
                ((matrix, fitted, provenance, diagnostics),),
                policy=self.policy,
            )
            diagnostics["optimization_rounds"] = round_number
            diagnostics["optimization_rejection_reasons"] = assessment.rejection_reasons
            if self.policy == STAGED_FIT_POLICY:
                diagnostics["optimization_warning_codes"] = assessment.warning_codes
                for result in fitted:
                    if result.success:
                        result.warnings = tuple(dict.fromkeys(result.warnings + assessment.warning_codes))
            optimization_round_history.append(
                {
                    "round": round_number,
                    "successful_full_grid_attempt_count": int(
                        diagnostics.get("successful_full_grid_attempt_count", 0)
                    ),
                    "common_basin_start_count": int(
                        diagnostics.get("common_basin_start_count", 0)
                    ),
                    "winning_full_grid_chi2": (
                        float(diagnostics["winning_full_grid_chi2"])
                        if diagnostics.get("winning_full_grid_chi2") is not None
                        else None
                    ),
                    "best_finite_full_grid_chi2": (
                        float(diagnostics["best_finite_full_grid_chi2"])
                        if diagnostics.get("best_finite_full_grid_chi2") is not None
                        else None
                    ),
                    "stronger_unconverged_start": bool(
                        diagnostics.get("stronger_unconverged_start", False)
                    ),
                    "fit_status": assessment.fit_status,
                    "eligible": bool(assessment.eligible),
                    "rejection_reasons": list(assessment.rejection_reasons),
                    **({"warning_codes": list(assessment.warning_codes)}
                       if self.policy == STAGED_FIT_POLICY else {}),
                }
            )
            diagnostics["optimization_round_history"] = optimization_round_history
            if isinstance(matrix_audit, Mapping):
                rounds = matrix_audit.get("rounds")
                if isinstance(rounds, list) and rounds:
                    round_audit = rounds[-1]
                    if isinstance(round_audit, dict):
                        round_audit["eligibility"] = {
                            "scope": "matrix_round_pooled",
                            "eligible": bool(assessment.eligible),
                            "fit_status": assessment.fit_status,
                            "rejection_reasons": list(assessment.rejection_reasons),
                            **({"warning_codes": list(assessment.warning_codes)}
                               if self.policy == STAGED_FIT_POLICY else {}),
                        }
                        optimization_state.audit_rounds[-1]["eligibility"] = deepcopy(
                            round_audit["eligibility"]
                        )
            if self.policy == STAGED_FIT_POLICY:
                termination = "best_finite" if assessment.fit_status == "fit_success" else "fit_failed"
            elif assessment.eligible:
                termination = "eligible"
            elif (
                round_number >= GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS
                and round_number < self.assessment_max_rounds
                and not is_numerically_recoverable(assessment)
            ):
                termination = "unrecoverable"
            else:
                termination = "round_limit"
            diagnostics["optimization_termination"] = termination
            if isinstance(matrix_audit, Mapping):
                matrix_audit["termination"] = termination
            if cancel_check is not None:
                cancel_check()
            if termination != "round_limit" or round_number == self.assessment_max_rounds:
                break
        self._last_iteration_traces = tuple(optimization_state.iteration_traces)
        return fitted, provenance

    def _voltage_matrix_fit_bundle(
        self,
        matrix: VoltageSetMatrix,
        inputs: RegionModelInput,
        choice: ModelChoice,
        objective_rows: tuple[VoltageMatrixRow, ...],
        fitted: tuple[FitResult, ...],
        assessment_digest: str,
        selected_choice_id: str,
        decision_status: DecisionStatus | None,
    ) -> tuple[tuple[FitResult, ...], MatrixFitProvenance]:
        for result in fitted:
            result.global_fit_id = matrix.matrix_id
        successful = bool(fitted) and all(result.success for result in fitted)
        covariance: CenterCovariance | None = None
        diagnostics = self._last_voltage_fit_diagnostics
        component_assignment = (
            self._matrix_component_assignment(
                inputs, objective_rows, fitted, choice
            )
            if successful
            else None
        )
        if successful:
            diagnostics["component_identity_ambiguous"] = (
                component_assignment is None
                or bool(diagnostics.get("component_order_inconsistent"))
            )
            for result in fitted:
                for component_index, component in enumerate(result.components):
                    candidate_id = (
                        component_assignment[component_index]
                        if component_assignment is not None else None
                    )
                    component.candidate_id = candidate_id
                    component.component_id = (
                        f"component-{component_index}-{candidate_id or 'unassigned'}"
                    )
            hard_separation_failure, near_crossing_warning = (
                _component_separation_flags(
                    fitted,
                    choice,
                    self.profile.discovery.minimum_separation_cm1,
                )
            )
            diagnostics["hard_separation_failure"] = hard_separation_failure
            diagnostics["near_crossing_warning"] = near_crossing_warning
        center_values = diagnostics.get("center_covariance_values")
        if isinstance(center_values, np.ndarray):
            order: list[CenterCovarianceOrderEntry] = []
            raw_parameters = np.asarray(diagnostics["parameters"], dtype=float)
            covariance_permutation: list[int] = []
            local_size = 2 * choice.component_count
            for row_index, (row, result) in enumerate(zip(objective_rows, fitted, strict=True)):
                raw_centers = np.asarray(
                    [raw_parameters[row_index * local_size + component * 2 + 1] for component in range(choice.component_count)]
                )
                sorted_components = np.argsort(raw_centers, kind="stable")
                covariance_permutation.extend(
                    row_index * choice.component_count + int(component)
                    for component in sorted_components
                )
                for component in result.components:
                    order.append(
                        CenterCovarianceOrderEntry(
                            matrix.matrix_id,
                            row.spot_id,
                            row.voltage_hex,
                            row.record_id,
                            component.candidate_id or "unassigned",
                            component.component_id,
                        )
                    )
            permutation = np.asarray(covariance_permutation, dtype=int)
            center_values = center_values[np.ix_(permutation, permutation)]
            covariance = CenterCovariance(
                center_values,
                tuple(order),
                "winning_full_native_grid_weighted_jacobian",
                str(diagnostics["covariance_method"]),
                float(diagnostics["covariance_condition"]),
            )
        provenance = MatrixFitProvenance(
            matrix.matrix_id,
            matrix.matrix_input_sha256,
            assessment_digest,
            selected_choice_id,
            "fit_success" if successful else "fit_failed",
            decision_status or (
                "ambiguous" if self.policy == LEGACY_FIT_POLICY else
                "fit_failed" if not successful else
                "recommended" if any(result.aicc is not None and np.isfinite(result.aicc) for result in fitted)
                else "review_required_no_finite_aicc"
            ),
            tuple(row.identity for row in objective_rows),
            covariance,
            covariance.method if covariance is not None else None,
            covariance.source if covariance is not None else None,
            successful,
            covariance.scalar_identity if covariance is not None else (),
        )
        return fitted, provenance

    def _validate_inputs(
        self,
        inputs: RegionModelInput,
        choice: ModelChoice,
    ) -> None:
        component_parameter_names(choice.family, choice.component_count)
        if inputs.likelihood != "estimated_noise_gaussian":
            raise ValueError(
                f"Unsupported analysis likelihood: {inputs.likelihood!r}."
            )
        selected_ids = {item.candidate_id for item in inputs.selected_candidates}
        missing_ids = set(self.region.candidate_ids) - selected_ids
        if missing_ids:
            raise ValueError("Selected region references unavailable candidates.")
        for index in range(len(inputs.record_ids)):
            if np.asarray(inputs.fit_masks[index]).dtype != np.bool_:
                raise ValueError("Region fitting requires boolean fit masks.")
            x = np.asarray(inputs.x_values[index], dtype=float)
            y = np.asarray(inputs.corrected_y_values[index], dtype=float)
            sigma = np.asarray(inputs.sigma_values[index], dtype=float)
            baseline = np.asarray(inputs.baseline_values[index], dtype=float)
            if (
                not np.all(np.isfinite(x))
                or not np.all(np.isfinite(y))
                or not np.all(np.isfinite(sigma))
                or not np.all(np.isfinite(baseline))
                or np.any(sigma <= 0.0)
            ):
                raise ValueError(
                    "Region fitting requires finite arrays and positive sigma."
                )

    def _fit_choice(
        self,
        inputs: RegionModelInput,
        choice: ModelChoice,
        *,
        cancel_check: CancelCheck | None,
        progress_callback: Callable[[], None] | None = None,
    ) -> tuple[tuple[FitResult, ...], tuple[_RecordFitDetails, ...]]:
        if cancel_check is not None:
            cancel_check()
        self._validate_inputs(inputs, choice)
        details: list[_RecordFitDetails] = []
        record_audits: list[dict[str, object]] = []
        for index in range(len(inputs.record_ids)):
            if cancel_check is not None:
                cancel_check()
            detail = self._fit_record(
                inputs,
                index,
                choice,
                cancel_check=cancel_check,
            )
            details.append(detail)
            record_audits.append(
                dict(getattr(self, "_last_record_fit_audit", {}))
            )
            if cancel_check is not None:
                cancel_check()
            if progress_callback is not None:
                progress_callback()
        if cancel_check is not None:
            cancel_check()
        self._last_record_audits = tuple(record_audits)
        return (
            tuple(item.result for item in details),
            tuple(details),
        )

    def _candidate_tie_key(self, candidate: PeakCandidate) -> tuple[object, ...]:
        # The frozen legacy policy keeps its archived candidate_id tie order.
        if self.policy == LEGACY_FIT_POLICY:
            return ()
        return peak_candidate_content_key(candidate)

    def _selected_candidates(
        self,
        inputs: RegionModelInput,
    ) -> tuple[PeakCandidate, ...]:
        by_id = {
            candidate.candidate_id: candidate
            for candidate in inputs.selected_candidates
        }
        # This order picks multistart subsets; ids carry paths, so an exact
        # centre tie is broken by candidate content before the id.
        return tuple(
            sorted(
                (
                    by_id[candidate_id]
                    for candidate_id in self.region.candidate_ids
                    if candidate_id in by_id
                ),
                key=lambda item: (
                    item.center_cm1,
                    self._candidate_tie_key(item),
                    item.candidate_id,
                ),
            )
        )

    @staticmethod
    def _record_candidate_center(
        candidate: PeakCandidate,
        record_id: str,
    ) -> float:
        observation = next(
            (
                item
                for item in candidate.observations
                if item.record_id == record_id
            ),
            None,
        )
        return (
            float(observation.center_cm1)
            if observation is not None
            else float(candidate.center_cm1)
        )

    def _matrix_component_assignment(
        self,
        inputs: RegionModelInput,
        objective_rows: tuple[VoltageMatrixRow, ...],
        fitted: tuple[FitResult, ...],
        choice: ModelChoice,
    ) -> tuple[str, ...] | None:
        if (
            not self.region.candidate_ids
            and getattr(self.region, "selection_origin", None) == "manual"
            and self.policy != LEGACY_FIT_POLICY
        ):
            if len(fitted) != len(objective_rows) or any(
                len(result.components) != choice.component_count for result in fitted
            ):
                return None
            return tuple(
                f"manual-{self.region.region_id}-{index}"
                for index in range(choice.component_count)
            )
        by_id = {
            candidate.candidate_id: candidate
            for candidate in inputs.selected_candidates
        }
        candidates = tuple(
            by_id[candidate_id] for candidate_id in self.region.candidate_ids
        )
        if len(candidates) < choice.component_count or len(fitted) != len(objective_rows):
            return None
        costs = np.zeros((len(candidates), choice.component_count), dtype=float)
        for row, result in zip(objective_rows, fitted, strict=True):
            if len(result.components) != choice.component_count:
                return None
            candidate_centers = np.asarray([
                self._record_candidate_center(candidate, row.record_id)
                for candidate in candidates
            ])
            fitted_centers = np.asarray([
                component.center_cm1 for component in result.components
            ])
            costs += np.abs(candidate_centers[:, None] - fitted_centers[None, :])
        if not np.all(np.isfinite(costs)):
            return None
        candidate_indices, component_indices = linear_sum_assignment(costs)
        best_score = float(costs[candidate_indices, component_indices].sum())
        identity_tolerance = max(
            1e-9,
            1e-6 * max(1.0, self.profile.discovery.minimum_separation_cm1),
        )
        # Every alternative omits at least one winning edge. Check each omission
        # to retain ambiguity detection without enumerating n! permutations.
        if len(candidates) > 1:
            for candidate_index, component_index in zip(candidate_indices, component_indices):
                alternatives = costs.copy()
                alternatives[candidate_index, component_index] = np.inf
                other_rows, other_columns = linear_sum_assignment(alternatives)
                other_score = float(alternatives[other_rows, other_columns].sum())
                if other_score - best_score <= identity_tolerance:
                    return None
        component_candidate_ids = ["" for _ in range(choice.component_count)]
        for candidate_index, component_index in zip(candidate_indices, component_indices):
            component_candidate_ids[component_index] = candidates[candidate_index].candidate_id
        return tuple(component_candidate_ids)

    def _seed_components(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[tuple[float, float | None], ...]:
        candidates = self._selected_candidates(inputs)
        ranked_candidates = sorted(
            candidates,
            key=lambda item: (
                -item.prominence,
                -item.support_fraction,
                item.center_cm1,
                self._candidate_tie_key(item),
                item.candidate_id,
            ),
        )
        count = choice.component_count
        chosen: list[PeakCandidate] = []
        if len(ranked_candidates) <= count:
            chosen = list(ranked_candidates)
        elif count == 1 and ranked_candidates:
            chosen = [ranked_candidates[0]]
        elif count == 2 and len(ranked_candidates) >= 2:
            valid_pairs = [
                pair
                for pair in combinations(ranked_candidates, 2)
                if abs(pair[1].center_cm1 - pair[0].center_cm1)
                >= self.profile.discovery.minimum_separation_cm1
            ]
            pair = max(
                valid_pairs or list(combinations(ranked_candidates, 2)),
                key=lambda items: (
                    items[0].prominence + items[1].prominence,
                    abs(items[1].center_cm1 - items[0].center_cm1),
                ),
            )
            chosen = list(pair)
        else:
            chosen = ranked_candidates[:count]

        components: list[tuple[float, float | None]] = [
            (
                self._record_candidate_center(candidate, inputs.record_ids[index]),
                candidate.width_cm1,
            )
            for candidate in chosen
        ]
        peak_indices, properties = find_peaks(y, prominence=0.0)
        if peak_indices.size:
            prominences = np.asarray(properties["prominences"], dtype=float)
            for peak_index in peak_indices[np.argsort(prominences)[::-1]]:
                center = float(x[int(peak_index)])
                if all(
                    abs(center - existing_center)
                    >= self.profile.discovery.minimum_separation_cm1
                    for existing_center, _ in components
                ):
                    components.append((center, None))
                if len(components) >= count:
                    break

        if len(components) < count and x.size >= 7:
            window = min(21, x.size if x.size % 2 else x.size - 1)
            window = max(7, window)
            spacing = max(
                float(np.median(np.diff(x))),
                np.finfo(np.float64).eps,
            )
            curvature = -savgol_filter(
                y,
                window_length=window,
                polyorder=min(3, window - 1),
                deriv=2,
                delta=spacing,
                mode="interp",
            )
            shoulder_indices, shoulder_properties = find_peaks(
                curvature,
                prominence=0.0,
            )
            if shoulder_indices.size:
                shoulder_prominences = np.asarray(
                    shoulder_properties["prominences"],
                    dtype=float,
                )
                for shoulder_index in shoulder_indices[
                    np.argsort(shoulder_prominences)[::-1]
                ]:
                    center = float(x[int(shoulder_index)])
                    if all(
                        abs(center - existing_center)
                        >= self.profile.discovery.minimum_separation_cm1
                        for existing_center, _ in components
                    ):
                        components.append((center, None))
                    if len(components) >= count:
                        break

        lower, upper = self.region.bounds_cm1
        separation = self.profile.discovery.minimum_separation_cm1
        while len(components) < count:
            if components:
                direction = -1.0 if len(components) % 2 else 1.0
                center = components[0][0] + direction * separation
            else:
                center = 0.5 * (lower + upper)
            center = float(np.clip(center, lower + 1e-5, upper - 1e-5))
            if any(
                abs(center - existing_center) < separation
                for existing_center, _ in components
            ):
                fraction = (len(components) + 1) / (count + 1)
                center = lower + fraction * (upper - lower)
            components.append((center, None))
        return tuple(sorted(components[:count], key=lambda item: item[0]))

    def _initial_parameters(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        components = self._seed_components(inputs, index, choice, x, y)
        minimum = float(np.min(y))
        span = max(float(np.ptp(y)), 1e-6)
        values: list[float] = []
        for center, width in components:
            height = max(float(np.interp(center, x, y)) - minimum, 0.1 * span)
            sigma = (
                max(float(width) / 2.1, 0.1)
                if width is not None and np.isfinite(width) and width > 0.0
                else max((self.region.bounds_cm1[1] - self.region.bounds_cm1[0]) / 20.0, 0.5)
            )
            if choice.family in FWHM_MODEL_FAMILIES:
                sigma = float(width) if width is not None and np.isfinite(width) and width > 0.0 else sigma * 2.1
            values.extend((height, center, sigma, shape_default(choice.family)))
            if choice.family == "asymmetric_pseudo_voigt":
                values.append(0.0)
        return np.asarray(values, dtype=float)

    def _sigma_bounds(self, choice: ModelChoice) -> tuple[float, float]:
        if choice.family in FWHM_MODEL_FAMILIES:
            maximum = self.profile.discovery.maximum_width_cm1
            return self.profile.discovery.minimum_width_cm1, np.inf if maximum is None else maximum
        # Discovery widths are FWHM, whereas the model parameter is sigma.
        # FWHM/sigma is smallest for a symmetric Lorentzian (2), and largest
        # for a Gaussian at the maximum permitted absolute asymmetry.
        # These enclosing box bounds retain every eligible shape; the exact
        # coupled FWHM constraint is still checked by model eligibility.
        asymmetry = 0.85 if choice.family == "asymmetric_pseudo_voigt" else None
        maximum_factor = _component_fwhm_cm1(1.0, 0.0, asymmetry)
        maximum_width = self.profile.discovery.maximum_width_cm1
        return (
            self.profile.discovery.minimum_width_cm1 / maximum_factor,
            np.inf if maximum_width is None else maximum_width / 2.0,
        )

    def _bounds(
        self,
        choice: ModelChoice,
    ) -> tuple[np.ndarray, np.ndarray]:
        lower: list[float] = []
        upper: list[float] = []
        shape_lower, shape_upper = shape_bounds(choice.family)
        sigma_lower, sigma_upper = self._sigma_bounds(choice)
        if self.width_parametrization == "fwhm":
            sigma_lower = self.profile.discovery.minimum_width_cm1
            maximum = self.profile.discovery.maximum_width_cm1
            sigma_upper = np.inf if maximum is None else maximum
        for _ in range(choice.component_count):
            lower.extend((0.0, self.region.bounds_cm1[0], sigma_lower, shape_lower))
            upper.extend((1e9, self.region.bounds_cm1[1], sigma_upper, shape_upper))
            if choice.family == "asymmetric_pseudo_voigt":
                lower.append(-0.85)
                upper.append(0.85)
        return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)

    def _record_seed(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
    ) -> int:
        if self.policy == LEGACY_FIT_POLICY:
            # The frozen legacy policy keeps its archived path-keyed starts.
            payload = (
                f"{self.random_seed}\0{self.region.region_id}\0"
                f"{inputs.filepaths[index]}\0{choice.family}\0"
                f"{choice.component_count}"
            ).encode("utf-8")
            return int.from_bytes(sha256(payload).digest()[:8], "little")
        return _fit_content_seed(
            self.random_seed,
            self.region.bounds_cm1,
            choice.family,
            choice.component_count,
            inputs,
            (index,),
            scope="independent_record",
        )

    def _rng(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
    ) -> np.random.Generator:
        return np.random.default_rng(self._record_seed(inputs, index, choice))

    @staticmethod
    def _sort_components(
        parameters: np.ndarray,
        covariance: np.ndarray | None,
        choice: ModelChoice,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        if choice.component_count == 1:
            return parameters, covariance
        order = sorted(
            range(choice.component_count),
            key=lambda item: float(parameters[item * block_size + 1]),
        )
        permutation = np.asarray(
            [
                component * block_size + offset
                for component in order
                for offset in range(block_size)
            ],
            dtype=int,
        )
        return (
            parameters[permutation],
            covariance[np.ix_(permutation, permutation)] if covariance is not None else None,
        )

    @staticmethod
    def _parameter_fwhm(
        parameters: np.ndarray,
        choice: ModelChoice,
    ) -> tuple[float, ...]:
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        if choice.family in FWHM_MODEL_FAMILIES:
            return tuple(float(parameters[index * block_size + 2]) for index in range(choice.component_count))
        values: list[float] = []
        for component in range(choice.component_count):
            offset = component * block_size
            asymmetry = (
                float(parameters[offset + 4])
                if choice.family == "asymmetric_pseudo_voigt"
                else None
            )
            values.append(
                _component_fwhm_cm1(
                    float(parameters[offset + 2]),
                    float(parameters[offset + 3]),
                    asymmetry,
                )
            )
        return tuple(values)

    def _attempt_parameters(
        self,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        choice: ModelChoice,
        rng: np.random.Generator,
        attempt: int,
    ) -> np.ndarray:
        values = initial.copy()
        if attempt:
            block_size = (
                5 if choice.family == "asymmetric_pseudo_voigt" else 4
            )
            for component in range(choice.component_count):
                offset = component * block_size
                values[offset] *= 1.0 + rng.normal(0.0, 0.10)
                values[offset + 1] += rng.normal(
                    0.0,
                    max(
                        0.15,
                        0.08
                        * self.profile.discovery.minimum_separation_cm1,
                    ),
                )
                values[offset + 2] *= 1.0 + rng.normal(0.0, 0.10)
                values[offset + 3] += rng.normal(0.0, 0.08)
                if choice.family == "asymmetric_pseudo_voigt":
                    values[offset + 4] += rng.normal(0.0, 0.12)
        epsilon = np.maximum(
            np.finfo(np.float64).eps,
            np.where(np.isfinite(upper), np.abs(upper - lower), 1.0) * 1e-12,
        )
        return np.minimum(
            np.maximum(values, lower + epsilon),
            upper - epsilon,
        )

    def _associate_candidates(
        self,
        centers: tuple[float, ...],
        inputs: RegionModelInput,
    ) -> tuple[str | None, ...]:
        if (
            not self.region.candidate_ids
            and getattr(self.region, "selection_origin", None) == "manual"
            and self.policy != LEGACY_FIT_POLICY
        ):
            return tuple(
                f"manual-{self.region.region_id}-{index}"
                for index in range(len(centers))
            )
        candidates = list(self._selected_candidates(inputs))
        associations: list[str | None] = []
        for center in centers:
            if not candidates:
                associations.append(None)
                continue
            nearest = min(
                candidates,
                key=lambda item: (
                    abs(item.center_cm1 - center),
                    item.center_cm1,
                    self._candidate_tie_key(item),
                    item.candidate_id,
                ),
            )
            associations.append(nearest.candidate_id)
            candidates.remove(nearest)
        return tuple(associations)

    def _components(
        self,
        parameters: np.ndarray,
        covariance: np.ndarray | None,
        choice: ModelChoice,
        inputs: RegionModelInput,
    ) -> tuple[PeakComponentFit, ...]:
        names = component_parameter_names(choice.family, choice.component_count)
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        fwhm_values = self._parameter_fwhm(parameters, choice)
        centers = tuple(
            float(parameters[index * block_size + 1])
            for index in range(choice.component_count)
        )
        candidate_ids = self._associate_candidates(centers, inputs)
        diagonal = np.diag(covariance) if covariance is not None else None
        components: list[PeakComponentFit] = []
        for index in range(choice.component_count):
            offset = index * block_size
            uncertainties: list[ParameterUncertainty] = []
            if diagonal is not None:
                for parameter_index in range(offset, offset + block_size):
                    variance = float(diagonal[parameter_index])
                    if np.isfinite(variance) and variance >= 0.0:
                        uncertainties.append(ParameterUncertainty(
                            name=names[parameter_index],
                            standard_error=float(np.sqrt(variance)),
                        ))
                    elif self.policy == LEGACY_FIT_POLICY:
                        uncertainties.append(ParameterUncertainty(
                            name=names[parameter_index], standard_error=float("nan"),
                        ))
            components.append(
                PeakComponentFit(
                    component_id=(
                        f"component-{index}-"
                        f"{candidate_ids[index] or 'unassigned'}"
                    ),
                    candidate_id=candidate_ids[index],
                    height=float(parameters[offset]),
                    center_cm1=float(parameters[offset + 1]),
                    sigma_cm1=(float(parameters[offset + 2]) if choice.family not in FWHM_MODEL_FAMILIES else None),
                    eta=(float(parameters[offset + 3]) if choice.family not in FWHM_MODEL_FAMILIES else None),
                    asymmetry=(
                        float(parameters[offset + 4])
                        if choice.family == "asymmetric_pseudo_voigt"
                        else None
                    ),
                    fwhm_cm1=fwhm_values[index],
                    standard_errors=tuple(uncertainties),
                    power=float(parameters[offset + 3]) if choice.family == "generalized_gaussian" else None,
                    ratio=float(parameters[offset + 3]) if choice.family == "uniform_lorentzian" else None,
                )
            )
        return tuple(components)

    def _failure_result(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
        error: str,
        *,
        fit_strategy: Literal["individual", "global_voltage_set"] = "individual",
        global_fit_id: str | None = None,
    ) -> FitResult:
        return FitResult(
            filepath=inputs.filepaths[index],
            region_id=self.region.region_id,
            region_bounds_cm1=self.region.bounds_cm1,
            model_family=choice.family,
            components=(),
            parameter_order=component_parameter_names(
                choice.family,
                choice.component_count,
            ),
            covariance=None,
            success=False,
            error=error,
            baseline_provenance=inputs.baseline_provenance,
            likelihood=inputs.likelihood,
            x_corrected=np.asarray(inputs.x_values[index], dtype=float),
            y_corrected=np.asarray(
                inputs.corrected_y_values[index],
                dtype=float,
            ),
            fit_mask=np.asarray(inputs.fit_masks[index], dtype=bool),
            baseline=np.asarray(inputs.baseline_values[index], dtype=float),
            fit_strategy=fit_strategy,
            global_fit_id=global_fit_id,
        )

    def _fit_voltage_set(
        self,
        inputs: RegionModelInput,
        choice: ModelChoice,
        indices: tuple[int, ...],
        set_key: str,
        *,
        cancel_check: CancelCheck | None,
        optimization_state: _VoltageOptimizationState | None = None,
    ) -> list[FitResult]:
        self._last_voltage_fit_diagnostics = {}
        state = optimization_state or _VoltageOptimizationState()
        parameter_names = component_parameter_names(
            choice.family,
            choice.component_count,
        )
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        shared_size = block_size - 2
        local_size = 2 * choice.component_count
        fwhm_mode = self.width_parametrization == "fwhm"
        width_indices = tuple(
            len(indices) * local_size + component * shared_size
            for component in range(choice.component_count)
        )
        n_parameters = len(indices) * local_size + choice.component_count * shared_size
        background_parameter_count = BACKGROUND_MODES.index(self.residual_background) * len(indices)
        n_residuals = int(sum(np.count_nonzero(inputs.fit_masks[index]) for index in indices))
        use_dense_exact = bool(
            self.voltage_solver == "dense_exact"
            and n_parameters <= GLOBAL_VOLTAGE_DENSE_SOLVER_PARAMETER_LIMIT
            and n_residuals * n_parameters <= GLOBAL_VOLTAGE_DENSE_SOLVER_ELEMENT_LIMIT
        )
        x_fit: list[np.ndarray] = []
        y_fit: list[np.ndarray] = []
        sigma_fit: list[np.ndarray] = []
        x_metric: list[np.ndarray] = []
        y_metric: list[np.ndarray] = []
        sigma_metric: list[np.ndarray] = []
        initials: list[np.ndarray] = []
        lower_local: list[float] = []
        upper_local: list[float] = []
        shape_values: list[list[float]] = [
            [] for _ in range(choice.component_count * shared_size)
        ]
        global_fit_id = sha256(
            (
                f"{self.random_seed}\0{self.region.region_id}\0{set_key}\0"
                f"{choice.family}\0{choice.component_count}\0"
                + "\0".join(inputs.record_ids[index] for index in indices)
            ).encode("utf-8")
        ).hexdigest()[:16]
        if state.audit_rng_seed is None and self.policy == LEGACY_FIT_POLICY:
            # The frozen legacy policy keeps its archived path-keyed starts.
            state.audit_rng_seed = int.from_bytes(bytes.fromhex(global_fit_id), "little")
        elif state.audit_rng_seed is None:
            # global_fit_id stays a label; the draws come from fitted content only.
            state.audit_rng_seed = _fit_content_seed(
                self.random_seed,
                self.region.bounds_cm1,
                choice.family,
                choice.component_count,
                inputs,
                indices,
                scope="voltage_set",
            )
        if state.rng is None:
            state.rng = np.random.default_rng(state.audit_rng_seed)
        rng = state.rng
        evaluation_budget = self.fit_maxfev * state.round_number
        round_audit: dict[str, object] = {
            "round": int(state.round_number),
            "requested_start_count": int(self.fit_attempts * state.round_number),
            "evaluation_budget": int(evaluation_budget),
            "events": [],
            "solver_call_count": 0,
            "reused_warm_result_count": 0,
            "eligibility": None,
        }

        def finish_nonexecution(reason: str) -> None:
            round_audit["nonexecution_reason"] = reason
            state.audit_rounds.append(round_audit)
            self._last_voltage_fit_diagnostics = {
                "optimization_audit": _voltage_audit_payload(
                    matrix_id=global_fit_id,
                    region_id=self.region.region_id,
                    choice=choice,
                    fit_attempts=self.fit_attempts,
                    fit_maxfev=self.fit_maxfev,
                    random_seed=state.audit_rng_seed,
                    rounds=state.audit_rounds,
                    execution="not_executed",
                    nonexecution_reason=reason,
                    policy=self.policy,
                    voltage_solver=self.voltage_solver,
                    dense_exact_applied=use_dense_exact,
                    covariance_conditioning=self.covariance_conditioning,
                    width_parametrization=self.width_parametrization,
                    residual_background=self.residual_background,
                ),
            }

        for index in indices:
            mask = np.asarray(inputs.fit_masks[index], dtype=bool)
            x = np.asarray(inputs.x_values[index], dtype=float)[mask]
            y = np.asarray(inputs.corrected_y_values[index], dtype=float)[mask]
            sigma = np.asarray(inputs.sigma_values[index], dtype=float)[mask]
            if x.size <= len(parameter_names):
                finish_nonexecution("insufficient_active_points")
                return [
                    self._failure_result(
                        inputs,
                        item,
                        choice,
                        "Not enough active points for the voltage-set global model.",
                        fit_strategy="global_voltage_set",
                        global_fit_id=global_fit_id,
                    )
                    for item in indices
                ]
            if float(np.ptp(y)) <= np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(y)))):
                finish_nonexecution("no_measurable_signal")
                return [
                    self._failure_result(
                        inputs,
                        item,
                        choice,
                        "No measurable signal in the voltage-set global model.",
                        fit_strategy="global_voltage_set",
                        global_fit_id=global_fit_id,
                    )
                    for item in indices
                ]
            initial = self._initial_parameters(inputs, index, choice, x, y)
            x_optimizer, y_optimizer, sigma_optimizer = _bounded_voltage_fit_grid(
                x,
                y,
                sigma,
            )
            initials.append(initial)
            x_fit.append(x_optimizer)
            y_fit.append(y_optimizer)
            sigma_fit.append(sigma_optimizer)
            x_metric.append(x)
            y_metric.append(y)
            sigma_metric.append(sigma)
            for component in range(choice.component_count):
                offset = component * block_size
                # Maxima of overlapping bands are biased initial guesses, not
                # physical bounds on the component centers. Check separation
                # and matrix-wide identity on the fitted solution instead.
                lower_local.extend((0.0, self.region.bounds_cm1[0]))
                upper_local.extend((1e9, self.region.bounds_cm1[1]))
                shape_offset = component * shared_size
                shape_values[shape_offset].append(float(initial[offset + 2]))
                shape_values[shape_offset + 1].append(float(initial[offset + 3]))
                if choice.family == "asymmetric_pseudo_voigt":
                    shape_values[shape_offset + 2].append(float(initial[offset + 4]))

        shared_initial: list[float] = []
        shared_lower: list[float] = []
        shared_upper: list[float] = []
        shape_lower, shape_upper = shape_bounds(choice.family)
        sigma_lower, sigma_upper = self._sigma_bounds(choice)
        if fwhm_mode:
            sigma_lower = self.profile.discovery.minimum_width_cm1
            maximum = self.profile.discovery.maximum_width_cm1
            sigma_upper = np.inf if maximum is None else maximum
        for component in range(choice.component_count):
            shape_offset = component * shared_size
            shared_initial.extend(
                (
                    float(np.median(shape_values[shape_offset])),
                    float(np.median(shape_values[shape_offset + 1])),
                )
            )
            shared_lower.extend((sigma_lower, shape_lower))
            shared_upper.extend((sigma_upper, shape_upper))
            if choice.family == "asymmetric_pseudo_voigt":
                shared_initial.append(float(np.median(shape_values[shape_offset + 2])))
                shared_lower.append(-0.85)
                shared_upper.append(0.85)

        local_initial: list[float] = []
        for initial in initials:
            for component in range(choice.component_count):
                offset = component * block_size
                local_initial.extend((float(initial[offset]), float(initial[offset + 1])))

        lower = np.asarray(lower_local + shared_lower, dtype=float)
        upper = np.asarray(upper_local + shared_upper, dtype=float)
        initial = np.asarray(local_initial + shared_initial, dtype=float)
        if fwhm_mode:
            initial = _sigma_to_fwhm_parameters(initial, choice, width_indices)
        initial = _clip_to_bounds(initial, lower, upper)

        def model_parameters(vector: np.ndarray) -> np.ndarray:
            return _fwhm_to_sigma_parameters(vector, choice, width_indices) if fwhm_mode else vector

        def full_parameters(
            vector: np.ndarray, record_offset: int, *, optimizer_coordinates: bool = False,
        ) -> np.ndarray:
            if not optimizer_coordinates:
                vector = model_parameters(vector)
            shared = vector[len(indices) * local_size:]
            values: list[float] = []
            local_offset = record_offset * local_size
            for component in range(choice.component_count):
                values.extend(
                    (
                        float(vector[local_offset + component * 2]),
                        float(vector[local_offset + component * 2 + 1]),
                    )
                )
                shape_offset = component * shared_size
                values.extend(
                    (
                        float(shared[shape_offset]),
                        float(shared[shape_offset + 1]),
                    )
                )
                if choice.family == "asymmetric_pseudo_voigt":
                    values.append(float(shared[shape_offset + 2]))
            return np.asarray(values, dtype=float)

        if self._voltage_jacobian_mode not in {"analytic", "numerical"}:
            raise ValueError("Unknown internal voltage Jacobian mode.")
        analytic = self._voltage_jacobian_mode == "analytic"
        same_objective = all(
            np.array_equal(warm, full)
            for warm_values, full_values in (
                (x_fit, x_metric), (y_fit, y_metric), (sigma_fit, sigma_metric),
            )
            for warm, full in zip(warm_values, full_values, strict=True)
        )
        warm_evaluation = _VoltageFitEvaluation(
            x_fit, y_fit, sigma_fit, choice, analytic=analytic, cancel_check=cancel_check,
            residual_background=self.residual_background, bounds=self.region.bounds_cm1,
        )
        full_evaluation = warm_evaluation if same_objective else _VoltageFitEvaluation(
            x_metric, y_metric, sigma_metric, choice, analytic=analytic, cancel_check=cancel_check,
            residual_background=self.residual_background, bounds=self.region.bounds_cm1,
        )
        warm_residuals = warm_evaluation.residuals
        full_residuals = full_evaluation.residuals
        warm_jacobian = warm_evaluation.jacobian
        full_jacobian = full_evaluation.jacobian
        if fwhm_mode:
            def transformed_warm_residuals(vector: np.ndarray) -> np.ndarray:
                return warm_evaluation.residuals(model_parameters(vector))

            def transformed_full_residuals(vector: np.ndarray) -> np.ndarray:
                return full_evaluation.residuals(model_parameters(vector))

            def transformed_warm_jacobian(vector: np.ndarray) -> csr_matrix:
                return warm_evaluation.jacobian(model_parameters(vector)) @ _fwhm_parameter_jacobian(
                    vector, choice, width_indices,
                )

            def transformed_full_jacobian(vector: np.ndarray) -> csr_matrix:
                return full_evaluation.jacobian(model_parameters(vector)) @ _fwhm_parameter_jacobian(
                    vector, choice, width_indices,
                )

            warm_residuals = transformed_warm_residuals
            full_residuals = transformed_full_residuals
            warm_jacobian = transformed_warm_jacobian
            full_jacobian = transformed_full_jacobian
        full_residual_sizes = tuple(values.size for values in x_metric)
        warm_jacobian_sparsity = warm_evaluation.sparsity
        full_jacobian_sparsity = full_evaluation.sparsity

        def warm_dense_jacobian(vector: np.ndarray) -> np.ndarray:
            return warm_jacobian(vector).toarray()

        def full_dense_jacobian(vector: np.ndarray) -> np.ndarray:
            return full_jacobian(vector).toarray()

        def dense_exact_solve(
            residuals: Callable[[np.ndarray], np.ndarray],
            start: np.ndarray,
            jacobian: Callable[[np.ndarray], np.ndarray] | None,
            callback: Callable[[OptimizeResult], None],
        ) -> OptimizeResult:
            if jacobian is None:
                return least_squares(
                    residuals, start, bounds=(lower, upper), max_nfev=evaluation_budget,
                    ftol=self.fit_tolerance, xtol=self.fit_tolerance, gtol=self.fit_tolerance,
                    jac="2-point", tr_solver="exact", x_scale="jac", callback=callback,
                )
            return least_squares(
                residuals, start, bounds=(lower, upper), max_nfev=evaluation_budget,
                ftol=self.fit_tolerance, xtol=self.fit_tolerance, gtol=self.fit_tolerance,
                jac=jacobian, tr_solver="exact", x_scale="jac", callback=callback,
            )

        def record_trace(
            recorder: _IterationRecorder, phase: str, context: str, attempt_index: int,
        ) -> None:
            state.iteration_traces.append(recorder.trace(
                region_id=self.region.region_id,
                matrix_id=set_key,
                round_number=state.round_number,
                attempt_index=attempt_index,
                phase=phase,
                objective_context=context,
            ))

        optimizer_calls = 0
        reused_warm_results = 0
        optimization_started = perf_counter()

        expected_failures: list[tuple[str, str]] = []
        selected_candidates = self._selected_candidates(inputs)
        candidate_subsets = (
            iter(combinations(selected_candidates, choice.component_count))
            if len(selected_candidates) > choice.component_count
            else iter(())
        )
        for attempt_index in range(self.fit_attempts * state.round_number):
            if cancel_check is not None:
                cancel_check()
            subset = next(candidate_subsets, None) if attempt_index else None
            previous = state.iterates.get(attempt_index)
            candidate = initial.copy() if previous is None else previous[1].copy()
            if previous is None and subset is not None:
                for component, peak in enumerate(subset):
                    for row_index, input_index in enumerate(indices):
                        center = self._record_candidate_center(
                            peak, inputs.record_ids[input_index]
                        )
                        candidate[row_index * local_size + component * 2 + 1] = center
                    if peak.width_cm1 is not None and peak.width_cm1 > 0.0:
                        shape_offset = len(indices) * local_size + component * shared_size
                        candidate[shape_offset] = max(peak.width_cm1 / 2.1, 0.1)
                        if choice.family in FWHM_MODEL_FAMILIES:
                            candidate[shape_offset] = peak.width_cm1
                        elif fwhm_mode:
                            candidate[shape_offset] *= _component_fwhm_cm1(
                                1.0, float(candidate[shape_offset + 1]),
                                float(candidate[shape_offset + 2])
                                if choice.family == "asymmetric_pseudo_voigt" else None,
                            )
            if previous is None and (attempt_index or self.randomize_initial_start):
                local_boundary = len(indices) * local_size
                candidate[:local_boundary:2] *= 1.0 + rng.normal(
                    0.0,
                    0.08,
                    size=len(indices) * choice.component_count,
                )
                candidate[1:local_boundary:2] += rng.normal(
                    0.0,
                    max(0.15, 0.08 * self.profile.discovery.minimum_separation_cm1),
                    size=len(indices) * choice.component_count,
                )
                for component in range(choice.component_count):
                    shape_offset = local_boundary + component * shared_size
                    candidate[shape_offset] *= 1.0 + rng.normal(0.0, 0.06)
                    candidate[shape_offset + 1] += rng.normal(0.0, 0.06)
                    if choice.family == "asymmetric_pseudo_voigt":
                        candidate[shape_offset + 2] += rng.normal(0.0, 0.08)
            epsilon = np.maximum(
                np.finfo(np.float64).eps,
                np.where(np.isfinite(upper), np.abs(upper - lower), 1.0) * 1e-12,
            )
            candidate = np.minimum(np.maximum(candidate, lower + epsilon), upper - epsilon)
            candidate = np.asarray(candidate, dtype=float)
            start_id = (
                f"{global_fit_id}:round:{state.round_number}:attempt:{attempt_index}"
            )
            previous_start_id = state.audit_start_ids.get(attempt_index)
            start_kind = (
                "continuation"
                if previous is not None
                else (
                    "independent_generated"
                    if attempt_index not in state.audit_seen_slots
                    else "regenerated_start"
                )
            )
            state.audit_seen_slots.add(attempt_index)
            event: dict[str, object] = {
                "event_id": start_id,
                "round": int(state.round_number),
                "attempt_index": int(attempt_index),
                "start_kind": start_kind,
                "parent_event_id": previous_start_id,
                "initial_parameters": _audit_parameters(model_parameters(candidate)),
                "final_parameters": _audit_parameters(
                    None,
                    reason="solver_not_completed",
                ),
                "retained_parameters": _audit_parameters(
                    None,
                    reason="no_iterate_retained_by_event",
                ),
                "retained_native_objective": None,
                "warm": None,
                "full": None,
            }
            full_candidate = candidate.copy()
            warmed = None
            warm_exception: BaseException | None = None
            warm_context = "bounded_grid" if not same_objective else "full_native_grid"
            warm_recorder = _IterationRecorder()
            try:
                optimizer_calls += 1
                round_audit["solver_call_count"] = int(
                    round_audit["solver_call_count"]
                ) + 1
                if use_dense_exact:
                    warmed = dense_exact_solve(
                        warm_residuals,
                        candidate,
                        warm_dense_jacobian if analytic else None,
                        warm_recorder,
                    )
                else:
                    warmed = least_squares(
                        warm_residuals,
                        candidate,
                        bounds=(lower, upper),
                        max_nfev=evaluation_budget,
                        ftol=self.fit_tolerance,
                        xtol=self.fit_tolerance,
                        gtol=self.fit_tolerance,
                        jac=warm_jacobian if analytic else "2-point",
                        jac_sparsity=warm_jacobian_sparsity,
                        x_scale="jac",
                        tr_options={
                            "atol": GLOBAL_VOLTAGE_LSMR_TOLERANCE,
                            "btol": GLOBAL_VOLTAGE_LSMR_TOLERANCE,
                        },
                        callback=warm_recorder,
                    )
                # A budget-limited solve still supplies a valid warm iterate.
                # Restarting from the original seed repeats the same failure
                # when the warm and native grids are identical.
                if (
                    (warmed.success or warmed.status == 0)
                    and np.all(np.isfinite(warmed.x))
                    and np.isfinite(warmed.cost)
                ):
                    full_candidate = np.asarray(warmed.x, dtype=float)
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                warm_exception = exc
                expected_failures.append(
                    (
                        f"WarmStart{type(exc).__name__}",
                        " ".join(str(exc).split())[:240],
                    )
                )
            record_trace(warm_recorder, "warm", warm_context, attempt_index)
            event["warm"] = _audit_solver_outcome(
                warmed,
                phase="warm",
                objective_context=(
                    "bounded_grid"
                    if not same_objective
                    else "full_native_grid"
                ),
                max_nfev=evaluation_budget,
                executed=True,
                exception=warm_exception,
                nonfinite_reason=(
                    "nonfinite_solver_output"
                    if warmed is not None
                    and (
                        not np.all(np.isfinite(getattr(warmed, "x", np.nan)))
                        or not np.isfinite(getattr(warmed, "cost", np.nan))
                    )
                    else None
                ),
            )
            if np.all(np.isfinite(full_candidate)) and (
                self.policy == LEGACY_FIT_POLICY or (
                    warmed is not None and (warmed.success or warmed.status == 0)
                    and np.all(np.isfinite(warmed.x)) and np.isfinite(warmed.cost)
                )
            ):
                native_residual = full_residuals(full_candidate)
                native_cost = float(native_residual @ native_residual)
                if np.isfinite(native_cost) and (
                    previous is None or native_cost < previous[0]
                ):
                    state.iterates[attempt_index] = (native_cost, full_candidate.copy())
                    state.audit_start_ids[attempt_index] = start_id
                    event["retained_parameters"] = _audit_parameters(model_parameters(full_candidate))
                    event["retained_native_objective"] = native_cost
                elif previous is not None:
                    # A coarse-grid refinement must not replace a stronger
                    # native-grid iterate retained from an earlier round.
                    full_candidate = previous[1]
            reusable = (
                same_objective
                and warmed is not None
                and warmed.success
                and np.all(np.isfinite(warmed.x))
                and np.isfinite(warmed.cost)
                and np.all(np.isfinite(warmed.jac.data if issparse(warmed.jac) else warmed.jac))
                and np.all(np.isfinite(getattr(warmed, "fun", np.nan)))
                and np.isfinite(getattr(warmed, "optimality", np.inf))
                and (
                    warmed.optimality <= self.fit_tolerance
                    or (
                        self.policy != LEGACY_FIT_POLICY
                        and getattr(warmed, "status", None) in {1, 2, 3, 4}
                        and warmed.optimality <= 1e-4
                    )
                )
            )
            if reusable:
                optimized = warmed
                reused_warm_results += 1
                round_audit["reused_warm_result_count"] = int(
                    round_audit["reused_warm_result_count"]
                ) + 1
                event["full"] = _audit_solver_outcome(
                    warmed,
                    phase="full",
                    objective_context="full_native_grid",
                    max_nfev=evaluation_budget,
                    executed=False,
                    reuse=True,
                )
            else:
                full_exception: BaseException | None = None
                full_recorder = _IterationRecorder()
                try:
                    optimizer_calls += 1
                    round_audit["solver_call_count"] = int(
                        round_audit["solver_call_count"]
                    ) + 1
                    if use_dense_exact:
                        optimized = dense_exact_solve(
                            full_residuals,
                            full_candidate,
                            full_dense_jacobian if analytic else None,
                            full_recorder,
                        )
                    else:
                        optimized = least_squares(
                            full_residuals,
                            full_candidate,
                            bounds=(lower, upper),
                            max_nfev=evaluation_budget,
                            ftol=self.fit_tolerance,
                            xtol=self.fit_tolerance,
                            gtol=self.fit_tolerance,
                            jac=full_jacobian if analytic else "2-point",
                            jac_sparsity=full_jacobian_sparsity,
                            # Normalized heights and absolute Raman centers have very
                            # different scales. Loose inner solves can trigger xtol
                            # before centers reach the chi-square minimum.
                            x_scale="jac",
                            tr_options={
                                "atol": GLOBAL_VOLTAGE_LSMR_TOLERANCE,
                                "btol": GLOBAL_VOLTAGE_LSMR_TOLERANCE,
                            },
                            callback=full_recorder,
                        )
                except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    record_trace(full_recorder, "full", "full_native_grid", attempt_index)
                    full_exception = exc
                    expected_failures.append(
                        (
                            type(exc).__name__,
                            " ".join(str(exc).split())[:240],
                        )
                    )
                    event["full"] = _audit_solver_outcome(
                        None,
                        phase="full",
                        objective_context="full_native_grid",
                        max_nfev=evaluation_budget,
                        executed=True,
                        exception=full_exception,
                    )
                    event["final_parameters"] = _audit_parameters(
                        None,
                        reason="solver_exception",
                    )
                    cast_events = round_audit["events"]
                    if isinstance(cast_events, list):
                        cast_events.append(event)
                    continue
                record_trace(full_recorder, "full", "full_native_grid", attempt_index)
                event["full"] = _audit_solver_outcome(
                    optimized,
                    phase="full",
                    objective_context="full_native_grid",
                    max_nfev=evaluation_budget,
                    executed=True,
                    nonfinite_reason=(
                        "nonfinite_solver_output"
                        if (
                            not np.all(np.isfinite(getattr(optimized, "x", np.nan)))
                            or not np.isfinite(getattr(optimized, "cost", np.nan))
                        )
                        else None
                    ),
                )
            finite = np.all(np.isfinite(optimized.x)) and np.isfinite(optimized.cost)
            event["final_parameters"] = _audit_parameters(
                model_parameters(optimized.x) if finite else None,
                reason="nonfinite_solver_output" if not finite else None,
            )
            if finite and (self.policy == STAGED_FIT_POLICY or optimized.success or optimized.status == 0):
                native_residual = full_residuals(optimized.x)
                cost = (float(native_residual @ native_residual)
                        if self.policy == STAGED_FIT_POLICY else float(2.0 * optimized.cost))
                if not np.isfinite(cost):
                    finite = False
                previous = state.iterates.get(attempt_index)
                if finite and (previous is None or cost < previous[0]):
                    state.iterates[attempt_index] = (cost, optimized.x.copy())
                    state.audit_start_ids[attempt_index] = start_id
                    event["retained_parameters"] = _audit_parameters(model_parameters(optimized.x))
                    event["retained_native_objective"] = cost
            if optimized.success and finite:
                # Polishing an independent start must not erase a different,
                # still-competitive minimum found by that start in an earlier round.
                state.converged_solutions.append((cost, optimized.x.copy()))
                previous_attempt = state.attempts.get(attempt_index)
                if previous_attempt is None or cost < previous_attempt[0]:
                    state.attempts[attempt_index] = (cost, optimized)
            else:
                expected_failures.append(
                    (
                        "LeastSquares",
                        " ".join(str(optimized.message).split())[:240],
                    )
                )
            cast_events = round_audit["events"]
            if isinstance(cast_events, list):
                cast_events.append(event)
        state.audit_rounds.append(round_audit)
        optimization_seconds = perf_counter() - optimization_started
        attempts = tuple(state.attempts.values())
        if not attempts and (self.policy == LEGACY_FIT_POLICY or not state.iterates):
            self._last_voltage_fit_diagnostics = {
                "best_finite_full_grid_chi2": min(
                    (cost for cost, _ in state.iterates.values()), default=None
                ),
                "successful_full_grid_attempt_count": 0,
                "common_basin_start_count": 0,
                "optimizer_calls": optimizer_calls,
                "optimization_seconds": optimization_seconds,
                "optimization_audit": _voltage_audit_payload(
                    matrix_id=global_fit_id,
                    region_id=self.region.region_id,
                    choice=choice,
                    fit_attempts=self.fit_attempts,
                    fit_maxfev=self.fit_maxfev,
                    random_seed=state.audit_rng_seed,
                    rounds=state.audit_rounds,
                    policy=self.policy,
                    voltage_solver=self.voltage_solver,
                    dense_exact_applied=use_dense_exact,
                    covariance_conditioning=self.covariance_conditioning,
                    width_parametrization=self.width_parametrization,
                    residual_background=self.residual_background,
                ),
            }
            counts: dict[tuple[str, str], int] = {}
            for failure in expected_failures:
                counts[failure] = counts.get(failure, 0) + 1
            failure_summary = "; ".join(
                f"{name}({count}): {message or 'no detail'}"
                for (name, message), count in list(counts.items())[:3]
            )
            error = "No finite voltage-set global fit converged."
            if failure_summary:
                error = f"{error} Attempt failures: {failure_summary}"
            return [
                self._failure_result(
                    inputs,
                    index,
                    choice,
                    error,
                    fit_strategy="global_voltage_set",
                    global_fit_id=global_fit_id,
                )
                for index in indices
            ]

        if self.policy == LEGACY_FIT_POLICY:
            best_cost, best = min(attempts, key=lambda item: item[0])
            budget_limited_winner = False
        else:
            # Retained slots precede successes on ties; slot insertion order and
            # strict improvement preserve the earlier round within each slot.
            finite_vectors = list(state.iterates.values()) + [
                (cost, np.asarray(solution.x, dtype=float)) for cost, solution in attempts
            ]
            best_cost, best_vector = min(finite_vectors, key=lambda item: item[0])
            best = OptimizeResult(x=best_vector, cost=best_cost / 2.0)
            budget_limited_winner = not any(
                np.array_equal(best_vector, solution.x) for _, solution in attempts
            )
        best_finite_cost = min(
            (cost for cost, _ in state.iterates.values()), default=best_cost
        )
        common_basin_attempts = tuple(
            attempt for attempt in attempts
            if attempt[0] <= best_cost + GLOBAL_VOLTAGE_COMMON_BASIN_DELTA_CHI2
        )
        state.converged_solutions = [
            (cost, parameters) for cost, parameters in state.converged_solutions
            if cost <= best_cost + GLOBAL_VOLTAGE_COMMON_BASIN_DELTA_CHI2
        ]

        def component_order(vector: np.ndarray) -> np.ndarray:
            centers = vector[:len(indices) * local_size].reshape(
                len(indices), choice.component_count, 2
            )[:, :, 1]
            return np.argsort(np.median(centers, axis=0), kind="stable")

        # One permutation applies to all local rows and their shared shapes.
        # Permuting equivalent component labels must not mimic an unstable fit.
        solution_orders = tuple(
            component_order(parameters) for _, parameters in state.converged_solutions
        )
        best_order = component_order(best.x)
        component_order_inconsistent = any(
            bool(np.any(
                np.argsort(
                    parameters[:len(indices) * local_size].reshape(
                        len(indices), choice.component_count, 2
                    )[:, :, 1],
                    axis=1,
                    kind="stable",
                ) != order
            ))
            for (_, parameters), order in zip(
                state.converged_solutions, solution_orders, strict=True
            )
        )
        covariance_started = perf_counter()
        winning_jacobian = None
        if self.policy == STAGED_FIT_POLICY:
            try:
                winning_jacobian = (
                    full_jacobian(best.x) if analytic else
                    approx_derivative(full_residuals, best.x, method="2-point",
                                      bounds=(lower, upper), sparsity=full_jacobian_sparsity)
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
        else:
            winning_jacobian = best.jac
        covariance_bundle = (
            _global_voltage_covariance(
                winning_jacobian, full_residual_sizes, local_size=local_size,
                shared_size=len(shared_initial), component_count=choice.component_count,
                conditioning=self.covariance_conditioning,
            ) if winning_jacobian is not None else None
        )
        record_covariances = (
            covariance_bundle.records if covariance_bundle is not None
            and covariance_bundle.centers is not None
            else (None,) * len(indices)
        ) if self.policy == STAGED_FIT_POLICY else covariance_bundle.records
        if fwhm_mode:
            record_width_indices = tuple(
                component * block_size + 2 for component in range(choice.component_count)
            )
            record_covariances = tuple(
                _validated_covariance_matrix(
                    _fwhm_covariance_to_sigma(
                        covariance,
                        full_parameters(best.x, row, optimizer_coordinates=True),
                        choice, record_width_indices,
                    )
                ) if covariance is not None else None
                for row, covariance in enumerate(record_covariances)
            )
        center_covariance_values = covariance_bundle.centers if covariance_bundle is not None else None
        covariance_method = covariance_bundle.method if covariance_bundle is not None else None
        covariance_condition = covariance_bundle.condition if covariance_bundle is not None else float("inf")
        covariance_seconds = perf_counter() - covariance_started
        global_parameter_names = tuple(
            f"row_{row_index}.component_{component_index}.{field}"
            for row_index in range(len(indices))
            for component_index in range(choice.component_count)
            for field in ("height", "center_cm1")
        ) + tuple(
            f"shared.component_{component_index}.{field}"
            for component_index in range(choice.component_count)
            for field in component_fields(choice.family)[2:]
        )
        if fwhm_mode:
            global_parameter_names = tuple(
                name.replace("sigma_cm1", "fwhm_cm1") for name in global_parameter_names
            )
        active_bounds: list[dict[str, object]] = []
        bound_epsilon = np.maximum(
            np.finfo(np.float64).eps,
            np.where(np.isfinite(upper), np.abs(upper - lower), 1.0) * 1e-12,
        )
        for parameter_index, value in enumerate(best.x):
            if value <= lower[parameter_index] + bound_epsilon[parameter_index]:
                active_bounds.append({"parameter_index": parameter_index, "parameter_name": global_parameter_names[parameter_index], "side": "lower", "value": float(value), "bound": float(lower[parameter_index])})
            elif value >= upper[parameter_index] - bound_epsilon[parameter_index]:
                active_bounds.append({"parameter_index": parameter_index, "parameter_name": global_parameter_names[parameter_index], "side": "upper", "value": float(value), "bound": float(upper[parameter_index])})
        center_spans_cm1 = tuple(
            max(
                float(
                    np.ptp(
                        [
                            parameters[row_index * local_size + int(order[component]) * 2 + 1]
                            for (_, parameters), order in zip(state.converged_solutions, solution_orders, strict=True)
                        ]
                    )
                )
                for row_index in range(len(indices))
            ) if state.converged_solutions else float("inf")
            for component in range(choice.component_count)
        )
        fwhm_relative_spans: list[float] = []
        for component in range(choice.component_count):
            values = np.asarray(
                [
                    self._parameter_fwhm(
                        full_parameters(parameters, 0), choice
                    )[int(order[component])]
                    for (_, parameters), order in zip(state.converged_solutions, solution_orders, strict=True)
                ],
                dtype=float,
            )
            denominator = max(
                abs(float(np.median(values))), np.finfo(np.float64).eps
            ) if values.size else float("inf")
            fwhm_relative_spans.append(float(np.ptp(values) / denominator) if values.size else float("inf"))
        self._last_voltage_fit_diagnostics = {
            "parameters": np.asarray(model_parameters(best.x), dtype=float),
            "center_covariance_values": center_covariance_values,
            "covariance_method": covariance_method,
            "covariance_condition": covariance_condition,
            "normal_rank": covariance_bundle.normal_rank if covariance_bundle is not None else None,
            "jacobian_mode": self._voltage_jacobian_mode,
            "optimizer_calls": optimizer_calls,
            "reused_warm_result_count": reused_warm_results,
            "optimization_seconds": optimization_seconds,
            "covariance_seconds": covariance_seconds,
            **{
                name: sum(getattr(evaluation, name) for evaluation in
                          ((warm_evaluation,) if same_objective else (warm_evaluation, full_evaluation)))
                for name in ("residual_calls", "jacobian_calls", "model_evaluations",
                             "residual_seconds", "jacobian_seconds")
            },
            "parameter_count": int(best.x.size) + background_parameter_count,
            **({"residual_background_mode": self.residual_background}
               if self.residual_background != DEFAULT_RESIDUAL_BACKGROUND else {}),
            "active_bounds": tuple(active_bounds),
            "winning_full_grid_chi2": float(2.0 * best.cost),
            "best_finite_full_grid_chi2": best_finite_cost,
            "stronger_unconverged_start": (
                best_finite_cost < best_cost - 1e-8 * max(1.0, abs(best_cost))
            ) if self.policy == LEGACY_FIT_POLICY else budget_limited_winner,
            "successful_full_grid_attempt_count": len(attempts),
            "common_basin_start_count": len(common_basin_attempts),
            "successful_full_grid_chi2": tuple(cost for cost, _ in attempts),
            "full_residual_sizes": full_residual_sizes,
            "used_all_active_native_points": True,
            "center_spans_cm1": center_spans_cm1,
            "fwhm_relative_spans": tuple(fwhm_relative_spans),
            "component_order_inconsistent": component_order_inconsistent,
            "optimization_audit": _voltage_audit_payload(
                matrix_id=global_fit_id,
                region_id=self.region.region_id,
                choice=choice,
                fit_attempts=self.fit_attempts,
                fit_maxfev=self.fit_maxfev,
                random_seed=state.audit_rng_seed,
                rounds=state.audit_rounds,
                policy=self.policy,
                voltage_solver=self.voltage_solver,
                dense_exact_applied=use_dense_exact,
                covariance_conditioning=self.covariance_conditioning,
                width_parametrization=self.width_parametrization,
                residual_background=self.residual_background,
            ),
        }

        shared = model_parameters(best.x)[len(indices) * local_size:]
        shared_mapping: dict[str, float] = {}
        for component in range(choice.component_count):
            shape_offset = int(best_order[component]) * shared_size
            for offset, field_name in enumerate(component_fields(choice.family)[2:]):
                shared_mapping[f"component_{component}_{field_name}"] = float(shared[shape_offset + offset])

        results: list[FitResult] = []
        shared_parameter_count = choice.component_count * shared_size
        local_parameter_count = len(indices) * local_size
        total_parameter_count = local_parameter_count + shared_parameter_count + background_parameter_count
        predictions = [
            composite_pseudo_voigt(
                x,
                full_parameters(best.x, record_offset),
                family=choice.family,
                component_count=choice.component_count,
            )
            for record_offset, x in enumerate(x_metric)
        ]
        peak_predictions = predictions.copy()
        background_predictions: list[np.ndarray] = []
        background_diagnostics: list[FrozenJsonMap] = []
        for record_offset, basis in enumerate(full_evaluation.background_bases):
            beta = background_coefficients(
                basis, (peak_predictions[record_offset] - y_metric[record_offset]) / sigma_metric[record_offset],
            )
            background = background_prediction(basis, beta)
            b0, b1 = physical_coefficients(basis, beta)
            background_predictions.append(background)
            background_diagnostics.append(freeze_json_mapping({
                "residual_background_mode": self.residual_background,
                "background_b0": b0,
                "background_b1_per_cm1": b1,
                "background_x0_cm1": basis.x0,
            }))
            predictions[record_offset] = peak_predictions[record_offset] + background
        pooled_y = np.concatenate(y_metric)
        pooled_prediction = np.concatenate(predictions)
        pooled_sigma = np.concatenate(sigma_metric)
        global_neg2_log_likelihood, global_aic, global_aicc, global_bic = (
            estimated_noise_information_criteria(
                pooled_y,
                pooled_prediction,
                pooled_sigma,
                total_parameter_count,
            )
        )
        global_degrees_of_freedom = pooled_y.size - total_parameter_count
        global_reduced_chi2 = (
            float(
                np.sum(((pooled_y - pooled_prediction) / pooled_sigma) ** 2)
                / global_degrees_of_freedom
            )
            if global_degrees_of_freedom > 0
            else None
        )
        for record_offset, index in enumerate(indices):
            if cancel_check is not None:
                cancel_check()
            x = x_metric[record_offset]
            y = y_metric[record_offset]
            sigma = sigma_metric[record_offset]
            params = full_parameters(best.x, record_offset)
            prediction = predictions[record_offset]
            covariance = record_covariances[record_offset]
            ordered_params, ordered_covariance = self._sort_components(params, covariance, choice)
            rmse, r2_like, _, _, _ = _compute_fit_metrics(
                y,
                prediction,
                sigma,
                n_params=local_size,
            )
            results.append(
                FitResult(
                    filepath=inputs.filepaths[index],
                    region_id=self.region.region_id,
                    region_bounds_cm1=self.region.bounds_cm1,
                    model_family=choice.family,
                    components=self._components(ordered_params, ordered_covariance, choice, inputs),
                    parameter_order=parameter_names,
                    covariance=ordered_covariance,
                    success=True,
                    error=None,
                    warnings=(
                        (("budget_limited_best_finite",) if budget_limited_winner else ())
                        + (("covariance_unavailable",) if ordered_covariance is None else ())
                    ) if self.policy == STAGED_FIT_POLICY else (),
                    rmse=rmse,
                    r2_like=r2_like,
                    reduced_chi2=global_reduced_chi2,
                    neg2_log_likelihood=global_neg2_log_likelihood,
                    aic=global_aic,
                    aicc=global_aicc,
                    bic=global_bic,
                    baseline_provenance=inputs.baseline_provenance,
                    likelihood=inputs.likelihood,
                    x_roi=x,
                    y_roi=y,
                    fitted_y=prediction,
                    x_corrected=np.asarray(inputs.x_values[index], dtype=float),
                    y_corrected=np.asarray(inputs.corrected_y_values[index], dtype=float),
                    sigma=sigma,
                    fit_mask=np.asarray(inputs.fit_masks[index], dtype=bool),
                    baseline=np.asarray(inputs.baseline_values[index], dtype=float),
                    fit_strategy="global_voltage_set",
                    global_fit_id=global_fit_id,
                    global_shared_parameters=freeze_json_mapping(shared_mapping),
                    diagnostics=background_diagnostics[record_offset] if background_diagnostics else (),
                    peak_prediction=peak_predictions[record_offset] if background_predictions else None,
                    background_prediction=background_predictions[record_offset] if background_predictions else None,
                )
            )
        return results

    def _fit_record(
        self,
        inputs: RegionModelInput,
        index: int,
        choice: ModelChoice,
        *,
        cancel_check: CancelCheck | None,
    ) -> _RecordFitDetails:
        if self.residual_background != DEFAULT_RESIDUAL_BACKGROUND:
            raise ValueError(
                "Residual background is supported only for voltage-matrix fits."
            )
        mask = np.asarray(inputs.fit_masks[index], dtype=bool)
        x_full = np.asarray(inputs.x_values[index], dtype=float)
        y_full = np.asarray(inputs.corrected_y_values[index], dtype=float)
        sigma_full = np.asarray(inputs.sigma_values[index], dtype=float)
        x = x_full[mask]
        y = y_full[mask]
        sigma = sigma_full[mask]
        parameter_names = component_parameter_names(
            choice.family,
            choice.component_count,
        )
        record_seed = self._record_seed(inputs, index, choice)
        record_audit: dict[str, object] = {
            "schema": "sers-a-optimization-audit/v1" if self.policy == LEGACY_FIT_POLICY else "sers-a-optimization-audit/v2",
            "scope": "independent_record",
            "record_id": inputs.record_ids[index],
            "region_id": self.region.region_id,
            "choice_id": f"{choice.family}_{choice.component_count}",
            "execution": "executed",
            "nonexecution_reason": None,
            "fit_attempts": int(self.fit_attempts),
            "fit_maxfev": int(self.fit_maxfev),
            "rng": {
                "kind": "collective_unit_stream",
                "seed": record_seed,
                "seed_reason": None,
                "schedule": "attempt_index_order",
            },
            "rounds": [],
            "events": [],
        }
        self._last_record_fit_audit = record_audit
        if self.covariance_conditioning != DEFAULT_COVARIANCE_CONDITIONING:
            record_audit["covariance_conditioning"] = self.covariance_conditioning
        if choice.family in FWHM_MODEL_FAMILIES:
            record_audit["width_parametrization"] = "fwhm"
        elif self.width_parametrization != DEFAULT_WIDTH_PARAMETRIZATION:
            record_audit["width_parametrization"] = self.width_parametrization
        if x.size <= len(parameter_names):
            record_audit["execution"] = "not_executed"
            record_audit["nonexecution_reason"] = "insufficient_active_points"
            result = self._failure_result(
                inputs,
                index,
                choice,
                "Not enough active points for the analysis model.",
            )
            return _RecordFitDetails(result, (), first_difference_mad_sigma(y), None, (), ())
        scale = max(1.0, float(np.max(np.abs(y))))
        if float(np.ptp(y)) <= np.finfo(np.float64).eps * scale:
            record_audit["execution"] = "not_executed"
            record_audit["nonexecution_reason"] = "no_measurable_signal"
            result = self._failure_result(
                inputs,
                index,
                choice,
                "No measurable signal in the selected region.",
            )
            return _RecordFitDetails(result, (), first_difference_mad_sigma(y), None, (), ())

        initial = self._initial_parameters(inputs, index, choice, x, y)
        lower, upper = self._bounds(choice)
        block_size = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
        width_indices = tuple(component * block_size + 2 for component in range(choice.component_count))
        fwhm_mode = self.width_parametrization == "fwhm"
        if fwhm_mode:
            initial = _clip_to_bounds(
                _sigma_to_fwhm_parameters(initial, choice, width_indices), lower, upper,
            )
        rng = np.random.default_rng(record_seed)

        best_chi2 = float("inf")
        best_budget_limited = True
        best_vector: np.ndarray | None = None
        best_prediction: np.ndarray | None = None
        best_covariance: np.ndarray | None = None

        def retain(parameters: np.ndarray, prediction: np.ndarray, *,
                   covariance: np.ndarray | None = None, budget_limited: bool = True) -> None:
            nonlocal best_chi2, best_budget_limited, best_vector, best_prediction, best_covariance
            if self.policy == LEGACY_FIT_POLICY:
                return
            vector = np.asarray(parameters, dtype=float)
            if (
                vector.shape != lower.shape
                or prediction.shape != y.shape
                or not np.all(np.isfinite(vector))
                or not np.all(np.isfinite(prediction))
            ):
                return
            chi2 = float(np.sum(((y - prediction) / sigma) ** 2))
            if (
                not np.isfinite(chi2)
                or chi2 > best_chi2
                or (chi2 == best_chi2 and (budget_limited or not best_budget_limited))
            ):
                return
            bounded_vector = (
                _sigma_to_fwhm_parameters(vector, choice, width_indices)
                if fwhm_mode
                else vector
            )
            if np.any(bounded_vector < lower) or np.any(bounded_vector > upper):
                return
            best_chi2 = chi2
            best_budget_limited = bool(budget_limited)
            best_vector = vector.copy()
            best_prediction = np.asarray(prediction, dtype=float).copy()
            best_covariance = (
                None if covariance is None else np.asarray(covariance, dtype=float).copy()
            )

        def model(x_values: np.ndarray, *parameters: float) -> np.ndarray:
            if cancel_check is not None:
                cancel_check()
            vector = np.asarray(parameters, dtype=float)
            if fwhm_mode:
                vector = _fwhm_to_sigma_parameters(vector, choice, width_indices)
            predicted = composite_pseudo_voigt(
                x_values,
                vector,
                family=choice.family,
                component_count=choice.component_count,
            )
            if x_values.shape == x.shape and np.array_equal(x_values, x):
                retain(vector, predicted)
            return predicted

        def jacobian(x_values: np.ndarray, *parameters: float) -> np.ndarray:
            if cancel_check is not None:
                cancel_check()
            vector = np.asarray(parameters, dtype=float)
            model_vector = _fwhm_to_sigma_parameters(vector, choice, width_indices) if fwhm_mode else vector
            component_parameters = model_vector.reshape(
                choice.component_count, 1, -1
            )
            _, derivatives = _pseudo_voigt_value_and_jacobian(
                x_values[None, :], component_parameters, family=choice.family,
            )
            result = derivatives.transpose(1, 0, 2).reshape(x_values.size, -1)
            if fwhm_mode:
                result = result @ _fwhm_parameter_jacobian(vector, choice, width_indices).toarray()
            return result

        attempts: list[_ConvergedAttempt] = []
        expected_failures: list[tuple[str, str]] = []
        for attempt_index in range(self.fit_attempts):
            if cancel_check is not None:
                cancel_check()
            best_chi2 = float("inf")
            best_budget_limited = True
            best_vector = None
            best_prediction = None
            best_covariance = None
            attempt_parameters = self._attempt_parameters(
                initial,
                lower,
                upper,
                choice,
                rng,
                attempt_index,
            )
            event: dict[str, object] = {
                "event_id": (
                    f"{record_audit['record_id']}:attempt:{attempt_index}"
                ),
                "round": 1,
                "attempt_index": int(attempt_index),
                "start_kind": (
                    "independent_generated"
                    if attempt_index == 0
                    else "independent_generated_jitter"
                ),
                "parent_event_id": None,
                "initial_parameters": _audit_parameters(
                    _fwhm_to_sigma_parameters(attempt_parameters, choice, width_indices)
                    if fwhm_mode else attempt_parameters
                ),
                "final_parameters": _audit_parameters(
                    None,
                    reason="solver_not_completed",
                ),
                "warm": None,
                "full": None,
            }
            try:
                parameters, covariance = curve_fit(
                    model,
                    x,
                    y,
                    p0=attempt_parameters,
                    bounds=(lower, upper),
                    maxfev=self.fit_maxfev,
                    sigma=sigma,
                    absolute_sigma=True,
                    jac=jacobian,
                    ftol=self.fit_tolerance,
                    xtol=self.fit_tolerance,
                    gtol=self.fit_tolerance,
                )
                covariance_value = np.asarray(covariance, dtype=float)
                if not fwhm_mode and self.policy != LEGACY_FIT_POLICY:
                    covariance_value = _validated_covariance_matrix(covariance_value)
                if self.covariance_conditioning == "column_scaled":
                    derivatives = jacobian(x, *parameters) / sigma[:, None]
                    covariance_value, _ = _validated_covariance_from_normal(
                        derivatives.T @ derivatives,
                        conditioning=self.covariance_conditioning,
                    )
                if fwhm_mode:
                    if covariance_value is not None:
                        covariance_value = _validated_covariance_matrix(
                            _fwhm_covariance_to_sigma(
                                covariance_value, parameters, choice, width_indices,
                            )
                        )
                    parameters = _fwhm_to_sigma_parameters(parameters, choice, width_indices)
                ordered_parameters, ordered_covariance = self._sort_components(
                    np.asarray(parameters, dtype=float),
                    covariance_value,
                    choice,
                )
                prediction = composite_pseudo_voigt(
                    x,
                    ordered_parameters,
                    family=choice.family,
                    component_count=choice.component_count,
                )
                neg2_log_likelihood, _, _, _ = (
                    estimated_noise_information_criteria(
                        y,
                        prediction,
                        sigma,
                        len(parameter_names),
                    )
                )
                fwhm_values = self._parameter_fwhm(
                    ordered_parameters,
                    choice,
                )
                if (
                    np.all(np.isfinite(ordered_parameters))
                    and (self.policy != LEGACY_FIT_POLICY or (
                        ordered_covariance is not None and np.all(np.isfinite(ordered_covariance))
                    ))
                    and np.all(np.isfinite(prediction))
                    and np.isfinite(neg2_log_likelihood)
                    and all(np.isfinite(value) for value in fwhm_values)
                ):
                    if self.policy == LEGACY_FIT_POLICY:
                        attempts.append(_ConvergedAttempt(
                            ordered_parameters, ordered_covariance, prediction,
                            neg2_log_likelihood, fwhm_values,
                        ))
                    else:
                        retain(np.asarray(parameters, dtype=float), prediction,
                               covariance=covariance_value, budget_limited=False)
                    event["final_parameters"] = _audit_parameters(ordered_parameters)
                else:
                    event["final_parameters"] = _audit_parameters(
                        None,
                        reason="nonfinite_fit_output",
                    )
                    event["full"] = _audit_solver_outcome(
                        None,
                        phase="full",
                        objective_context="independent_native_grid",
                        max_nfev=self.fit_maxfev,
                        executed=True,
                        nonfinite_reason="nonfinite_fit_output",
                    )
            except CancelledError:
                raise
            except (
                RuntimeError,
                ValueError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                event["full"] = _audit_solver_outcome(
                    None,
                    phase="full",
                    objective_context="independent_native_grid",
                    max_nfev=self.fit_maxfev,
                    executed=True,
                    exception=exc,
                )
                event["final_parameters"] = _audit_parameters(
                    None,
                    reason="solver_exception",
                )
                expected_failures.append(
                    (
                        type(exc).__name__,
                        " ".join(str(exc).split())[:240],
                    )
                )
            if (
                self.policy == STAGED_FIT_POLICY
                and best_vector is not None
                and best_prediction is not None
            ):
                sorted_vector, sorted_covariance = self._sort_components(
                    best_vector, best_covariance, choice,
                )
                fwhm_values = self._parameter_fwhm(sorted_vector, choice)
                neg2_log_likelihood, _, _, _ = estimated_noise_information_criteria(
                    y,
                    best_prediction,
                    sigma,
                    len(parameter_names),
                )
                if (
                    np.all(np.isfinite(sorted_vector))
                    and np.all(np.isfinite(best_prediction))
                    and np.isfinite(neg2_log_likelihood)
                    and all(np.isfinite(value) for value in fwhm_values)
                ):
                    retained_attempt = _ConvergedAttempt(
                        sorted_vector,
                        sorted_covariance,
                        best_prediction,
                        neg2_log_likelihood,
                        fwhm_values,
                        best_budget_limited,
                    )
                    attempts.append(retained_attempt)
                    event["final_parameters"] = _audit_parameters(
                        retained_attempt.parameters
                    )
            if event["full"] is None:
                event["full"] = _audit_solver_outcome(
                    None,
                    phase="full",
                    objective_context="independent_native_grid",
                    max_nfev=self.fit_maxfev,
                    executed=True,
                    nonfinite_reason=(
                        None
                        if event["final_parameters"]["availability"] == "available"
                        else "nonfinite_fit_output"
                    ),
                )
            events = record_audit["events"]
            if isinstance(events, list):
                events.append(event)
            if cancel_check is not None:
                cancel_check()

        if not attempts:
            events = record_audit["events"]
            record_audit["rounds"] = [{
                "round": 1,
                "requested_start_count": int(self.fit_attempts),
                "evaluation_budget": int(self.fit_maxfev),
                "solver_call_count": len(events) if isinstance(events, list) else 0,
                "reused_warm_result_count": 0,
                "eligibility": {
                    "scope": "record_aggregate",
                    "eligible": None,
                    "fit_status": "fit_failed",
                    "rejection_reasons": [],
                    **({"warning_codes": []} if self.policy == STAGED_FIT_POLICY else {}),
                },
                "events": list(events) if isinstance(events, list) else [],
            }]
            counts: dict[tuple[str, str], int] = {}
            for failure in expected_failures:
                counts[failure] = counts.get(failure, 0) + 1
            failure_summary = "; ".join(
                f"{name}({count}): {message or 'no detail'}"
                for (name, message), count in list(counts.items())[:3]
            )
            error = "No finite multi-start fit converged."
            if failure_summary:
                error = f"{error} Attempt failures: {failure_summary}"
            result = self._failure_result(
                inputs,
                index,
                choice,
                error,
            )
            return _RecordFitDetails(result, (), first_difference_mad_sigma(y), None, (), ())

        best = min(attempts, key=lambda item: item.neg2_log_likelihood)
        if self.policy == STAGED_FIT_POLICY and best.budget_limited:
            try:
                optimizer_parameters = (
                    _sigma_to_fwhm_parameters(best.parameters, choice, width_indices)
                    if fwhm_mode else best.parameters
                )
                derivatives = jacobian(x, *optimizer_parameters) / sigma[:, None]
                covariance, _ = _validated_covariance_from_normal(
                    derivatives.T @ derivatives,
                    conditioning=self.covariance_conditioning,
                )
                if fwhm_mode and covariance is not None:
                    covariance = _validated_covariance_matrix(
                        _fwhm_covariance_to_sigma(covariance, optimizer_parameters, choice, width_indices)
                    )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                covariance = None
            best = replace(best, covariance=covariance)
        neg2_log_likelihood, aic, aicc, bic = (
            estimated_noise_information_criteria(
                y,
                best.prediction,
                sigma,
                len(parameter_names),
            )
        )
        residual_values = y - best.prediction
        residual_detection_values = residual_values.copy()
        roundoff_limit = (
            64.0
            * np.finfo(np.float64).eps
            * max(
                1.0,
                float(np.max(np.abs(y))),
                float(np.max(np.abs(best.prediction))),
            )
        )
        residual_detection_values[
            np.abs(residual_detection_values) <= roundoff_limit
        ] = 0.0
        if cancel_check is not None:
            cancel_check()
        unresolved_count = _count_unresolved_residual_peaks(
            x,
            residual_detection_values,
            self.profile,
        )
        residual = standardized_residual_diagnostics(
            y,
            best.prediction,
            sigma,
            unresolved_peak_count=unresolved_count,
        )
        if cancel_check is not None:
            cancel_check()

        rmse = float(np.sqrt(np.mean(residual_values**2)))
        denominator = float(np.sum((y - np.mean(y)) ** 2))
        r2_like = (
            1.0
            if denominator <= 0.0 and rmse <= 1e-12
            else (
                0.0
                if denominator <= 0.0
                else 1.0
                - float(np.sum(residual_values**2) / denominator)
            )
        )
        dof = int(y.size - len(parameter_names))
        reduced_chi2 = (
            float(np.sum(((y - best.prediction) / sigma) ** 2) / dof)
            if dof > 0
            else None
        )
        result = FitResult(
            filepath=inputs.filepaths[index],
            region_id=self.region.region_id,
            region_bounds_cm1=self.region.bounds_cm1,
            model_family=choice.family,
            components=self._components(
                best.parameters,
                best.covariance,
                choice,
                inputs,
            ),
            parameter_order=parameter_names,
            covariance=best.covariance,
            success=True,
            error=None,
            warnings=(
                (("budget_limited_best_finite",) if best.budget_limited else ())
                + (("covariance_unavailable",) if best.covariance is None else ())
            ) if self.policy == STAGED_FIT_POLICY else (),
            rmse=rmse,
            r2_like=r2_like,
            reduced_chi2=reduced_chi2,
            neg2_log_likelihood=neg2_log_likelihood,
            aic=aic,
            aicc=aicc,
            bic=bic,
            baseline_provenance=inputs.baseline_provenance,
            likelihood=inputs.likelihood,
            x_roi=x,
            y_roi=y,
            fitted_y=best.prediction,
            x_corrected=x_full,
            y_corrected=y_full,
            sigma=sigma,
            fit_mask=mask,
            baseline=np.asarray(inputs.baseline_values[index], dtype=float),
        )

        block_size = (
            5 if choice.family == "asymmetric_pseudo_voigt" else 4
        )
        center_spans = tuple(
            float(
                np.ptp(
                    [
                        attempt.parameters[
                            component * block_size + 1
                        ]
                        for attempt in attempts
                    ]
                )
            )
            for component in range(choice.component_count)
        )
        fwhm_relative_spans: list[float] = []
        for component in range(choice.component_count):
            values = np.asarray(
                [
                    attempt.fwhm_cm1[component]
                    for attempt in attempts
                ],
                dtype=float,
            )
            denominator = max(
                abs(float(np.median(values))),
                np.finfo(np.float64).eps,
            )
            fwhm_relative_spans.append(float(np.ptp(values) / denominator))
        events = record_audit["events"]
        record_audit["rounds"] = [{
            "round": 1,
            "requested_start_count": int(self.fit_attempts),
            "evaluation_budget": int(self.fit_maxfev),
            "solver_call_count": len(events) if isinstance(events, list) else 0,
            "reused_warm_result_count": 0,
            "eligibility": {
                "scope": "record_aggregate",
                "eligible": None,
                "fit_status": "fit_success",
                "rejection_reasons": [],
                **({"warning_codes": []} if self.policy == STAGED_FIT_POLICY else {}),
            },
            "events": list(events) if isinstance(events, list) else [],
        }]
        detail = _RecordFitDetails(
            result=result,
            attempts=tuple(attempts),
            robust_noise_sigma=first_difference_mad_sigma(y),
            residual=residual,
            center_spans_cm1=center_spans,
            fwhm_relative_spans=tuple(fwhm_relative_spans),
        )
        if self.policy == STAGED_FIT_POLICY:
            single = replace(inputs, **{
                name: (getattr(inputs, name)[index],) for name in (
                    "record_ids", "filepaths", "x_values", "corrected_y_values",
                    "fit_masks", "sigma_values", "baseline_values",
                )
            })
            assessment = assess_model_eligibility(
                _alternative_evidence(single, choice, (detail,)), self.region, self.profile,
            )
            result.warnings = tuple(dict.fromkeys(result.warnings + assessment.warning_codes))
            round_rows = record_audit["rounds"]
            if isinstance(round_rows, list) and round_rows:
                round_rows[0]["eligibility"]["warning_codes"] = list(result.warnings)
        return detail


def _worst_covariance(
    details: tuple[_RecordFitDetails, ...],
) -> np.ndarray | None:
    covariances = [
        item.result.covariance
        for item in details
        if item.result.covariance is not None
    ]
    if len(covariances) != len(details) or not covariances:
        return None

    def condition(covariance: np.ndarray) -> float:
        if (
            covariance.ndim != 2
            or covariance.shape[0] != covariance.shape[1]
            or not np.all(np.isfinite(covariance))
        ):
            return float("inf")
        try:
            return float(np.linalg.cond(covariance))
        except np.linalg.LinAlgError:
            return float("inf")

    return max(covariances, key=condition)


_ORDER_FREE_SUM_RESCALE = 2.0**64


def _order_free_sum(values: Iterable[float]) -> float:
    """Exactly rounded sum, so the result cannot depend on the order of terms.

    Record and matrix order follow file paths; the staged policy pools its
    likelihood and chi-square terms with this sum. Overflow and inf - inf keep
    the IEEE outcome a running sum would report instead of raising.
    """
    terms = [float(value) for value in values]
    non_finite = [term for term in terms if not np.isfinite(term)]
    if non_finite:
        # inf, -inf and nan decide the IEEE outcome on their own.
        return float(sum(non_finite))
    try:
        return fsum(terms)
    except OverflowError:
        # Dividing by a power of two is exact for normal terms, so the scaled
        # exact sum keeps both its sign and its order-freedom.
        return (
            fsum(term / _ORDER_FREE_SUM_RESCALE for term in terms)
            * _ORDER_FREE_SUM_RESCALE
        )


def _alternative_evidence(
    inputs: RegionModelInput,
    choice: ModelChoice,
    details: tuple[_RecordFitDetails, ...],
    *,
    policy: str = STAGED_FIT_POLICY,
) -> AlternativeFitEvidence:
    results = tuple(item.result for item in details)
    complete = len(results) == len(inputs.record_ids) and all(
        item.success for item in results
    )
    finite = complete and all(
        (policy != LEGACY_FIT_POLICY or (
            result.covariance is not None and np.all(np.isfinite(result.covariance))
        ))
        and result.fitted_y is not None
        and np.all(np.isfinite(result.fitted_y))
        and result.neg2_log_likelihood is not None
        and np.isfinite(result.neg2_log_likelihood)
        and all(
            np.isfinite(value)
            for component in result.components
            for value in (*component_parameters(component, result.model_family), component.fwhm_cm1)
        )
        for result in results
    )
    components = tuple(
        component
        for result in results
        if result.success
        for component in result.components
    )
    neg2_log_likelihood = float("nan")
    if complete:
        neg2_terms = [
            float(result.neg2_log_likelihood)
            for result in results
            if result.neg2_log_likelihood is not None
        ]
        # Records arrive in path order; legacy keeps its archived sum.
        neg2_log_likelihood = float(
            sum(neg2_terms)
            if policy == LEGACY_FIT_POLICY
            else _order_free_sum(neg2_terms)
        )
    count = choice.component_count
    center_spans = tuple(
        max(
            (
                item.center_spans_cm1[component]
                for item in details
                if len(item.center_spans_cm1) == count
            ),
            default=float("inf"),
        )
        for component in range(count)
    )
    fwhm_spans = tuple(
        max(
            (
                item.fwhm_relative_spans[component]
                for item in details
                if len(item.fwhm_relative_spans) == count
            ),
            default=float("inf"),
        )
        for component in range(count)
    )
    residuals = tuple(
        item.residual
        for item in details
        if item.residual is not None
    )
    n_points = sum(
        int(np.count_nonzero(mask))
        for mask in inputs.fit_masks
    )
    n_parameters = (
        len(component_parameter_names(choice.family, count))
        * len(inputs.record_ids)
    )
    chi2_value: float | None = None
    chi2_dof: int | None = None
    is_flank_ar1 = inputs.noise_model == "flank_ar1_profile"
    if complete:
        pooled = 0.0
        record_chi2_terms: list[float] = []
        obs_chunks: list[np.ndarray] = []
        pred_chunks: list[np.ndarray] = []
        sig_chunks: list[np.ndarray] = []
        rho_chunks: list[float] = []
        valid_operands = True
        for index, result in enumerate(results):
            if (
                result.y_roi is None
                or result.fitted_y is None
                or result.sigma is None
            ):
                valid_operands = False
                break
            observed = np.asarray(result.y_roi, dtype=float)
            prediction = np.asarray(result.fitted_y, dtype=float)
            sigma = np.asarray(result.sigma, dtype=float)
            if (
                observed.ndim != 1
                or observed.shape != prediction.shape
                or observed.shape != sigma.shape
                or observed.size == 0
                or not np.all(np.isfinite(observed))
                or not np.all(np.isfinite(prediction))
                or not np.all(np.isfinite(sigma))
                or np.any(sigma <= 0.0)
            ):
                valid_operands = False
                break
            record_chi2_terms.append(float(
                np.sum(((observed - prediction) / sigma) ** 2)
            ))
            if is_flank_ar1:
                obs_chunks.append(observed)
                pred_chunks.append(prediction)
                sig_chunks.append(sigma)
                rho_chunks.append(
                    inputs.ar1_rhos[index]
                    if index < len(inputs.ar1_rhos)
                    else 0.0
                )
        if policy == LEGACY_FIT_POLICY:
            for term in record_chi2_terms:
                pooled += term
        else:
            # Per-record terms keep one-record evidence bit-identical while the
            # pooled value no longer follows the path order of the records.
            pooled = _order_free_sum(record_chi2_terms)
        degrees_of_freedom = n_points - n_parameters
        if (
            valid_operands
            and np.isfinite(pooled)
            and pooled >= 0.0
            and degrees_of_freedom > 0
        ):
            chi2_value = pooled
            chi2_dof = degrees_of_freedom
        if is_flank_ar1:
            if valid_operands and obs_chunks:
                neg2_log_likelihood, _, _, _ = profile_ar1_information_criteria(
                    obs_chunks,
                    pred_chunks,
                    sig_chunks,
                    n_parameters,
                    rho_chunks,
                )
            else:
                neg2_log_likelihood = float("nan")
    elif is_flank_ar1:
        neg2_log_likelihood = float("nan")

    return AlternativeFitEvidence(
        choice=choice,
        record_count=len(inputs.record_ids),
        n_points=n_points,
        n_parameters=n_parameters,
        neg2_log_likelihood=neg2_log_likelihood,
        chi2=chi2_value,
        chi2_dof=chi2_dof,
        all_fits_complete=complete,
        all_values_finite=finite,
        component_heights=tuple(item.height for item in components),
        component_noise_sigmas=tuple(
            item.robust_noise_sigma
            for item in details
            if item.result.success
            for _ in item.result.components
        ),
        component_centers=tuple(item.center_cm1 for item in components),
        component_fwhm_cm1=tuple(item.fwhm_cm1 for item in components),
        robust_noise_sigma=max(
            (item.robust_noise_sigma for item in details),
            default=float(np.finfo(np.float64).eps),
        ),
        covariance=_worst_covariance(details),
        converged_start_count=min(
            (len(item.attempts) for item in details),
            default=0,
        ),
        center_spans_cm1=center_spans,
        fwhm_relative_spans=fwhm_spans,
        residuals=residuals,
        selected_candidate_flags=_ordered_flags(
            inputs.selected_candidates
        ),
        row_labels=(
            tuple(
                os.path.basename(str(path)) or str(record_id)
                for record_id, path, result in zip(
                    inputs.record_ids, inputs.filepaths, results
                )
                if result.success
            )
            if len(results) == len(inputs.record_ids)
            else ()
        ),
        profile_scale_parameter=is_flank_ar1,
    )


def _block_diagonal_covariance(
    values: tuple[np.ndarray, ...],
) -> np.ndarray | None:
    if not values:
        return None
    size = sum(value.shape[0] for value in values)
    combined = np.zeros((size, size), dtype=float)
    offset = 0
    for value in values:
        if value.ndim != 2 or value.shape[0] != value.shape[1]:
            return None
        stop = offset + value.shape[0]
        combined[offset:stop, offset:stop] = value
        offset = stop
    return combined


def _pooled_global_assessment(
    inputs: RegionModelInput,
    region: SelectedRegion,
    profile: AcquisitionProfile,
    choice: ModelChoice,
    matrix_runs: tuple[
        tuple[
            VoltageSetMatrix,
            tuple[FitResult, ...],
            MatrixFitProvenance,
            Mapping[str, object],
        ],
        ...,
    ],
    *,
    policy: str = STAGED_FIT_POLICY,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
) -> tuple[ModelAssessment, bool]:
    objective_record_count = sum(
        row.row_status in ("included_global", "duplicate_replicate")
        for matrix, _, _, _ in matrix_runs
        for row in matrix.rows
    )
    q_family = len(component_fields(choice.family)) - 2
    parameter_count = sum(
        (2 * choice.component_count + BACKGROUND_MODES.index(
            str(diagnostics.get("residual_background_mode", DEFAULT_RESIDUAL_BACKGROUND))
        )) * sum(
            row.row_status in ("included_global", "duplicate_replicate")
            for row in matrix.rows
        )
        + q_family * choice.component_count
        for matrix, _, _, diagnostics in matrix_runs
    )
    complete = bool(matrix_runs) and all(
        provenance.fit_status == "fit_success"
        and len(results)
        == sum(
            row.row_status in ("included_global", "duplicate_replicate")
            for row in matrix.rows
        )
        and all(result.success for result in results)
        and all(
            result.neg2_log_likelihood is not None
            and np.isfinite(result.neg2_log_likelihood)
            and (policy == LEGACY_FIT_POLICY or result.fitted_y is not None)
            and (policy != LEGACY_FIT_POLICY or all(
                value is not None and np.isfinite(float(value))
                for value in (result.aic, result.aicc, result.bic)
            ))
            for result in results
        )
        for matrix, results, provenance, _ in matrix_runs
    )
    observed_chunks: list[np.ndarray] = []
    prediction_chunks: list[np.ndarray] = []
    sigma_chunks: list[np.ndarray] = []
    rho_chunks: list[float] = []
    residuals: list[ResidualDiagnostics] = []
    components: list[PeakComponentFit] = []
    component_noise_sigmas: list[float] = []
    row_labels: list[str] = []
    is_flank_ar1 = inputs.noise_model == "flank_ar1_profile"
    rho_by_record = (
        {
            record_id: (inputs.ar1_rhos[index] if index < len(inputs.ar1_rhos) else 0.0)
            for index, record_id in enumerate(inputs.record_ids)
        }
        if is_flank_ar1
        else {}
    )
    if complete:
        for matrix, results, _, _ in matrix_runs:
            objective_row_indices = tuple(
                index
                for index, row in enumerate(matrix.rows)
                if row.row_status in ("included_global", "duplicate_replicate")
            )
            for matrix_row_index, result in zip(
                objective_row_indices, results, strict=True
            ):
                if result.y_roi is None or result.fitted_y is None or result.sigma is None:
                    complete = False
                    break
                observed = np.asarray(result.y_roi, dtype=float)
                prediction = np.asarray(result.fitted_y, dtype=float)
                sigma = np.asarray(result.sigma, dtype=float)
                if (
                    observed.ndim != 1
                    or observed.shape != prediction.shape
                    or observed.shape != sigma.shape
                    or observed.size == 0
                    or not np.all(np.isfinite(observed))
                    or not np.all(np.isfinite(prediction))
                    or not np.all(np.isfinite(sigma))
                    or np.any(sigma <= 0.0)
                ):
                    complete = False
                    break
                active = matrix.active_mask[matrix_row_index]
                if (
                    result.x_roi is None
                    or not np.array_equal(
                        np.asarray(result.x_roi, dtype=float),
                        matrix.x[matrix_row_index, active],
                    )
                    or not np.array_equal(
                        observed,
                        matrix.y[matrix_row_index, active],
                    )
                    or not np.array_equal(
                        sigma,
                        matrix.sigma[matrix_row_index, active],
                    )
                ):
                    complete = False
                    break
                observed_chunks.append(observed)
                prediction_chunks.append(prediction)
                sigma_chunks.append(sigma)
                residuals.append(
                    standardized_residual_diagnostics(
                        observed, prediction, sigma
                    )
                )
                noise = max(
                    first_difference_mad_sigma(observed),
                    float(np.finfo(np.float64).eps),
                )
                components.extend(result.components)
                component_noise_sigmas.extend(
                    noise for _ in result.components
                )
                matrix_row = matrix.rows[matrix_row_index]
                row_labels.append(f"{matrix_row.spot_id} · {matrix_row.voltage:g} V")
                if is_flank_ar1:
                    rho_chunks.append(rho_by_record.get(matrix_row.record_id, 0.0))
            if not complete:
                break
    n_points = sum(chunk.size for chunk in observed_chunks) if complete else 0
    neg2_log_likelihood = float("nan")
    chi2: float | None = None
    chi2_dof: int | None = None
    if complete and observed_chunks:
        observed = np.concatenate(observed_chunks)
        prediction = np.concatenate(prediction_chunks)
        sigma = np.concatenate(sigma_chunks)
        standardized = (observed - prediction) / sigma
        if policy == LEGACY_FIT_POLICY:
            chi2 = float(standardized @ standardized)
            neg2_log_likelihood = float(
                np.sum(
                    standardized**2
                    + 2.0 * np.log(sigma)
                    + np.log(2.0 * np.pi)
                )
            )
        else:
            # Runs follow (canonical_parent, matrix_id) order, which moves with
            # parent folders. Exactly rounded sums of the elementwise terms do
            # not depend on the concatenation order.
            squared = standardized**2
            chi2 = _order_free_sum(squared.tolist())
            if is_flank_ar1:
                neg2_log_likelihood, _, _, _ = profile_ar1_information_criteria(
                    observed_chunks,
                    prediction_chunks,
                    sigma_chunks,
                    parameter_count,
                    rho_chunks,
                )
            else:
                neg2_log_likelihood = _order_free_sum(
                    (squared + 2.0 * np.log(sigma) + np.log(2.0 * np.pi)).tolist()
                )
        degrees_of_freedom = n_points - parameter_count
        chi2_dof = degrees_of_freedom if degrees_of_freedom > 0 else None
    covariance_values = tuple(
        provenance.center_covariance.values
        for _, _, provenance, _ in matrix_runs
        if provenance.center_covariance is not None
    )
    covariance = (
        _block_diagonal_covariance(covariance_values)
        if len(covariance_values) == len(matrix_runs)
        else None
    )
    successful_start_counts = tuple(
        int(diagnostics.get(
            "common_basin_start_count",
            diagnostics.get("successful_full_grid_attempt_count", 0),
        ))
        for _, _, _, diagnostics in matrix_runs
    )
    center_spans = tuple(
        max(
            (
                float(tuple(diagnostics.get("center_spans_cm1", ()))[component])
                for _, _, _, diagnostics in matrix_runs
                if len(tuple(diagnostics.get("center_spans_cm1", ())))
                == choice.component_count
            ),
            default=float("inf"),
        )
        for component in range(choice.component_count)
    )
    fwhm_spans = tuple(
        max(
            (
                float(tuple(diagnostics.get("fwhm_relative_spans", ()))[component])
                for _, _, _, diagnostics in matrix_runs
                if len(tuple(diagnostics.get("fwhm_relative_spans", ())))
                == choice.component_count
            ),
            default=float("inf"),
        )
        for component in range(choice.component_count)
    )
    evidence = AlternativeFitEvidence(
        choice=choice,
        record_count=objective_record_count,
        n_points=n_points,
        n_parameters=parameter_count,
        neg2_log_likelihood=neg2_log_likelihood,
        chi2=chi2,
        chi2_dof=chi2_dof,
        all_fits_complete=complete,
        all_values_finite=complete
        and (policy != LEGACY_FIT_POLICY or (
            covariance is not None and np.all(np.isfinite(covariance))
        ))
        and all(
            np.isfinite(value)
            for component in components
            for value in (*component_parameters(component, choice.family), component.fwhm_cm1)
        ),
        component_heights=tuple(component.height for component in components),
        component_noise_sigmas=tuple(component_noise_sigmas),
        component_centers=tuple(component.center_cm1 for component in components),
        component_fwhm_cm1=tuple(component.fwhm_cm1 for component in components),
        robust_noise_sigma=max(
            component_noise_sigmas,
            default=float(np.finfo(np.float64).eps),
        ),
        covariance=covariance,
        converged_start_count=min(successful_start_counts, default=0),
        center_spans_cm1=center_spans,
        fwhm_relative_spans=fwhm_spans,
        residuals=tuple(residuals),
        selected_candidate_flags=_ordered_flags(inputs.selected_candidates),
        row_labels=tuple(row_labels),
        profile_scale_parameter=is_flank_ar1,
    )
    assessment = assess_model_eligibility(
        evidence,
        region,
        profile,
        policy=policy,
        covariance_conditioning=covariance_conditioning,
    )
    additional_rejections: list[str] = []
    if not complete:
        additional_rejections.append("matrix_fit_failed")
    if any(
        any(
            not str(bound.get("parameter_name", "")).endswith(".eta")
            for bound in diagnostics.get("active_bounds", ())
        )
        for _, _, _, diagnostics in matrix_runs
    ):
        additional_rejections.append("active_parameter_bound")
    if any(
        bool(diagnostics.get("component_identity_ambiguous"))
        for _, _, _, diagnostics in matrix_runs
    ):
        additional_rejections.append("component_identity_ambiguous")
    if any(
        bool(diagnostics.get("hard_separation_failure"))
        for _, _, _, diagnostics in matrix_runs
    ):
        additional_rejections.append("insufficient_component_separation")
    if any(
        bool(diagnostics.get("stronger_unconverged_start"))
        for _, _, _, diagnostics in matrix_runs
    ):
        additional_rejections.append("multi_start_no_common_basin")
    if additional_rejections:
        if policy == LEGACY_FIT_POLICY:
            rejection_reasons = tuple(dict.fromkeys(assessment.rejection_reasons + tuple(additional_rejections)))
            assessment = replace(assessment, eligible=False, rejection_reasons=rejection_reasons)
        else:
            bound_evidence = tuple(
                item
                for matrix, _, _, diagnostics in matrix_runs
                for item in _active_bound_warning_evidence(
                    tuple(diagnostics.get("active_bounds", ())),  # type: ignore[arg-type]
                    matrix.rows[0].spot_id if matrix.rows else "matrix",
                )
            )
            assessment = replace(
                assessment,
                warning_codes=tuple(dict.fromkeys(
                    assessment.warning_codes + tuple(additional_rejections))),
                warning_evidence=assessment.warning_evidence + bound_evidence,
            )
    fitted = complete if policy == LEGACY_FIT_POLICY else any(
        result.success for _, results, _, _ in matrix_runs for result in results
    )
    assessment = replace(
        assessment,
        eligible=fitted if policy == STAGED_FIT_POLICY else assessment.eligible,
        fit_status="fit_success" if fitted else "fit_failed",
        matrix_fit_provenance=tuple(
            provenance for _, _, provenance, _ in matrix_runs
        ),
    )
    near_crossing = fitted and any(
        bool(diagnostics.get("near_crossing_warning"))
        for _, _, _, diagnostics in matrix_runs
    )
    return assessment, near_crossing


def _component_identity_is_ambiguous(
    details: tuple[_RecordFitDetails, ...],
    choice: ModelChoice,
) -> bool:
    orders = tuple(
        tuple(component.candidate_id for component in item.result.components)
        for item in details
        if item.result.success
    )
    return bool(orders) and any(order != orders[0] for order in orders[1:])


def _baseline_provenance_is_nonconverged(value: object) -> bool:
    def thaw(item: object) -> object:
        if isinstance(item, tuple):
            if all(
                isinstance(entry, tuple)
                and len(entry) == 2
                and isinstance(entry[0], str)
                for entry in item
            ):
                return {entry[0]: thaw(entry[1]) for entry in item}
            return [thaw(entry) for entry in item]
        return item

    provenance = thaw(value)
    if not isinstance(provenance, dict):
        return False
    records = provenance.get("records")
    if not isinstance(records, list):
        return False
    for record in records:
        if not isinstance(record, dict):
            continue
        provider_nonconverged = (
            record.get("converged") is False
            or record.get("termination") == "iteration_limit"
        )
        if not provider_nonconverged:
            continue
        diagnostics = record.get("diagnostics")
        stability = diagnostics.get("output_stability") if isinstance(diagnostics, dict) else None
        if (
            record.get("termination") == "iteration_limit"
            and isinstance(stability, dict)
            and stability.get("passed") is True
        ):
            continue
        return True
    return False


def assess_region_models(
    inputs: RegionModelInput,
    region: SelectedRegion,
    profile: AcquisitionProfile,
    *,
    fit_attempts: int = 6,
    fit_maxfev: int = 6000,
    fit_tolerance: float = 1e-12,
    random_seed: int = 0,
    legacy_component_count: int | None = None,
    records_by_id: Mapping[str, SpectralRecord] | None = None,
    cancel_check: CancelCheck | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    assessment_max_rounds: int = GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    optimization_audit: dict[str, dict[str, dict[str, object]]] | None = None,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    max_workers: int = 1,
) -> ComponentRecommendation:
    """Compare model families for counts 1..N in the selected candidate pool.

    With ``records_by_id``, each voltage matrix uses at most the configured
    ``assessment_max_rounds`` scientific-gated optimization rounds. Native
    inputs, eligibility thresholds, and accumulated competitive
    minima remain unchanged by retrying. Every requested model is compared;
    the first eligible model is not automatically the recommendation.
    An explicit legacy count restricts this search to that count.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer.")
    if cancel_check is not None:
        cancel_check()
    assessment_operation, choices, policy_rationale = (
        assessment_policy_for_selected_peaks(
            region,
            legacy_component_count=legacy_component_count,
            policy=policy,
        )
    )
    if assessment_operation != "ready":
        return ComponentRecommendation(
            region_id=region.region_id,
            status="no_eligible_model" if policy == LEGACY_FIT_POLICY else "fit_failed",
            recommendation=None,
            assessments=(),
            rationale=policy_rationale,
            assessment_operation=assessment_operation,
        )
    fitter = StagedRegionFitter(
        region,
        profile,
        fit_attempts=fit_attempts,
        fit_maxfev=fit_maxfev,
        fit_tolerance=fit_tolerance,
        random_seed=random_seed,
        assessment_max_rounds=assessment_max_rounds,
        policy=policy,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
    )
    assessments: list[ModelAssessment] = []
    identity_ambiguous = False
    completed = 0
    total = len(inputs.record_ids) * len(choices)
    progress_lock = threading.Lock()

    def emit_progress() -> None:
        nonlocal completed
        with progress_lock:
            completed += 1
            current = completed
        if progress_callback is not None:
            progress_callback(current, total)

    if records_by_id is not None:
        matrices, eligible_matrices, assessment_input_sha256 = (
            build_region_assessment_scope(
                region,
                inputs,
                profile,
                records_by_id,
                random_seed=random_seed,
                fit_attempts=fit_attempts,
                fit_tolerance=fit_tolerance,
                fit_maxfev=fit_maxfev,
                assessment_max_rounds=assessment_max_rounds,
                policy=policy,
                voltage_solver=voltage_solver,
                covariance_conditioning=covariance_conditioning,
                width_parametrization=width_parametrization,
            )
        )
        pooled_assessments: list[ModelAssessment] = []
        near_crossing_warning = False
        has_integrity_error = any(
            matrix.status == "input_integrity_error" for matrix in matrices
        )
        if policy == STAGED_FIT_POLICY and not eligible_matrices and not has_integrity_error:
            # A single-voltage cohort is fitted by the same independent solver
            # as final per-record routing, not by a separate CPA fallback.
            for choice in choices:
                _, details = fitter._fit_choice(
                    inputs, choice, cancel_check=cancel_check,
                    progress_callback=emit_progress,
                )
                if optimization_audit is not None:
                    optimization_audit.setdefault(
                        f"{choice.family}_{choice.component_count}", {}
                    )["record_runs"] = [dict(item) for item in fitter._last_record_audits]
                evidence = _alternative_evidence(inputs, choice, details)
                fitted = any(item.result.success for item in details)
                assessments.append(replace(
                    assess_model_eligibility(
                        evidence,
                        region,
                        profile,
                        policy=policy,
                        covariance_conditioning=covariance_conditioning,
                    ),
                    eligible=fitted, fit_status="fit_success" if fitted else "fit_failed",
                ))
                identity_ambiguous |= _component_identity_is_ambiguous(details, choice)
            return replace(
                recommend_region_model(
                    region.region_id, tuple(assessments),
                    baseline_sensitive=any(
                        "baseline_sensitive" in candidate.flags
                        for candidate in inputs.selected_candidates
                    ) or _baseline_provenance_is_nonconverged(inputs.baseline_provenance),
                    component_identity_ambiguous=identity_ambiguous,
                ),
                assessment_input_sha256=assessment_input_sha256,
            )

        def _evaluate_global_choice(
            choice: ModelChoice, *, isolated: bool,
        ) -> tuple[str, dict[str, dict[str, object]] | None, ModelAssessment, bool]:
            choice_id = f"{choice.family}_{choice.component_count}"
            choice_fitter = (
                StagedRegionFitter(
                    region,
                    profile,
                    fit_attempts=fit_attempts,
                    fit_maxfev=fit_maxfev,
                    fit_tolerance=fit_tolerance,
                    random_seed=random_seed,
                    assessment_max_rounds=assessment_max_rounds,
                    policy=policy,
                    voltage_solver=voltage_solver,
                    covariance_conditioning=covariance_conditioning,
                    width_parametrization=width_parametrization,
                )
                if isolated
                else fitter
            )
            local_audit: dict[str, dict[str, object]] | None = (
                {} if optimization_audit is not None else None
            )
            matrix_runs: list[
                tuple[
                    VoltageSetMatrix,
                    tuple[FitResult, ...],
                    MatrixFitProvenance,
                    Mapping[str, object],
                ]
            ] = []
            if not has_integrity_error:
                for matrix in eligible_matrices:
                    if cancel_check is not None:
                        cancel_check()
                    try:
                        results, provenance = choice_fitter.fit_voltage_matrix(
                            matrix,
                            inputs,
                            choice,
                            assessment_matrices=matrices,
                            cancel_check=cancel_check,
                        )
                        diagnostics = dict(
                            getattr(choice_fitter, "_last_voltage_fit_diagnostics", {})
                        )
                        if local_audit is not None:
                            entry = {
                                "fit_status": provenance.fit_status,
                                "optimization_rounds": diagnostics.get(
                                    "optimization_rounds"
                                ),
                                "optimization_termination": diagnostics.get(
                                    "optimization_termination"
                                ),
                                "optimization_round_history": diagnostics.get(
                                    "optimization_round_history", []
                                ),
                            }
                            matrix_audit = diagnostics.get("optimization_audit")
                            if isinstance(matrix_audit, Mapping):
                                entry["optimization_audit"] = {
                                    str(key): value
                                    for key, value in matrix_audit.items()
                                }
                            local_audit[matrix.matrix_id] = entry
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        results = ()
                        provenance = MatrixFitProvenance(
                            matrix.matrix_id,
                            matrix.matrix_input_sha256,
                            assessment_input_sha256,
                            choice_id,
                            "fit_failed",
                            "ambiguous" if policy == LEGACY_FIT_POLICY else "fit_failed",
                            tuple(
                                row.identity
                                for row in matrix.rows
                                if row.row_status
                                in ("included_global", "duplicate_replicate")
                            ),
                            None,
                            None,
                            None,
                            False,
                        )
                        diagnostics = {
                            "fit_exception": f"{type(exc).__name__}: {exc}"
                        }
                        if local_audit is not None:
                            local_audit[matrix.matrix_id] = {
                                **diagnostics,
                                "fit_status": "fit_failed",
                                "optimization_audit": _voltage_audit_payload(
                                    matrix_id=matrix.matrix_id,
                                    region_id=region.region_id,
                                    choice=choice,
                                    fit_attempts=fit_attempts,
                                    fit_maxfev=fit_maxfev,
                                    random_seed=None,
                                    rounds=[],
                                    execution="not_executed",
                                    nonexecution_reason="solver_exception",
                                    policy=policy,
                                    voltage_solver=voltage_solver,
                                    covariance_conditioning=covariance_conditioning,
                                    width_parametrization=width_parametrization,
                                ),
                            }
                    matrix_runs.append(
                        (
                            matrix,
                            results,
                            provenance,
                            diagnostics,
                        )
                    )
            if local_audit is not None:
                # Keep every requested matrix outcome, including matrices that
                # never reached the solver because of integrity or eligibility.
                for matrix in matrices:
                    if matrix.matrix_id in local_audit:
                        continue
                    reason = (
                        "matrix_input_integrity_error"
                        if has_integrity_error
                        else f"matrix_status:{matrix.status}"
                    )
                    local_audit[matrix.matrix_id] = {
                        "fit_status": "not_executed",
                        "optimization_rounds": None,
                        "optimization_termination": "not_executed",
                        "optimization_round_history": [],
                        "optimization_audit": _voltage_audit_payload(
                            matrix_id=matrix.matrix_id,
                            region_id=region.region_id,
                            choice=choice,
                            fit_attempts=fit_attempts,
                            fit_maxfev=fit_maxfev,
                            random_seed=None,
                            rounds=[],
                            execution="not_executed",
                            nonexecution_reason=reason,
                            policy=policy,
                            voltage_solver=voltage_solver,
                            covariance_conditioning=covariance_conditioning,
                            width_parametrization=width_parametrization,
                        ),
                    }
            assessment, choice_near_crossing = _pooled_global_assessment(
                inputs,
                region,
                profile,
                choice,
                tuple(matrix_runs),
                policy=policy,
                covariance_conditioning=covariance_conditioning,
            )
            if has_integrity_error:
                if policy == LEGACY_FIT_POLICY:
                    assessment = replace(
                        assessment, eligible=False,
                        rejection_reasons=tuple(dict.fromkeys(
                            assessment.rejection_reasons + ("matrix_input_integrity_error",)
                        )),
                    )
                else:
                    assessment = replace(
                        assessment, eligible=False, fit_status="fit_failed",
                        warning_codes=tuple(dict.fromkeys(
                            assessment.warning_codes + ("matrix_input_integrity_error",)
                        )),
                    )
            for _ in inputs.record_ids:
                emit_progress()
            return choice_id, local_audit, assessment, choice_near_crossing

        if (
            max_workers > 1
            and len(choices) > 1
            and eligible_matrices
            and not has_integrity_error
        ):
            with ThreadPoolExecutor(max_workers=min(max_workers, len(choices))) as executor:
                futures = [
                    executor.submit(
                        copy_context().run, _evaluate_global_choice, choice, isolated=True,
                    )
                    for choice in choices
                ]
                choice_outputs = [future.result() for future in futures]
        else:
            choice_outputs = [
                _evaluate_global_choice(choice, isolated=False) for choice in choices
            ]

        for choice_id, local_audit, assessment, choice_near_crossing in choice_outputs:
            if optimization_audit is not None and local_audit is not None:
                optimization_audit.setdefault(choice_id, {}).update(local_audit)
            pooled_assessments.append(assessment)
            near_crossing_warning = near_crossing_warning or choice_near_crossing
        recommendation = recommend_region_model(
            region.region_id,
            tuple(pooled_assessments),
            policy=policy,
            baseline_sensitive=any(
                "baseline_sensitive" in candidate.flags
                for candidate in inputs.selected_candidates
            )
            or _baseline_provenance_is_nonconverged(inputs.baseline_provenance),
            near_crossing_warning=near_crossing_warning,
        )
        return replace(
            recommendation,
            assessment_input_sha256=assessment_input_sha256,
        )

    for choice in choices:
        if cancel_check is not None:
            cancel_check()
        _, details = fitter._fit_choice(
            inputs,
            choice,
            cancel_check=cancel_check,
            progress_callback=emit_progress,
        )
        if optimization_audit is not None:
            choice_id = f"{choice.family}_{choice.component_count}"
            choice_audit = optimization_audit.setdefault(choice_id, {})
            choice_audit["record_runs"] = [
                dict(item) for item in fitter._last_record_audits
            ]
        evidence = _alternative_evidence(inputs, choice, details, policy=policy)
        assessments.append(
            replace(
                assess_model_eligibility(
                    evidence,
                    region,
                    profile,
                    policy=policy,
                    covariance_conditioning=covariance_conditioning,
                ),
                **({"eligible": any(item.result.success for item in details),
                    "fit_status": "fit_success" if any(item.result.success for item in details) else "fit_failed"}
                   if policy == STAGED_FIT_POLICY else {}),
            )
        )
        identity_ambiguous = identity_ambiguous or (
            _component_identity_is_ambiguous(details, choice)
        )
        if cancel_check is not None:
            cancel_check()
    if cancel_check is not None:
        cancel_check()
    return recommend_region_model(
        region.region_id,
        tuple(assessments),
        policy=policy,
        baseline_sensitive=any(
            "baseline_sensitive" in candidate.flags
            for candidate in inputs.selected_candidates
        )
        or _baseline_provenance_is_nonconverged(inputs.baseline_provenance),
        component_identity_ambiguous=identity_ambiguous,
    )
