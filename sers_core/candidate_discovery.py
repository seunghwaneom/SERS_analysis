from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil
import json
from typing import TYPE_CHECKING, Callable, Mapping, cast

import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

from .config import validate_acquisition_profile
from .preprocess import ProjectBaselineProvider, first_difference_mad_sigma
from .types import (
    AcquisitionProfile,
    BaselineProvider,
    BaselineSpec,
    CancelCheck,
    CandidateFlag,
    CandidateSet,
    native_record_content_sha256,
    PeakCandidate,
    PeakObservation,
    RecordContentDigest,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
    peak_candidate_content_key,
)


if TYPE_CHECKING:
    from .discovery_background import DiscoveryBackground


_FLAG_ORDER: tuple[CandidateFlag, ...] = (
    "edge",
    "plateau",
    "broad_unresolved",
    "suspected_overlap",
    "possible_saturation",
    "baseline_sensitive",
    "width_unavailable",
    "irregular_grid",
)

_BASELINE_EXECUTION_PREFIX = "baseline_execution:v1:"
_BASELINE_NOT_RUN_REASONS = {"insufficient_context_points", "insufficient_search_points"}


@dataclass(frozen=True, slots=True)
class BaselineExecutionReceipt:
    role: str
    method: str
    record_id: str
    state: str
    convergence: bool | None
    termination: str | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class BaselineMethodEvidence:
    role: str
    method: str
    state: str
    requested_record_ids: tuple[str, ...]
    completed_record_ids: tuple[str, ...] = ()
    usable_record_ids: tuple[str, ...] = ()
    unusable_record_ids: tuple[str, ...] = ()
    not_run_record_ids: tuple[str, ...] = ()
    reported_failure_record_ids: tuple[str, ...] = ()
    reasons: tuple[tuple[str, str], ...] = ()

    @property
    def requested_count(self) -> int:
        return len(self.requested_record_ids)

    @property
    def completed_count(self) -> int:
        return len(self.completed_record_ids)

    @property
    def usable_count(self) -> int:
        return len(self.usable_record_ids)

    @property
    def failure_count(self) -> int:
        return len(set(self.unusable_record_ids) | set(self.reported_failure_record_ids))

    @property
    def not_run_count(self) -> int:
        return len(self.not_run_record_ids)


@dataclass(frozen=True, slots=True)
class BaselineExecutionEvidence:
    record_ids: tuple[str, ...]
    primary: BaselineMethodEvidence
    challengers: tuple[BaselineMethodEvidence, ...]
    challenger_state: str
    qualifications: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    @property
    def methods(self) -> tuple[BaselineMethodEvidence, ...]:
        return (self.primary, *self.challengers)


def _baseline_completion_reason(
    method: str, convergence: bool | None, termination: str,
) -> str | None:
    if convergence is True:
        return None
    if convergence is False:
        return f"nonconverged:{termination}"
    if method in {"endpoint", "snip", "rolling_ball"}:
        return None if termination == method else f"termination_unverified:{termination}"
    return "convergence_unavailable"


def _baseline_execution_warning(receipt: BaselineExecutionReceipt) -> str:
    return _BASELINE_EXECUTION_PREFIX + json.dumps(
        {"role": receipt.role, "method": receipt.method, "record_id": receipt.record_id,
         "state": receipt.state, "convergence": receipt.convergence,
         "termination": receipt.termination, "reason": receipt.reason},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _unique_receipt_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate execution receipt field")
        result[key] = value
    return result


def _decode_execution_receipt(warning: str) -> BaselineExecutionReceipt:
    if not warning.startswith(_BASELINE_EXECUTION_PREFIX):
        raise ValueError("unsupported execution receipt schema")
    raw_payload = cast(object, json.loads(
        warning[len(_BASELINE_EXECUTION_PREFIX):], object_pairs_hook=_unique_receipt_object,
    ))
    if not isinstance(raw_payload, dict):
        raise ValueError("invalid execution receipt object")
    payload = cast(dict[str, object], raw_payload)
    if set(payload) != {
        "role", "method", "record_id", "state", "convergence", "termination", "reason",
    }:
        raise ValueError("invalid execution receipt fields")
    role, method, record_id, state = (payload[key] for key in ("role", "method", "record_id", "state"))
    convergence, termination, reason = (payload[key] for key in ("convergence", "termination", "reason"))
    if not isinstance(role, str) or role not in {"primary", "challenger"}:
        raise ValueError("invalid execution role")
    if not isinstance(method, str) or not method:
        raise ValueError("invalid execution method")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError("invalid execution record ID")
    if not isinstance(state, str) or state not in {"not_run", "completed"}:
        raise ValueError("invalid execution state")
    if convergence is not None and not isinstance(convergence, bool):
        raise ValueError("invalid execution convergence")
    if termination is not None and (not isinstance(termination, str) or not termination.strip()):
        raise ValueError("invalid execution termination")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("invalid execution reason")
    if state == "not_run":
        if convergence is not None or termination is not None or reason not in _BASELINE_NOT_RUN_REASONS:
            raise ValueError("inconsistent unexecuted receipt")
    elif termination is None or reason != _baseline_completion_reason(method, convergence, termination):
        raise ValueError("inconsistent completed receipt")
    if state == "completed" and (
        convergence is True and termination in {
            "iteration_limit", "fixed_iteration_limit", "insufficient_negative_residuals",
        }
        or convergence is False and termination == "converged"
    ):
        raise ValueError("contradictory execution convergence")
    return BaselineExecutionReceipt(role, method, record_id, state, convergence, termination, reason)


def _reported_baseline_failures(
    warnings: tuple[str, ...], method: str, record_ids: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    failures: set[tuple[str, str]] = set()
    prefix = f"baseline:{method}:"
    for warning in warnings:
        if warning.startswith(prefix) and ":nonconverged:" in warning[len(prefix):]:
            record_id, termination = warning[len(prefix):].rsplit(":nonconverged:", 1)
            if record_id in record_ids and termination:
                failures.add((record_id, f"nonconverged:{termination}"))
    return tuple(sorted(failures))


def _baseline_population_state(requested: int, completed: int, usable: int) -> str:
    if not requested or not completed:
        return "not_run"
    if not usable:
        return "unusable"
    return "usable" if usable == requested else "partial"


def decode_baseline_execution(
    candidates: CandidateSet | None, profile: AcquisitionProfile,
) -> BaselineExecutionEvidence:
    record_ids = () if candidates is None else candidates.record_ids
    warnings = () if candidates is None else candidates.warnings
    methods = (("primary", profile.discovery.baseline.method),) + tuple(
        ("challenger", method) for method in profile.discovery.challengers.methods
        if profile.discovery.challengers.enabled
    )
    expected = {(role, method, record_id) for role, method in methods for record_id in record_ids}
    issues: set[str] = set()
    if len(set(record_ids)) != len(record_ids):
        issues.add("duplicate_retained_record_id")
    if candidates is not None and candidates.config != profile.discovery:
        issues.add("discovery_config_mismatch")
    receipts: dict[tuple[str, str, str], BaselineExecutionReceipt] = {}
    for warning in warnings:
        if not warning.startswith("baseline_execution:"):
            continue
        try:
            receipt = _decode_execution_receipt(warning)
        except (ValueError, TypeError, RecursionError):
            issues.add("malformed_execution_receipt")
            continue
        key = receipt.role, receipt.method, receipt.record_id
        if key not in expected:
            issues.add("execution_population_mismatch")
        if key in receipts:
            issues.add("duplicate_execution_receipt")
        receipts[key] = receipt
    if set(receipts) != expected:
        issues.add("missing_execution_receipts" if not receipts else "execution_population_mismatch")
    legacy_failures = {
        (role, method): _reported_baseline_failures(warnings, method, record_ids)
        for role, method in methods
    }
    for (role, method), failures in legacy_failures.items():
        for record_id, reason in failures:
            receipt = receipts.get((role, method, record_id))
            if receipt is not None and (receipt.state != "completed" or receipt.reason != reason):
                issues.add("inconsistent_failure_receipt")
    rows: list[BaselineMethodEvidence] = []
    for role, method in methods:
        failures = legacy_failures[(role, method)]
        reported_ids = tuple(sorted({record_id for record_id, _ in failures}))
        if issues:
            rows.append(BaselineMethodEvidence(
                role, method, "evidence_unavailable", record_ids,
                reported_failure_record_ids=reported_ids, reasons=failures,
            ))
            continue
        population = tuple(receipts[(role, method, record_id)] for record_id in record_ids)
        completed = tuple(item.record_id for item in population if item.state == "completed")
        usable = tuple(item.record_id for item in population if item.state == "completed" and item.reason is None)
        unusable = tuple(item.record_id for item in population if item.state == "completed" and item.reason is not None)
        not_run = tuple(item.record_id for item in population if item.state == "not_run")
        reasons = tuple(sorted({(item.record_id, item.reason) for item in population if item.reason is not None}))
        rows.append(BaselineMethodEvidence(
            role, method, _baseline_population_state(len(record_ids), len(completed), len(usable)),
            record_ids, completed, usable, unusable, not_run, reported_ids, reasons,
        ))
    challengers = tuple(rows[1:])
    if not profile.discovery.challengers.enabled:
        challenger_state = "disabled"
    elif issues:
        challenger_state = "evidence_unavailable"
    else:
        challenger_state = _baseline_population_state(
            sum(row.requested_count for row in challengers),
            sum(row.completed_count for row in challengers),
            sum(row.usable_count for row in challengers),
        )
    qualifications: set[str] = set() if candidates is None else {
        flag for candidate in candidates.candidates for flag in candidate.flags
        if flag in {"baseline_sensitive", "width_unavailable"}
    }
    if any(warning.startswith("challenge:") and ":withheld" in warning for warning in warnings):
        qualifications.add("challenger_evidence_withheld")
    return BaselineExecutionEvidence(
        record_ids, rows[0], challengers, challenger_state,
        tuple(sorted(qualifications)), tuple(sorted(issues)),
    )


@dataclass(slots=True)
class _WorkingRecord:
    record_id: str
    x: np.ndarray
    y: np.ndarray
    metadata: Mapping[str, object]


@dataclass(slots=True)
class _ObservationCluster:
    by_record: dict[str, PeakObservation]
    _median_center: float | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def median_center(self) -> float:
        if self._median_center is None:
            self._median_center = float(
                np.median([item.center_cm1 for item in self.by_record.values()])
            )
        return self._median_center

    def select(self, observation: PeakObservation) -> None:
        self.by_record[observation.record_id] = observation
        self._median_center = None

    def merge(self, other: _ObservationCluster) -> None:
        self.by_record.update(other.by_record)
        self._median_center = None
        other.clear()

    def clear(self) -> None:
        self.by_record.clear()
        self._median_center = None


def _check_cancel(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _ordered_flags(flags: set[CandidateFlag]) -> tuple[CandidateFlag, ...]:
    return tuple(flag for flag in _FLAG_ORDER if flag in flags)


def _working_records(records: list[SpectralRecord]) -> tuple[_WorkingRecord, ...]:
    prepared: list[_WorkingRecord] = []
    record_ids: set[str] = set()
    for record in records:
        record_id = record.filepath
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("SpectralRecord.filepath must be a non-empty string.")
        if record_id in record_ids:
            raise ValueError(f"Duplicate spectral record ID: {record_id!r}.")
        record_ids.add(record_id)

        x = np.ascontiguousarray(np.asarray(record.wavenumbers, dtype=np.float64).copy())
        y = np.ascontiguousarray(np.asarray(record.intensities, dtype=np.float64).copy())
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError(f"Record {record_id!r} arrays must be one-dimensional.")
        if x.size != y.size:
            raise ValueError(f"Record {record_id!r} arrays must have equal length.")
        if x.size < 2:
            raise ValueError(f"Record {record_id!r} requires at least two spectral points.")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"Record {record_id!r} arrays must contain only finite values.")

        order = np.argsort(x, kind="stable")
        x = np.ascontiguousarray(x[order])
        y = np.ascontiguousarray(y[order])
        if x.size > 1 and np.any(np.diff(x) <= 0):
            raise ValueError(f"Record {record_id!r} wavenumbers must be unique.")
        prepared.append(_WorkingRecord(record_id, x, y, record.metadata))
    prepared.sort(key=lambda item: item.record_id)
    return tuple(prepared)


def record_content_digests(
    records: list[SpectralRecord],
) -> tuple[RecordContentDigest, ...]:
    """Return deterministic content identities for acquired spectral records."""
    return tuple(
        RecordContentDigest(
            record_id=record.filepath,
            sha256=native_record_content_sha256(record),
        )
        for record in sorted(records, key=lambda item: item.filepath)
    )


def _common_working_domain(
    records: tuple[_WorkingRecord, ...],
) -> tuple[float, float]:
    lower = max(float(record.x[0]) for record in records)
    upper = min(float(record.x[-1]) for record in records)
    if lower >= upper:
        raise ValueError(
            "Spectral records do not share a common full-spectrum domain."
        )
    return lower, upper


def common_record_domain(
    records: list[SpectralRecord],
) -> tuple[float, float]:
    """Return the full Raman-shift interval shared by every record."""
    working = _working_records(records)
    if not working:
        raise ValueError(
            "A common full-spectrum domain requires at least one record."
        )
    return _common_working_domain(working)


def _plateau_bounds(
    y: np.ndarray,
    peak_index: int,
    tolerance: float,
) -> tuple[int, int]:
    left = peak_index
    right = peak_index
    run_min = float(y[peak_index])
    run_max = run_min
    while left > 0:
        value = float(y[left - 1])
        if max(run_max, value) - min(run_min, value) > tolerance:
            break
        left -= 1
        run_min = min(run_min, value)
        run_max = max(run_max, value)
    while right + 1 < y.size:
        value = float(y[right + 1])
        if max(run_max, value) - min(run_min, value) > tolerance:
            break
        right += 1
        run_min = min(run_min, value)
        run_max = max(run_max, value)
    return left, right


def _instrument_ceiling(
    record: _WorkingRecord,
    warnings: list[str],
) -> float | None:
    value = record.metadata.get("instrument_ceiling")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        warnings.append(f"record:{record.record_id}:invalid_instrument_ceiling")
        return None
    return float(value)


def _overlap_component_observations(
    *,
    record_id: str,
    x_search: np.ndarray,
    detection_y: np.ndarray,
    search_indices: np.ndarray,
    parent_prominence: float,
    parent_width_cm1: float,
    parent_left_ip: float,
    parent_right_ip: float,
    parent_left_base_cm1: float,
    parent_right_base_cm1: float,
    parent_plateau_width_cm1: float | None,
    profile: AcquisitionProfile,
    inherited_flags: set[CandidateFlag],
) -> list[PeakObservation]:
    discovery = profile.discovery
    if x_search.size < 7:
        return []

    spacings = np.diff(x_search)
    median_spacing = float(np.median(spacings))
    if not np.isfinite(median_spacing) or median_spacing <= 0:
        return []

    intervals = max(
        2,
        int(ceil(float(x_search[-1] - x_search[0]) / median_spacing)),
    )
    uniform_x = np.linspace(
        float(x_search[0]),
        float(x_search[-1]),
        intervals + 1,
        dtype=np.float64,
    )
    uniform_spacing = float(uniform_x[1] - uniform_x[0])
    uniform_y = np.interp(uniform_x, x_search, detection_y)

    requested_window = max(
        5,
        int(ceil(discovery.minimum_separation_cm1 / uniform_spacing)) + 1,
    )
    if requested_window % 2 == 0:
        requested_window += 1
    available_window = uniform_x.size if uniform_x.size % 2 == 1 else uniform_x.size - 1
    window = min(requested_window, available_window)
    if window < 5:
        return []

    curvature = -np.asarray(
        savgol_filter(
            uniform_y,
            window,
            min(3, window - 1),
            deriv=2,
            delta=uniform_spacing,
            mode="interp",
        ),
        dtype=np.float64,
    )
    curvature_indices, curvature_properties = find_peaks(
        curvature,
        prominence=0.0,
        distance=max(
            1,
            int(ceil(discovery.minimum_separation_cm1 / uniform_spacing)),
        ),
    )
    if curvature_indices.size < 2:
        return []

    sample_coordinates = np.arange(x_search.size, dtype=np.float64)
    parent_half_height_left_cm1 = float(
        np.interp(parent_left_ip, sample_coordinates, x_search)
    )
    parent_half_height_right_cm1 = float(
        np.interp(parent_right_ip, sample_coordinates, x_search)
    )
    margin = max(uniform_spacing, 0.25 * discovery.minimum_separation_cm1)
    curvature_prominences = np.asarray(
        curvature_properties["prominences"],
        dtype=np.float64,
    )
    eligible_positions = [
        position
        for position, curvature_index in enumerate(curvature_indices)
        if parent_half_height_left_cm1 + margin
        < float(uniform_x[int(curvature_index)])
        < parent_half_height_right_cm1 - margin
        and float(curvature[int(curvature_index)]) > 0.0
        and np.isfinite(curvature_prominences[position])
        and curvature_prominences[position] > 0.0
    ]
    if len(eligible_positions) < 2:
        return []

    dominant_curvature_prominence = max(
        float(curvature_prominences[position])
        for position in eligible_positions
    )
    curvature_noise = first_difference_mad_sigma(curvature)
    curvature_floor = np.sqrt(np.finfo(np.float64).eps) * max(
        np.finfo(np.float64).tiny,
        float(np.max(np.abs(curvature))),
    )
    minimum_curvature_prominence = max(
        discovery.minimum_prominence_noise_ratio * curvature_noise,
        discovery.minimum_relative_prominence * dominant_curvature_prominence,
        curvature_floor,
    )
    retained_positions = [
        position
        for position in eligible_positions
        if float(curvature_prominences[position]) >= minimum_curvature_prominence
    ]
    if len(retained_positions) < 2:
        return []

    ranked_positions = sorted(
        retained_positions,
        key=lambda position: (
            -float(curvature_prominences[position]),
            float(uniform_x[int(curvature_indices[position])]),
        ),
    )
    selected_positions = ranked_positions[:2]
    selected_centers = sorted(
        float(uniform_x[int(curvature_indices[position])])
        for position in selected_positions
    )
    if (
        selected_centers[1] - selected_centers[0]
        < discovery.minimum_separation_cm1
    ):
        return []

    component_width = max(
        discovery.minimum_width_cm1,
        0.5 * parent_width_cm1,
    )
    if discovery.maximum_width_cm1 is not None:
        component_width = min(component_width, discovery.maximum_width_cm1)

    flags = set(inherited_flags)
    flags.add("suspected_overlap")
    observations: list[PeakObservation] = []
    for position in sorted(
        selected_positions,
        key=lambda item: float(uniform_x[int(curvature_indices[item])]),
    ):
        center = float(uniform_x[int(curvature_indices[position])])
        source_index = int(np.argmin(np.abs(x_search - center)))
        prominence_scale = float(
            curvature_prominences[position] / dominant_curvature_prominence
        )
        observations.append(
            PeakObservation(
                record_id=record_id,
                sample_index=int(search_indices[source_index]),
                center_cm1=float(x_search[source_index]),
                prominence=parent_prominence * prominence_scale,
                width_cm1=float(component_width),
                left_base_cm1=parent_left_base_cm1,
                right_base_cm1=parent_right_base_cm1,
                plateau_width_cm1=parent_plateau_width_cm1,
                flags=_ordered_flags(flags),
            )
        )
    return observations


def _record_observations(
    record: _WorkingRecord,
    profile: AcquisitionProfile,
    provider: BaselineProvider,
    spec: BaselineSpec,
    warnings: list[str],
    cancel_check: CancelCheck | None,
    *,
    role: str,
) -> list[PeakObservation]:
    _check_cancel(cancel_check)
    search_low, search_high = profile.region_search.search_range_cm1
    context_low = search_low - spec.context_pad_cm1
    context_high = search_high + spec.context_pad_cm1
    context_indices = np.flatnonzero((record.x >= context_low) & (record.x <= context_high))
    search_indices = np.flatnonzero((record.x >= search_low) & (record.x <= search_high))
    if context_indices.size < 2:
        warnings.append(f"record:{record.record_id}:insufficient_context_points")
        warnings.append(_baseline_execution_warning(BaselineExecutionReceipt(
            role, spec.method, record.record_id, "not_run", None, None, "insufficient_context_points",
        )))
        return []
    required_points = max(
        3,
        profile.region_search.minimum_points_for_score,
    )
    if search_indices.size < required_points:
        warnings.append(f"record:{record.record_id}:insufficient_search_points")
        warnings.append(_baseline_execution_warning(BaselineExecutionReceipt(
            role, spec.method, record.record_id, "not_run", None, None, "insufficient_search_points",
        )))
        return []

    x_context = record.x[context_indices].copy()
    y_context = record.y[context_indices].copy()
    search_in_context = (x_context >= search_low) & (x_context <= search_high)
    x_search = x_context[search_in_context]
    raw_search = y_context[search_in_context]
    if x_search.size != search_indices.size:
        raise RuntimeError("Discovery search/context index mismatch.")

    context_spacings = np.diff(x_context)
    spacing_ratio = float(np.max(context_spacings) / np.min(context_spacings))
    irregular = spacing_ratio > profile.discovery.maximum_spacing_ratio

    _check_cancel(cancel_check)
    result = provider.estimate(
        x_context.copy(),
        y_context.copy(),
        spec,
        cancel_check=cancel_check,
    )
    _check_cancel(cancel_check)
    if result.x.shape != x_context.shape or not np.array_equal(result.x, x_context):
        raise RuntimeError("Baseline provider must return the original context x grid.")
    if result.baseline.shape != x_context.shape or result.corrected.shape != x_context.shape:
        raise RuntimeError("Baseline provider returned an unexpected shape.")
    if not np.all(np.isfinite(result.baseline)) or not np.all(np.isfinite(result.corrected)):
        raise RuntimeError("Baseline provider returned non-finite values.")
    convergence = cast(object, result.converged)
    termination = cast(object, result.termination)
    if convergence is not None and not isinstance(convergence, bool):
        raise RuntimeError("Baseline provider returned invalid convergence evidence.")
    if not isinstance(termination, str) or not termination.strip():
        raise RuntimeError("Baseline provider returned invalid termination evidence.")
    warnings.append(_baseline_execution_warning(BaselineExecutionReceipt(
        role, spec.method, record.record_id, "completed", convergence, termination,
        _baseline_completion_reason(spec.method, convergence, termination),
    )))
    if result.converged is False:
        warnings.append(
            f"baseline:{spec.method}:{record.record_id}:nonconverged:{result.termination}"
        )

    corrected_search = np.asarray(result.corrected[search_in_context], dtype=np.float64)
    noise_sigma = first_difference_mad_sigma(corrected_search)
    numerical_prominence_floor = np.sqrt(np.finfo(np.float64).eps) * max(
        np.finfo(np.float64).tiny,
        float(np.max(np.abs(raw_search))),
        float(np.max(np.abs(result.baseline[search_in_context]))),
    )

    # Peak positions, prominences, and widths use the native, background-only
    # trace, including when replaying a profile that requested smoothing.
    detection_y = corrected_search

    peak_indices, properties = find_peaks(
        detection_y,
        prominence=0.0,
        plateau_size=(1, None),
    )
    if peak_indices.size == 0:
        return []
    widths, _width_heights, left_ips, right_ips = peak_widths(
        detection_y,
        peak_indices,
        rel_height=0.5,
    )
    prominences = np.asarray(properties["prominences"], dtype=np.float64)
    left_bases = np.asarray(properties["left_bases"], dtype=int)
    right_bases = np.asarray(properties["right_bases"], dtype=int)

    discovery = profile.discovery
    full_range = float(np.max(record.y) - np.min(record.y)) if record.y.size else 0.0
    plateau_tolerance = discovery.saturation_relative_tolerance * full_range
    record_max = float(np.max(record.y))
    ceiling = _instrument_ceiling(record, warnings)
    sample_coordinates = np.arange(x_search.size, dtype=np.float64)
    lower_spacing = float(x_search[1] - x_search[0])
    upper_spacing = float(x_search[-1] - x_search[-2])
    observations: list[PeakObservation] = []

    for local_index, peak_index_value in enumerate(peak_indices):
        peak_index = int(peak_index_value)
        prominence = float(prominences[local_index])
        if not np.isfinite(prominence) or prominence <= 0:
            continue
        if prominence < max(
            discovery.minimum_prominence_noise_ratio * noise_sigma,
            numerical_prominence_floor,
        ):
            continue
        # Prominence also includes the depth of the surrounding minima. Noise
        # maxima can therefore have large prominence without rising above the
        # estimated background. Require positive-height evidence on
        # the same corrected trace, with the same unsmoothed noise estimate.
        if float(detection_y[peak_index]) < max(
            discovery.minimum_prominence_noise_ratio * noise_sigma,
            numerical_prominence_floor,
        ):
            continue

        flags: set[CandidateFlag] = set()
        width_samples = float(widths[local_index])
        width_cm1: float | None = None
        left_ip: float | None = None
        right_ip: float | None = None
        if np.isfinite(width_samples) and width_samples > 0:
            left_ip = float(left_ips[local_index])
            right_ip = float(right_ips[local_index])
            if np.isfinite(left_ip) and np.isfinite(right_ip):
                left_x = float(np.interp(left_ip, sample_coordinates, x_search))
                right_x = float(np.interp(right_ip, sample_coordinates, x_search))
                physical_width = right_x - left_x
                if np.isfinite(physical_width) and physical_width > 0:
                    width_cm1 = float(physical_width)
        if width_cm1 is None:
            flags.add("width_unavailable")
        else:
            if width_cm1 < discovery.minimum_width_cm1:
                continue
        width_exceeds_maximum = (
            width_cm1 is not None
            and (
                discovery.maximum_width_cm1 is not None
                and width_cm1 > discovery.maximum_width_cm1
            )
        )

        plateau_left, plateau_right = _plateau_bounds(
            raw_search,
            peak_index,
            plateau_tolerance,
        )
        plateau_width_cm1: float | None = None
        plateau_qualifies = (
            plateau_right - plateau_left + 1 >= discovery.plateau_minimum_samples
        )
        if plateau_qualifies:
            flags.add("plateau")
            plateau_width_cm1 = float(x_search[plateau_right] - x_search[plateau_left])
            plateau_values = raw_search[plateau_left : plateau_right + 1]
            ceiling_saturation = (
                ceiling is not None
                and bool(
                    np.any(
                        plateau_values
                        >= discovery.instrument_ceiling_fraction * ceiling
                    )
                )
            )
            exact_left, exact_right = _plateau_bounds(
                raw_search, peak_index, 0.0,
            )
            repeated_maximum = (
                raw_search[peak_index] == record_max
                and exact_right - exact_left + 1 >= discovery.plateau_minimum_samples
            )
            if ceiling_saturation or repeated_maximum:
                flags.add("possible_saturation")

        left_base_index = int(left_bases[local_index])
        right_base_index = int(right_bases[local_index])
        left_base_cm1 = float(x_search[left_base_index])
        right_base_cm1 = float(x_search[right_base_index])
        edge = (
            left_base_cm1 <= float(x_search[0]) + lower_spacing
            or right_base_cm1 >= float(x_search[-1]) - upper_spacing
        )
        if plateau_qualifies:
            edge = edge or (
                float(x_search[plateau_left]) <= float(x_search[0]) + lower_spacing
                or float(x_search[plateau_right]) >= float(x_search[-1]) - upper_spacing
            )
        if edge:
            flags.add("edge")
        if irregular:
            flags.add("irregular_grid")

        if width_exceeds_maximum:
            # Curvature candidates are hypotheses within this broad envelope,
            # not evidence that its physical component count is resolved.
            # Retain the measured parent evidence on both split and unsplit paths.
            flags.add("broad_unresolved")
            overlap_observations: list[PeakObservation] = []
            if (
                "possible_saturation" not in flags
                and left_ip is not None
                and right_ip is not None
                and width_cm1 is not None
            ):
                overlap_observations = _overlap_component_observations(
                    record_id=record.record_id,
                    x_search=x_search,
                    detection_y=detection_y,
                    search_indices=search_indices,
                    parent_prominence=prominence,
                    parent_width_cm1=width_cm1,
                    parent_left_ip=left_ip,
                    parent_right_ip=right_ip,
                    parent_left_base_cm1=left_base_cm1,
                    parent_right_base_cm1=right_base_cm1,
                    parent_plateau_width_cm1=plateau_width_cm1,
                    profile=profile,
                    inherited_flags=flags,
                )
            if overlap_observations:
                # Keep the established curvature-supported identities without
                # also counting their parent envelope as another component.
                observations.extend(overlap_observations)
                continue
            # Saturated plateaus remain visible but never seed a split here.

        observations.append(
            PeakObservation(
                record_id=record.record_id,
                sample_index=int(search_indices[peak_index]),
                center_cm1=float(x_search[peak_index]),
                prominence=prominence,
                width_cm1=width_cm1,
                left_base_cm1=left_base_cm1,
                right_base_cm1=right_base_cm1,
                plateau_width_cm1=plateau_width_cm1,
                flags=_ordered_flags(flags),
            )
        )

    ranked = sorted(
        observations,
        key=lambda item: (-item.prominence, item.center_cm1, item.sample_index),
    )
    separated: list[PeakObservation] = []
    for observation in ranked:
        if all(
            abs(observation.center_cm1 - retained.center_cm1)
            >= discovery.minimum_separation_cm1
            for retained in separated
        ):
            separated.append(observation)
    separated.sort(key=lambda item: (item.center_cm1, item.record_id, item.sample_index))
    _check_cancel(cancel_check)
    return separated


def _candidate_id(
    search_range: tuple[float, float],
    observations: tuple[PeakObservation, ...],
) -> str:
    payload = {
        "schema": "peak-candidate-id/v1",
        "search_range_cm1": list(search_range),
        "observations": [
            {
                "record_id": item.record_id,
                "sample_index": item.sample_index,
                "center_cm1": item.center_cm1,
            }
            for item in observations
        ],
    }
    return f"peak-{canonical_sha256(payload)}"


def _aggregate_candidates(
    observations: list[PeakObservation],
    profile: AcquisitionProfile,
    total_record_count: int,
    warnings: list[str],
    cancel_check: CancelCheck | None,
    *,
    filter_counts_out: dict[str, int] | None = None,
) -> tuple[PeakCandidate, ...]:
    _check_cancel(cancel_check)
    clusters: list[_ObservationCluster] = []
    tolerance = profile.discovery.aggregation_tolerance_cm1
    for observation in sorted(
        observations,
        key=lambda item: (item.center_cm1, item.record_id, item.sample_index),
    ):
        eligible = [
            cluster
            for cluster in clusters
            if abs(observation.center_cm1 - cluster.median_center) <= tolerance
        ]
        if eligible:
            cluster = min(
                eligible,
                key=lambda item: (
                    abs(observation.center_cm1 - item.median_center),
                    item.median_center,
                ),
            )
        else:
            cluster = _ObservationCluster({})
            clusters.append(cluster)
        previous = cluster.by_record.get(observation.record_id)
        if previous is None or (
            -observation.prominence,
            observation.center_cm1,
            observation.sample_index,
        ) < (
            -previous.prominence,
            previous.center_cm1,
            previous.sample_index,
        ):
            cluster.select(observation)

    # A voltage-dependent broad band can straddle the fixed clustering radius.
    # Join adjacent pieces only when no spectrum resolves both, their measured
    # half-height spans overlap, and their centers are closer than the minimum
    # separation already required of peaks within a spectrum. Two resolved
    # peaks, including curvature-supported shoulders, retain separate identities.
    for left_index in range(len(clusters)):
        left = clusters[left_index]
        if not left.by_record:
            continue
        for right in clusters[left_index + 1 :]:
            if not right.by_record or left.by_record.keys() & right.by_record.keys():
                continue
            separation = abs(left.median_center - right.median_center)
            if separation >= profile.discovery.minimum_separation_cm1:
                continue
            widths = [
                [item.width_cm1 for item in cluster.by_record.values()
                 if item.width_cm1 is not None and item.width_cm1 > 0]
                for cluster in (left, right)
            ]
            if any(not values for values in widths):
                continue
            if separation > 0.5 * min(float(np.median(values)) for values in widths):
                continue
            left.merge(right)

    if total_record_count == 1:
        minimum_support = 1
    else:
        minimum_support = max(
            profile.discovery.minimum_support_records,
            int(ceil(profile.discovery.minimum_support_fraction * total_record_count)),
        )

    candidates: list[PeakCandidate] = []
    for cluster in clusters:
        retained = tuple(
            sorted(
                cluster.by_record.values(),
                key=lambda item: (item.center_cm1, item.record_id, item.sample_index),
            )
        )
        support = len(retained)
        if support < minimum_support:
            continue
        numeric_widths = [
            float(item.width_cm1)
            for item in retained
            if item.width_cm1 is not None
            and np.isfinite(item.width_cm1)
            and item.width_cm1 > 0
        ]
        width_cm1 = float(np.median(numeric_widths)) if numeric_widths else None
        flags: set[CandidateFlag] = {
            flag for item in retained for flag in item.flags
        }
        if width_cm1 is None:
            flags.add("width_unavailable")
        candidates.append(
            PeakCandidate(
                candidate_id=_candidate_id(
                    profile.region_search.search_range_cm1,
                    retained,
                ),
                center_cm1=float(np.median([item.center_cm1 for item in retained])),
                prominence=float(np.median([item.prominence for item in retained])),
                width_cm1=width_cm1,
                support_record_count=support,
                total_record_count=total_record_count,
                support_fraction=float(support / total_record_count),
                observations=retained,
                flags=_ordered_flags(flags),
            )
        )

    candidate_filter = profile.region_search.candidate_filter_cm1
    discovered_before_filter = len(candidates)
    if filter_counts_out is not None:
        filter_counts_out["discovered"] = discovered_before_filter
    if candidate_filter is not None:
        # Apply window bounds after full-domain clustering and support screening,
        # before relative prominence and maximum_candidates truncation so huge or
        # numerous out-of-window peaks never suppress in-window candidates.
        candidates = [
            item
            for item in candidates
            if candidate_filter[0] <= item.center_cm1 <= candidate_filter[1]
        ]
        prominence_observations = [
            observation
            for candidate in candidates
            for observation in candidate.observations
        ]
    else:
        prominence_observations = observations

    # Compare dimensionless evidence, not detector counts from different
    # subsets of records. Normalizing this scalar evidence within each record
    # does not normalize or resample the spectra, or change stored prominence.
    record_prominence: dict[str, float] = {}
    for observation in prominence_observations:
        record_prominence[observation.record_id] = max(
            record_prominence.get(observation.record_id, 0.0),
            observation.prominence,
        )
    relative_prominence = {
        candidate.candidate_id: float(np.median([
            item.prominence / record_prominence[item.record_id]
            for item in candidate.observations
        ]))
        for candidate in candidates
    }
    if candidates and profile.discovery.minimum_relative_prominence > 0.0:
        dominant = max(relative_prominence.values())
        threshold = (
            dominant * profile.discovery.minimum_relative_prominence
        )
        # A resolved secondary band can have low prominence beside a dominant
        # band. Retain unanimous evidence for review, without admitting the
        # narrow repeated ripples this relative filter is intended to remove.
        unanimous_resolved = {
            candidate.candidate_id
            for candidate in candidates
            if total_record_count > 1
            and candidate.support_record_count == total_record_count
            and candidate.width_cm1 is not None
            and candidate.width_cm1 >= profile.discovery.minimum_separation_cm1
        }
        for candidate in candidates:
            if (
                candidate.candidate_id in unanimous_resolved
                and relative_prominence[candidate.candidate_id] < threshold
            ):
                warnings.append(
                    "unanimous_resolved_candidate_retained:"
                    f"center={candidate.center_cm1:.17g}:"
                    f"support={candidate.support_record_count}:"
                    f"relative_prominence={relative_prominence[candidate.candidate_id]:.17g}"
                )
        rejected = tuple(
            candidate
            for candidate in candidates
            if relative_prominence[candidate.candidate_id] < threshold
            and candidate.candidate_id not in unanimous_resolved
        )
        if rejected:
            warnings.append(
                "relative_prominence_filter_applied:"
                "scale=within_record:"
                f"minimum_fraction={profile.discovery.minimum_relative_prominence:.17g}:"
                f"dominant={dominant:.17g}:"
                f"rejected_centers={','.join(f'{item.center_cm1:.17g}' for item in rejected)}"
            )
            candidates = [
                candidate
                for candidate in candidates
                if relative_prominence[candidate.candidate_id] >= threshold
                or candidate.candidate_id in unanimous_resolved
            ]

    maximum = profile.discovery.maximum_candidates
    if len(candidates) > maximum:
        warnings.append(
            f"candidate_limit_applied:eligible={len(candidates)}:retained={maximum}"
        )
        candidates = sorted(
            candidates,
            key=lambda item: (
                -item.support_fraction,
                -relative_prominence[item.candidate_id],
                item.center_cm1,
                peak_candidate_content_key(item),
                item.candidate_id,
            ),
        )[:maximum]
    # candidate_id hashes record paths; content breaks exact ties before it.
    candidates.sort(
        key=lambda item: (
            item.center_cm1,
            peak_candidate_content_key(item),
            item.candidate_id,
        )
    )
    _check_cancel(cancel_check)
    return tuple(candidates)


def _discover_for_spec(
    records: tuple[_WorkingRecord, ...],
    profile: AcquisitionProfile,
    provider: BaselineProvider,
    spec: BaselineSpec,
    warnings: list[str],
    cancel_check: CancelCheck | None,
    *,
    role: str,
    progress_callback: Callable[[int, int], None] | None = None,
    filter_counts_out: dict[str, int] | None = None,
) -> tuple[PeakCandidate, ...]:
    observations: list[PeakObservation] = []
    for completed, record in enumerate(records, 1):
        observations.extend(
            _record_observations(
                record,
                profile,
                provider,
                spec,
                warnings,
                cancel_check,
                role=role,
            )
        )
        if progress_callback is not None:
            progress_callback(completed, len(records))
    return _aggregate_candidates(
        observations,
        profile,
        len(records),
        warnings,
        cancel_check,
        filter_counts_out=filter_counts_out,
    )


def _challenger_spec(method: str, profile: AcquisitionProfile) -> BaselineSpec:
    primary = profile.discovery.baseline
    if method == "iarpls":
        parameters = primary.parameters
    else:
        broad_window = profile.discovery.maximum_width_cm1
        if broad_window is None:
            broad_window = profile.region_search.suggested_region_width_cm1
        broad_window = max(
            float(broad_window),
            profile.discovery.minimum_separation_cm1,
            profile.discovery.minimum_width_cm1,
        )
        if method == "rolling_ball":
            parameters = freeze_json_mapping(
                {
                    "half_window_cm1": broad_window,
                    "smooth_half_window_cm1": (
                        profile.discovery.smoothing_window_cm1
                        or profile.discovery.minimum_width_cm1
                    ),
                }
            )
        elif method == "snip":
            parameters = freeze_json_mapping(
                {
                    "max_half_window_cm1": broad_window,
                    "decreasing": True,
                    "smooth_half_window_cm1": profile.discovery.smoothing_window_cm1,
                    "filter_order": 2,
                }
            )
        else:
            raise ValueError(f"Unsupported baseline challenger: {method!r}.")
    return replace(
        primary,
        method=method,
        parameters=parameters,
        provider="pybaselines",
        provider_version="1.2.1",
    )


def _apply_challenger_evidence(
    primary: tuple[PeakCandidate, ...],
    challenger: tuple[PeakCandidate, ...],
    method: str,
    profile: AcquisitionProfile,
    warnings: list[str],
) -> tuple[PeakCandidate, ...]:
    unmatched = set(range(len(challenger)))
    matches: list[tuple[int, int]] = []
    for primary_index, primary_candidate in enumerate(primary):
        choices = [
            challenger_index
            for challenger_index in unmatched
            if abs(
                primary_candidate.center_cm1
                - challenger[challenger_index].center_cm1
            )
            <= profile.discovery.aggregation_tolerance_cm1
        ]
        if not choices:
            continue
        challenger_index = min(
            choices,
            key=lambda index: (
                abs(
                    primary_candidate.center_cm1
                    - challenger[index].center_cm1
                ),
                challenger[index].center_cm1,
                peak_candidate_content_key(challenger[index]),
                challenger[index].candidate_id,
            ),
        )
        unmatched.remove(challenger_index)
        matches.append((primary_index, challenger_index))

    matched_primary = {item[0] for item in matches}
    identity_mismatch = (
        len(matched_primary) != len(primary)
        or bool(unmatched)
        or len(primary) != len(challenger)
    )
    flags_by_id: dict[str, set[CandidateFlag]] = {
        item.candidate_id: set(item.flags) for item in primary
    }
    challenge = profile.discovery.challengers
    if identity_mismatch:
        warnings.append(
            f"challenge:{method}:count_mismatch:primary={len(primary)}:challenger={len(challenger)}:matched={len(matches)}"
        )
        if challenge.count_mismatch_is_sensitive:
            for item in primary:
                flags_by_id[item.candidate_id].add("baseline_sensitive")

    for primary_index, challenger_index in matches:
        primary_candidate = primary[primary_index]
        challenger_candidate = challenger[challenger_index]
        candidate_flags = flags_by_id[primary_candidate.candidate_id]
        center_drift = abs(
            primary_candidate.center_cm1 - challenger_candidate.center_cm1
        )
        if primary_candidate.width_cm1 is None or primary_candidate.width_cm1 <= 0:
            center_threshold = challenge.center_drift_cm1
        else:
            center_threshold = max(
                challenge.center_drift_cm1,
                0.25 * primary_candidate.width_cm1,
            )
        if center_drift > center_threshold:
            candidate_flags.add("baseline_sensitive")
            warnings.append(
                f"challenge:{method}:{primary_candidate.candidate_id}:center_drift={center_drift:.17g}:threshold={center_threshold:.17g}"
            )

        primary_width = primary_candidate.width_cm1
        challenger_width = challenger_candidate.width_cm1
        if (
            primary_width is None
            or not np.isfinite(primary_width)
            or primary_width <= 0
            or challenger_width is None
            or not np.isfinite(challenger_width)
            or challenger_width <= 0
        ):
            candidate_flags.add("width_unavailable")
            candidate_flags.add("baseline_sensitive")
            missing = (
                "both"
                if primary_width is None and challenger_width is None
                else "primary"
                if primary_width is None
                else "challenger"
            )
            warnings.append(
                f"challenge:{method}:{primary_candidate.candidate_id}:width_unavailable={missing}"
            )
        else:
            relative_drift = abs(challenger_width - primary_width) / primary_width
            if relative_drift > challenge.width_relative_drift:
                candidate_flags.add("baseline_sensitive")
                warnings.append(
                    f"challenge:{method}:{primary_candidate.candidate_id}:width_relative_drift={relative_drift:.17g}:threshold={challenge.width_relative_drift:.17g}"
                )

    return tuple(
        replace(item, flags=_ordered_flags(flags_by_id[item.candidate_id]))
        for item in primary
    )


def discover_peak_candidates_from_background(
    background: "DiscoveryBackground", profile: AcquisitionProfile, *,
    cancel_check: CancelCheck | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> CandidateSet:
    """Detect from the prepared native-grid correction without re-estimation."""
    from .discovery_background import discover_peak_candidates_from_background as detect

    return detect(background, profile, cancel_check=cancel_check, progress_callback=progress_callback)


def discover_peak_candidates(
    records: list[SpectralRecord],
    profile: AcquisitionProfile,
    provider: BaselineProvider | None = None,
    *,
    cancel_check: CancelCheck | None = None,
) -> CandidateSet:
    """Discover count-independent peak evidence without mutating input records."""
    _check_cancel(cancel_check)
    validate_acquisition_profile(profile)
    if profile.discovery.baseline.method == "asls":
        raise ValueError("needs_baseline_review")
    working = _working_records(records)
    _check_cancel(cancel_check)
    baseline_provider: BaselineProvider = (
        ProjectBaselineProvider(
            maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio
        )
        if provider is None
        else provider
    )
    warnings: list[str] = []
    if not working:
        return CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=(),
            config=profile.discovery,
            record_ids=(),
            record_digests=(),
            warnings=(),
        )
    full_domain = _common_working_domain(working)
    effective_range = full_domain
    required_points = max(
        3,
        profile.region_search.minimum_points_for_score,
    )
    adequately_sampled = tuple(
        record
        for record in working
        if np.count_nonzero(
            (record.x >= effective_range[0]) & (record.x <= effective_range[1])
        )
        >= required_points
    )
    adequately_sampled_ids = {record.record_id for record in adequately_sampled}
    for record in working:
        if record.record_id not in adequately_sampled_ids:
            warnings.append(
                f"record:{record.record_id}:quarantined_insufficient_shared_coverage"
            )
    if not adequately_sampled:
        raise ValueError(
            "No spectral records have sufficient shared full-range coverage."
        )
    working = adequately_sampled
    effective_range = _common_working_domain(working)
    if effective_range[0] >= effective_range[1]:
        raise ValueError(
            "Retained spectral records do not share a usable full-range domain."
        )
    candidate_filter = profile.region_search.candidate_filter_cm1
    if candidate_filter is not None and (
        candidate_filter[0] < effective_range[0]
        or candidate_filter[1] > effective_range[1]
    ):
        raise ValueError(
            f"Requested candidate filter {candidate_filter[0]:g}-{candidate_filter[1]:g} "
            f"cm^-1 is outside shared native coverage "
            f"{effective_range[0]:g}-{effective_range[1]:g} cm^-1."
        )
    effective_profile = replace(
        profile,
        region_search=replace(
            profile.region_search,
            search_range_cm1=effective_range,
        ),
    )
    warnings.append(
        "full_shared_spectral_range:"
        f"lower={effective_range[0]:.17g}:upper={effective_range[1]:.17g}"
    )

    primary_filter_counts: dict[str, int] = {}
    primary = _discover_for_spec(
        working,
        effective_profile,
        baseline_provider,
        effective_profile.discovery.baseline,
        warnings,
        cancel_check,
        role="primary",
        filter_counts_out=primary_filter_counts,
    )
    challengers = effective_profile.discovery.challengers
    if challengers.enabled:
        for method in challengers.methods:
            _check_cancel(cancel_check)
            challenger = _discover_for_spec(
                working,
                effective_profile,
                baseline_provider,
                _challenger_spec(method, effective_profile),
                warnings,
                cancel_check,
                role="challenger",
            )
            primary = _apply_challenger_evidence(
                primary,
                challenger,
                method,
                effective_profile,
                warnings,
            )
            _check_cancel(cancel_check)

    _check_cancel(cancel_check)
    if candidate_filter is not None:
        discovered_count = primary_filter_counts.get("discovered", len(primary))
        primary = tuple(
            item for item in primary
            if candidate_filter[0] <= item.center_cm1 <= candidate_filter[1]
        )
        warnings.append(
            f"candidate_filter_applied:lower={candidate_filter[0]:.17g}:"
            f"upper={candidate_filter[1]:.17g}:retained={len(primary)}:"
            f"discovered={discovered_count}"
        )
        if not primary:
            warnings.append("candidate_filter_empty:review_filter_or_select_manual_region")
    elif not primary:
        warnings.append(
            "no_candidates_found:manual_or_fallback_region_review_required"
        )
    retained_ids = {item.record_id for item in working}
    return CandidateSet(
        search_range_cm1=effective_range,
        candidates=primary,
        config=profile.discovery,
        record_ids=tuple(item.record_id for item in working),
        record_digests=record_content_digests([
            record for record in records
            if record.filepath in retained_ids
        ]),
        warnings=tuple(sorted(set(warnings))),
    )
