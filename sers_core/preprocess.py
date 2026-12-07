from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from numbers import Real
from typing import TYPE_CHECKING, Any, Mapping, NotRequired, Tuple, TypedDict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from scipy.signal import find_peaks, peak_widths, savgol_filter

from .types import (
    BaselineResult,
    BaselineSpec,
    CancelCheck,
    SpectralRecord,
    _is_frozen_json_mapping,
    canonical_sha256,
)

if TYPE_CHECKING:
    from .config import AnalysisConfig

DESPIKE_ALGORITHM = "guarded_modified_z_aggregate_edges/v4"
ENDPOINT_LEVELING_ALGORITHM = "robust_edge_median_linear_tilt/v1"
FULL_RANGE_PREPROCESSING_SCHEMA = "nir-full-range-preprocessing/v2"
FULL_RANGE_PREPROCESSING_ORDER = (
    "sort_native_full_range",
    "despike_full_range",
    "endpoint_level_full_range",
    "optional_normalization_full_range",
)

ANALYSIS_WAVENUMBER_RANGE: Tuple[float, float] = (2000.0, 2400.0)

def first_difference_mad_sigma(values: np.ndarray) -> float:
    """Estimate first-difference MAD sigma with an intensity-relative precision floor."""
    values = np.asarray(values, dtype=np.float64)
    scale = float(np.max(np.abs(values), initial=0.0))
    precision = np.finfo(np.float64)
    floor = max(precision.tiny, precision.eps * scale) if scale > 0.0 else precision.eps
    differences = np.diff(values)
    if differences.size == 0:
        return float(floor)
    difference_median = float(np.median(differences))
    estimate = (
        1.4826
        * float(np.median(np.abs(differences - difference_median)))
        / np.sqrt(2.0)
    )
    return max(estimate, float(floor))


class DespikeInputError(ValueError):
    """Raised when despiking input cannot be interpreted safely."""


class DespikeAudit(TypedDict):
    algorithm: str
    aggregate_candidates: list[dict[str, Any]]
    unrepaired_proposals: NotRequired[list[dict[str, Any]]]
    input_sha256: NotRequired[str]
    output_sha256: NotRequired[str]
    corrected_values_before: NotRequired[list[float]]
    corrected_values_after: NotRequired[list[float]]
    enabled: bool
    threshold: float
    max_passes: int
    max_width_cm1: float
    index_space: str
    candidate_indices: list[int]
    corrected_indices: list[int]
    rejected_indices: list[int]
    candidate_wavenumbers: list[float]
    corrected_wavenumbers: list[float]
    rejected_wavenumbers: list[float]
    rejection_reasons: dict[str, str]


def _validate_despike_input(
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
    max_passes: int,
    max_width_cm1: float,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1:
        raise DespikeInputError("x and y must be one-dimensional.")
    if x_values.size != y_values.size:
        raise DespikeInputError("x and y must have the same length.")
    if x_values.size < 3:
        raise DespikeInputError("x and y must contain at least three samples.")
    if not np.isfinite(x_values).all() or not np.isfinite(y_values).all():
        raise DespikeInputError("x and y must contain only finite values.")
    if not np.all(np.diff(x_values) > 0):
        raise DespikeInputError("x must be strictly increasing.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("despike threshold must be a finite positive real number.")
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes <= 0:
        raise ValueError("despike max_passes must be a positive integer.")
    if (
        isinstance(max_width_cm1, bool)
        or not isinstance(max_width_cm1, Real)
        or not np.isfinite(max_width_cm1)
        or max_width_cm1 <= 0
    ):
        raise ValueError(
            "despike max_width_cm1 must be a finite positive real number."
        )
    return x_values, y_values


def _despike_components(
    x: np.ndarray,
    differences: np.ndarray,
    high_edges: np.ndarray,
) -> list[tuple[list[int], float, bool]]:
    edge_positions = [int(index) for index in high_edges]
    opposite_pairs = [
        (left, right)
        for left, right in zip(edge_positions, edge_positions[1:])
        if np.sign(differences[left]) != np.sign(differences[right])
    ]

    paired_edges: list[tuple[int, int]] = []
    for index, (left, right) in enumerate(opposite_pairs):
        touches_previous = (
            index > 0
            and opposite_pairs[index - 1][1] == left
        )
        touches_next = (
            index + 1 < len(opposite_pairs)
            and opposite_pairs[index + 1][0] == right
        )
        if (
            (touches_previous or touches_next)
            and right > left + 1
        ):
            continue
        paired_edges.append((left, right))

    components: list[tuple[list[int], float, bool]] = []
    used_edges = {edge for pair in paired_edges for edge in pair}
    edge_set = set(edge_positions)
    for left, right in paired_edges:
        # Include contiguous rising/falling impulse edges. Otherwise a
        # non-flat three-pixel impulse supplies its own contaminated shoulders.
        expanded_left, expanded_right = left, right
        while expanded_left - 1 in edge_set and np.sign(differences[expanded_left - 1]) == np.sign(differences[expanded_left]):
            expanded_left -= 1
        while expanded_right + 1 in edge_set and np.sign(differences[expanded_right + 1]) == np.sign(differences[expanded_right]):
            expanded_right += 1
        # A longer resolved feature keeps its original apex candidate and
        # shoulder protection; it is never relabelled as a short impulse.
        if expanded_right - expanded_left <= 3:
            left, right = expanded_left, expanded_right
        used_edges.update((left, right))
        points = list(range(left + 1, right + 1))
        first = points[0]
        last = points[-1]
        width = float(x[right] - x[left])
        if len(points) == 1:
            width = max(
                float(x[first] - x[first - 1]),
                float(x[first + 1] - x[first]),
            )
        elif first > 0 and last < x.size - 1:
            width = max(
                width,
                float(x[first] - x[first - 1]),
                float(x[last + 1] - x[last]),
            )
        components.append((points, width, False))

    if edge_positions and edge_positions[0] == 0 and 0 not in used_edges:
        components.append(([0], 0.0, True))
    last_edge = differences.size - 1
    if edge_positions and edge_positions[-1] == last_edge and last_edge not in used_edges:
        components.append(([differences.size], 0.0, True))
    return sorted(components, key=lambda component: component[0][0])


def _aggregate_despike_components(
    x: np.ndarray,
    differences: np.ndarray,
    median_difference: float,
    mad: float,
    threshold: float,
    max_width_cm1: float,
) -> list[tuple[list[int], float, bool, dict[str, Any]]]:
    """Propose short excursions whose rise/fall is spread over several edges.

    Each monotone leg must separately exceed the unchanged edge threshold.
    Dividing its edge sum by sqrt(edge count) penalizes spread; this score
    is candidate evidence, not a calibrated probability. Every proposal
    still passes the existing local significance and resolved-shape guards.
    """
    centered = differences - median_difference
    candidates = []
    for count in (2, 3):
        if centered.size < count + 1:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(centered, count + 1)
        for apex in range(1, count + 1):
            rising, falling = windows[:, :apex], windows[:, apex:]
            positive = np.all(rising > 0, axis=1) & np.all(falling < 0, axis=1)
            negative = np.all(rising < 0, axis=1) & np.all(falling > 0, axis=1)
            left_scores = 0.6745 * np.abs(rising.sum(axis=1)) / (mad * np.sqrt(apex))
            right_scores = 0.6745 * np.abs(falling.sum(axis=1)) / (mad * np.sqrt(count + 1 - apex))
            for start in np.flatnonzero((positive | negative) & (left_scores > threshold) & (right_scores > threshold)):
                first, last = int(start + 1), int(start + count)
                width = max(float(x[last] - x[first - 1]), float(x[last + 1] - x[last]))
                if width > max_width_cm1:
                    continue
                points = list(range(first, last + 1))
                evidence = {
                    "indices": points, "apex_index": int(start + apex),
                    "median_difference": float(median_difference),
                    "first_difference_mad": float(mad),
                    "left_score": float(left_scores[start]),
                    "right_score": float(right_scores[start]),
                    "left_edge_count": apex, "right_edge_count": count + 1 - apex,
                    "width_cm1": width,
                    "criterion": "opposing_monotone_edge_sums_over_sqrt_edge_count",
                }
                candidates.append((points, width, False, evidence))
    return candidates


def despike_spectrum(
    x: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float = 8.0,
    max_passes: int = 3,
    max_width_cm1: float = 2.0,
    local_mad_window_points: int | None = None,
) -> tuple[np.ndarray, DespikeAudit]:
    """Repair isolated 1–3-sample impulses without smoothing the spectrum.

    Candidate edges use the first-difference modified Z score described by
    Whitaker and Hayes (2018, doi:10.1016/j.chemolab.2018.06.009). Short
    opposing aggregate legs also enter at the same threshold. Additional
    width, sign and resolved-shoulder guards preserve peaks with resolved
    shoulders; unresolved narrow physical peaks can remain indistinguishable
    from impulses. Negative impulses receive the same guards.
    """
    if local_mad_window_points is not None and (
        isinstance(local_mad_window_points, bool)
        or not isinstance(local_mad_window_points, int)
        or local_mad_window_points < 1
    ):
        raise ValueError("despike local_mad_window_points must be a positive integer or None.")
    x_values, y_values = _validate_despike_input(
        x,
        y,
        threshold,
        max_passes,
        max_width_cm1,
    )
    corrected = y_values.copy()
    candidate_indices: set[int] = set()
    corrected_indices: set[int] = set()
    rejected_indices: set[int] = set()
    rejection_reasons: dict[str, str] = {}
    aggregate_candidates: dict[tuple[int, ...], dict[str, Any]] = {}
    unrepaired_proposals: dict[tuple[int, ...], dict[str, Any]] = {}

    for _ in range(max_passes):
        differences = np.diff(corrected)
        median_difference = float(np.median(differences))
        deviations = np.abs(differences - median_difference)
        mad = float(np.median(deviations))
        scale_floor = np.finfo(float).eps * max(float(np.max(np.abs(corrected))), 1.0) * 16.0
        zero_mad = mad <= scale_floor
        noise_scale = max(1.4826 * mad / np.sqrt(2.0), scale_floor)
        if zero_mad:
            high_edges = np.flatnonzero(deviations > scale_floor)
        else:
            scores = 0.6745 * deviations / mad
            high_edges = np.flatnonzero(scores > threshold)
        primitive_components = _despike_components(
            x_values,
            differences - median_difference,
            high_edges,
        )
        edge_points = {point for points, _, _ in primitive_components for point in points}
        supplemental_points: set[int] = set()
        if not zero_mad:
            existing_points = {point for points, _, _ in primitive_components for point in points}
            for points, width, endpoint, evidence in _aggregate_despike_components(
                x_values, differences, median_difference, mad, threshold, max_width_cm1,
            ):
                if existing_points.intersection(
                    [points[0] - 1, *points, points[-1] + 1]
                ):
                    continue
                aggregate_candidates.setdefault(tuple(points), evidence)
                primitive_components.append((points, width, endpoint))
            primitive_components.sort(key=lambda component: component[0][0])
        if not primitive_components:
            break
        topology_components: list[tuple[list[int], float, bool]] = []
        for points, component_width, is_endpoint in primitive_components:
            if (
                topology_components
                and not is_endpoint
                and not topology_components[-1][2]
                and points[0] <= topology_components[-1][0][-1] + 1
            ):
                previous_points, _, _ = topology_components[-1]
                merged_points = list(
                    range(
                        min(previous_points[0], points[0]),
                        max(previous_points[-1], points[-1]) + 1,
                    )
                )
                first = merged_points[0]
                last = merged_points[-1]
                merged_width = float(x_values[last] - x_values[first - 1])
                if last < x_values.size - 1:
                    merged_width = max(
                        merged_width,
                        float(x_values[last + 1] - x_values[last]),
                    )
                topology_components[-1] = (
                    merged_points,
                    merged_width,
                    False,
                )
            else:
                topology_components.append(
                    (points, component_width, is_endpoint)
                )

        components: list[tuple[list[int], float, bool, bool]] = []
        for points, component_width, is_endpoint in topology_components:
            if corrected_indices and any(
                points[0] - 1 <= corrected_index <= points[-1] + 1
                for corrected_index in corrected_indices
            ):
                continue
            if is_endpoint:
                components.append((points, component_width, True, False))
                continue

            first = points[0]
            last = points[-1]
            if local_mad_window_points is None:
                outsider_offsets = [first - 2, first - 1, last + 1, last + 2]
            else:
                window = int(local_mad_window_points)
                outsider_offsets = [
                    *range(first - window, first),
                    *range(last + 1, last + window + 1),
                ]
            outsider_indices = np.asarray(outsider_offsets, dtype=int)
            outsider_indices = np.unique(
                outsider_indices[
                    (outsider_indices >= 0)
                    & (outsider_indices < corrected.size)
                ]
            )
            outsider_values = corrected[outsider_indices]
            local_median = float(np.median(outsider_values))
            local_mad = float(
                np.median(np.abs(outsider_values - local_median))
            )
            local_floor = (
                np.finfo(float).eps
                * max(float(np.max(np.abs(outsider_values))), 1.0)
                * 16.0
            )
            local_scale = max(1.4826 * local_mad, local_floor)
            local_baseline = np.interp(
                x_values[points],
                x_values[[first - 1, last + 1]],
                corrected[[first - 1, last + 1]],
            )
            residuals = np.abs(corrected[points] - local_baseline)
            surviving_points = [
                point
                for point, residual in zip(points, residuals)
                if float(residual) > threshold * local_scale
            ]
            if not surviving_points:
                unrepaired_proposals[tuple(points)] = {
                    "indices": points,
                    "residuals": residuals.tolist(),
                    "threshold": float(threshold * local_scale),
                    "reason": "local_significance",
                }
                # Only an already isolated high-edge impulse may use the
                # pass-level noise when elevated neighbors inflate local MAD.
                # Spread/aggregate proposals retain their original local gate.
                if (
                    zero_mad or len(points) > 3
                    or (len(points) > 1 and component_width > max_width_cm1)
                    or not set(points).issubset(edge_points)
                ):
                    continue
                surviving_points = [
                    point for point, residual in zip(points, residuals)
                    if float(residual) > threshold * noise_scale
                ]
                if not surviving_points:
                    continue
                supplemental_points.update(surviving_points)

            surviving_runs: list[list[int]] = []
            for point in surviving_points:
                if surviving_runs and point == surviving_runs[-1][-1] + 1:
                    surviving_runs[-1].append(point)
                else:
                    surviving_runs.append([point])

            for run in surviving_runs:
                run_first = run[0]
                run_last = run[-1]
                run_width = float(
                    x_values[run_last] - x_values[run_first - 1]
                )
                if run_last < x_values.size - 1:
                    run_width = max(
                        run_width,
                        float(
                            x_values[run_last + 1]
                            - x_values[run_last]
                        ),
                    )

                ambiguous_shape = False
                if 1 < run_first and run_last < corrected.size - 2:
                    shape_indices = np.asarray(
                        [run_first - 1, *run, run_last + 1],
                        dtype=int,
                    )
                    outer_indices = np.asarray(
                        [run_first - 2, run_last + 2],
                        dtype=int,
                    )
                    shape_baseline = np.interp(
                        x_values[shape_indices],
                        x_values[outer_indices],
                        corrected[outer_indices],
                    )
                    shape_residuals = (
                        corrected[shape_indices] - shape_baseline
                    )
                    center_residual = float(np.median(shape_residuals[1:-1]))
                    shoulder_residuals = shape_residuals[[0, -1]]
                    shape_floor = (
                        np.finfo(float).eps
                        * max(
                            float(
                                np.max(
                                    np.abs(
                                        corrected[
                                            run_first - 2 : run_last + 3
                                        ]
                                    )
                                )
                            ),
                            1.0,
                        )
                        * 16.0
                    )
                    ambiguous_shape = (
                        center_residual != 0.0
                        and np.all(
                            np.sign(shoulder_residuals)
                            == np.sign(center_residual)
                        )
                        and float(np.min(np.abs(shoulder_residuals)))
                        # Noise with coincidentally matching signs is not
                        # resolved shoulder evidence. Three noise sigmas on
                        # BOTH sides still protect a sampled narrow peak.
                        > max(shape_floor, 3.0 * noise_scale)
                    )
                components.append(
                    (run, run_width, False, ambiguous_shape)
                )

        repairable_runs: list[list[int]] = []
        for points, component_width, is_endpoint, ambiguous_shape in components:
            same_sign = True
            if not is_endpoint and len(points) > 1:
                local_baseline = np.interp(
                    x_values[points],
                    x_values[[points[0] - 1, points[-1] + 1]],
                    corrected[[points[0] - 1, points[-1] + 1]],
                )
                signs = np.sign(corrected[points] - local_baseline)
                same_sign = bool(np.all(signs == signs[0]) and signs[0] != 0.0)
            if zero_mad:
                reason = "zero_mad"
            elif is_endpoint:
                reason = "endpoint"
            elif len(points) > 1 and component_width > max_width_cm1:
                reason = "over_width"
            elif len(points) > 3 or not same_sign:
                reason = "multi_sample"
            elif ambiguous_shape:
                reason = "ambiguous_shape"
            else:
                reason = ""

            if reason and set(points).issubset(supplemental_points):
                unrepaired_proposals.setdefault(tuple(points), {"indices": points})["reason"] = reason
                continue
            candidate_indices.update(points)
            if reason:
                for point in points:
                    rejected_indices.add(point)
                    rejection_reasons[str(point)] = reason
            else:
                repairable_runs.append(points)

        if not repairable_runs:
            break
        pass_values = corrected.copy()
        for points in repairable_runs:
            # Interpolate the whole run from untouched exterior samples;
            # point-by-point repair would leak another impulse into the result.
            exterior = [points[0] - 1, points[-1] + 1]
            corrected[points] = np.interp(
                x_values[points], x_values[exterior], pass_values[exterior]
            )
            corrected_indices.update(points)

    sorted_candidates = sorted(candidate_indices)
    sorted_corrected = sorted(corrected_indices)
    sorted_rejected = sorted(rejected_indices - corrected_indices)
    audit: DespikeAudit = {
        "algorithm": DESPIKE_ALGORITHM,
        "aggregate_candidates": [aggregate_candidates[key] for key in sorted(aggregate_candidates)],
        "unrepaired_proposals": [
            unrepaired_proposals[key] for key in sorted(unrepaired_proposals)
            if not corrected_indices.intersection(key)
        ],
        "enabled": True,
        "threshold": float(threshold),
        "max_passes": int(max_passes),
        "max_width_cm1": float(max_width_cm1),
        "index_space": "sorted_full_spectrum",
        "candidate_indices": sorted_candidates,
        "corrected_indices": sorted_corrected,
        "rejected_indices": sorted_rejected,
        "candidate_wavenumbers": [
            float(x_values[index]) for index in sorted_candidates
        ],
        "corrected_wavenumbers": [
            float(x_values[index]) for index in sorted_corrected
        ],
        "rejected_wavenumbers": [
            float(x_values[index]) for index in sorted_rejected
        ],
        "rejection_reasons": {
            key: rejection_reasons[key]
            for key in sorted(rejection_reasons, key=int)
            if int(key) not in corrected_indices
        },
    }
    return corrected, audit


def prepare_despiked_record(
    record: SpectralRecord,
    *,
    enabled: bool,
    threshold: float,
    max_passes: int,
    max_width_cm1: float,
) -> SpectralRecord:
    """Return a sorted working copy with a serializable despike audit."""
    x_sorted, y_sorted = sort_spectrum(record)
    if enabled:
        intensities, audit = despike_spectrum(
            x_sorted,
            y_sorted,
            threshold=threshold,
            max_passes=max_passes,
            max_width_cm1=max_width_cm1,
        )
    else:
        intensities = np.asarray(y_sorted, dtype=float).copy()
        audit = {
            "algorithm": DESPIKE_ALGORITHM,
            "aggregate_candidates": [],
            "enabled": False,
            "threshold": float(threshold),
            "max_passes": int(max_passes),
            "max_width_cm1": float(max_width_cm1),
            "index_space": "sorted_full_spectrum",
            "candidate_indices": [],
            "corrected_indices": [],
            "rejected_indices": [],
            "candidate_wavenumbers": [],
            "corrected_wavenumbers": [],
            "rejected_wavenumbers": [],
            "rejection_reasons": {},
        }
    audit["input_sha256"] = _spectrum_array_sha256(x_sorted, y_sorted)
    audit["output_sha256"] = _spectrum_array_sha256(x_sorted, intensities)
    indices = audit["corrected_indices"]
    audit["corrected_values_before"] = [float(y_sorted[index]) for index in indices]
    audit["corrected_values_after"] = [float(intensities[index]) for index in indices]
    metadata = dict(record.metadata)
    metadata["despike"] = audit
    return replace(
        record,
        wavenumbers=np.asarray(x_sorted, dtype=float).copy(),
        intensities=intensities,
        metadata=metadata,
    )


def prepare_despiked_records(
    records: list[SpectralRecord],
    *,
    enabled: bool,
    threshold: float,
    max_passes: int,
    max_width_cm1: float,
    cancel_check: CancelCheck | None = None,
) -> list[SpectralRecord]:
    """Return deterministic sorted working copies for despike-aware decisions."""
    processed: list[SpectralRecord] = []
    for record in records:
        if cancel_check is not None:
            cancel_check()
        processed.append(
            prepare_despiked_record(
                record,
                enabled=enabled,
                threshold=threshold,
                max_passes=max_passes,
                max_width_cm1=max_width_cm1,
            )
        )
        if cancel_check is not None:
            cancel_check()
    return processed


def _spectrum_array_sha256(x: np.ndarray, y: np.ndarray) -> str:
    digest = sha256()
    digest.update(np.asarray([len(x)], dtype="<i8").tobytes())
    digest.update(np.asarray(x, dtype="<f8").tobytes())
    digest.update(np.asarray(y, dtype="<f8").tobytes())
    return digest.hexdigest()


def full_range_preprocessing_provenance(config: AnalysisConfig) -> dict[str, object]:
    return {
        "schema": FULL_RANGE_PREPROCESSING_SCHEMA,
        "normalization": config.spectrum_normalization,
        "despike": {
            "algorithm": DESPIKE_ALGORITHM,
            "enabled": config.despike_enabled,
            "threshold": config.despike_threshold,
            "max_passes": config.despike_max_passes,
            "max_width_cm1": config.despike_max_width_cm1,
        },
        "endpoint_leveling": {
            "enabled": config.endpoint_leveling_enabled,
            "fraction": config.endpoint_leveling_fraction,
            "algorithm": ENDPOINT_LEVELING_ALGORITHM,
            "anchor": "full_range_midpoint",
            "intensity_units": "native",
        },
        "processing_order": list(FULL_RANGE_PREPROCESSING_ORDER),
    }


def level_full_range_endpoints(
    x: np.ndarray,
    y: np.ndarray,
    *,
    enabled: bool = True,
    fraction: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    if (
        x_values.ndim != 1 or y_values.ndim != 1
        or x_values.size != y_values.size or x_values.size < 2
        or not np.isfinite(x_values).all() or not np.isfinite(y_values).all()
        or not np.all(np.diff(x_values) > 0)
    ):
        raise ValueError("Endpoint leveling requires matching finite arrays on increasing native x.")
    if not isinstance(enabled, bool):
        raise ValueError("Endpoint leveling enabled must be a boolean.")
    if (
        isinstance(fraction, bool) or not isinstance(fraction, Real)
        or not np.isfinite(fraction) or not 0.0 < fraction <= 0.25
    ):
        raise ValueError("Endpoint leveling fraction must be finite and in (0, 0.25].")
    span = float(x_values[-1] - x_values[0])
    if not np.isfinite(span):
        raise ValueError("Endpoint leveling source range is not finite.")
    anchor = float(x_values[0] + 0.5 * span)
    minimum_support = min(3, x_values.size // 2)
    maximum_support = x_values.size // 2
    left_count = min(maximum_support, max(minimum_support, int(np.count_nonzero(
        x_values <= x_values[0] + fraction * span
    ))))
    right_count = min(maximum_support, max(minimum_support, int(np.count_nonzero(
        x_values >= x_values[-1] - fraction * span
    ))))
    left = np.arange(left_count)
    right = np.arange(x_values.size - right_count, x_values.size)
    output = y_values.copy()
    slope = 0.0
    status = "disabled" if not enabled else "skipped_insufficient_edge_support"
    if enabled and min(left_count, right_count) >= 3:
        positions = (x_values - anchor) / span
        edge_values = np.concatenate((y_values[left], y_values[right]))
        scale = float(np.max(np.abs(edge_values)))
        if scale > 0.0:
            scaled_y = y_values / scale
            scaled_edges = edge_values / scale
            bound = float(np.ptp(scaled_edges) / (positions[right[0]] - positions[left[-1]]))
            if bound > 0.0:
                def imbalance(tilt: float) -> float:
                    return float(
                        np.median(scaled_y[left] - tilt * positions[left])
                        - np.median(scaled_y[right] - tilt * positions[right])
                    )

                tilt = brentq(
                    imbalance, -bound, bound,
                    xtol=np.finfo(float).tiny, rtol=8.0 * np.finfo(float).eps,
                )
                slope = float((tilt * scale) / span)
                output = y_values - slope * (x_values - anchor)
                if not np.isfinite(output).all() or not np.isfinite(slope):
                    raise ValueError("Endpoint leveling cannot represent finite output in native units.")
        status = "applied"

    def support(indices: np.ndarray) -> dict[str, object]:
        return {
            "indices": indices.tolist(), "count": int(indices.size),
            "range_cm1": [float(x_values[indices[0]]), float(x_values[indices[-1]])],
            "expanded_to_minimum_samples": bool(np.ptp(x_values[indices]) > fraction * span),
        }

    audit = {
        "schema": "nir-endpoint-leveling-audit/v1",
        "enabled": enabled, "status": status, "fraction": float(fraction),
        "algorithm": ENDPOINT_LEVELING_ALGORITHM,
        "source_range_cm1": [float(x_values[0]), float(x_values[-1])],
        "source_sample_count": int(x_values.size),
        "index_space": "sorted_full_native_spectrum",
        "minimum_edge_samples": 3,
        "left_support": support(left), "right_support": support(right),
        "input_endpoint_levels": [float(np.median(y_values[left])), float(np.median(y_values[right]))],
        "output_endpoint_levels": [float(np.median(output[left])), float(np.median(output[right]))],
        "input_endpoint_intensities": [float(y_values[0]), float(y_values[-1])],
        "output_endpoint_intensities": [float(output[0]), float(output[-1])],
        "anchor_wavenumber_cm1": anchor,
        "slope_intensity_per_cm1": slope,
        "transform": "y_out = y_in - slope_intensity_per_cm1 * (x - anchor_wavenumber_cm1)",
        "intensity_units": "native", "rescaled": False,
        "processing_order": list(FULL_RANGE_PREPROCESSING_ORDER[:3]),
        "input_sha256": _spectrum_array_sha256(x_values, y_values),
        "output_sha256": _spectrum_array_sha256(x_values, output),
    }
    return output, audit


def prepare_endpoint_leveled_record(
    record: SpectralRecord, *, enabled: bool, fraction: float,
) -> SpectralRecord:
    x_sorted, y_sorted = sort_spectrum(record)
    intensities, audit = level_full_range_endpoints(
        x_sorted, y_sorted, enabled=enabled, fraction=fraction,
    )
    metadata = dict(record.metadata)
    metadata["endpoint_leveling"] = audit
    metadata["preprocessing_schema"] = FULL_RANGE_PREPROCESSING_SCHEMA
    metadata["processing_order"] = list(FULL_RANGE_PREPROCESSING_ORDER)
    return replace(record, wavenumbers=x_sorted.copy(), intensities=intensities, metadata=metadata)


def replay_full_range_preprocessing(
    raw_record: SpectralRecord, processed_metadata: Mapping[str, object],
) -> dict[str, np.ndarray]:
    despike = processed_metadata.get("despike")
    leveling = processed_metadata.get("endpoint_leveling")
    if not isinstance(despike, dict) or not isinstance(leveling, dict):
        raise ValueError("Full-range preprocessing replay requires both stage audits.")
    if despike.get("algorithm") != DESPIKE_ALGORITHM:
        raise ValueError("Full-range preprocessing replay requires the current despike algorithm version.")
    try:
        despiked_record = prepare_despiked_record(
            raw_record, enabled=despike["enabled"], threshold=despike["threshold"],
            max_passes=despike["max_passes"], max_width_cm1=despike["max_width_cm1"],
        )
        leveled_record = prepare_endpoint_leveled_record(
            despiked_record, enabled=leveling["enabled"], fraction=leveling["fraction"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Full-range preprocessing audit is incomplete or invalid.") from exc
    if canonical_sha256(despiked_record.metadata["despike"]) != canonical_sha256(despike):
        raise ValueError("Despike audit does not match the native source and recorded settings.")
    if canonical_sha256(leveled_record.metadata["endpoint_leveling"]) != canonical_sha256(leveling):
        raise ValueError("Endpoint leveling audit does not match the full-range despiked source.")
    x, raw = sort_spectrum(raw_record)
    return {
        "x": x.copy(), "raw": raw.copy(),
        "despiked": despiked_record.intensities.copy(),
        "leveled": leveled_record.intensities.copy(),
    }


def als_baseline(
    y: np.ndarray,
    lam: float = 1e5,
    p: float = 0.001,
    niter: int = 10,
    *,
    cancel_check: CancelCheck | None = None,
) -> np.ndarray:
    if cancel_check is not None:
        cancel_check()
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("ALS lambda must be finite and positive.")
    if not np.isfinite(p) or not 0 < p < 1:
        raise ValueError("ALS p must be finite and between zero and one.")
    if niter <= 0:
        raise ValueError("ALS iteration count must be positive.")
    if y.size == 0:
        return np.asarray([], dtype=float)
    if y.size < 3:
        return np.linspace(y[0], y[-1], y.size)

    length = y.size
    second_diff = sp.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(length, length - 2))
    weights = np.ones(length, dtype=float)

    for _ in range(niter):
        if cancel_check is not None:
            cancel_check()
        weighted_matrix = sp.spdiags(weights, 0, length, length)
        penalty = (weighted_matrix + lam * (second_diff @ second_diff.T)).tocsc()
        baseline = spla.spsolve(penalty, weights * y)
        if not np.all(np.isfinite(baseline)):
            raise ValueError("ALS baseline solve produced non-finite values.")
        if cancel_check is not None:
            cancel_check()
        weights = np.where(y > baseline, p, 1.0 - p)

    return np.asarray(baseline, dtype=float)


def arpls_baseline(
    y: np.ndarray,
    lam: float = 1e5,
    ratio: float = 1e-6,
    niter: int = 50,
    *,
    cancel_check: CancelCheck | None = None,
) -> np.ndarray:
    """arPLS baseline for fluorescence-heavy spectra.

    Reference behavior follows Baek et al. (2015): iteratively reweighted
    smoothing where negative residual statistics set logistic weights.
    """
    if cancel_check is not None:
        cancel_check()
    if y.size == 0:
        return np.asarray([], dtype=float)
    if y.size < 3:
        return np.linspace(y[0], y[-1], y.size)

    length = y.size
    second_diff = sp.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(length, length - 2))
    smooth_penalty = lam * (second_diff @ second_diff.T)
    weights = np.ones(length, dtype=float)

    for _ in range(max(1, int(niter))):
        if cancel_check is not None:
            cancel_check()
        weighted_matrix = sp.spdiags(weights, 0, length, length)
        system_matrix = (weighted_matrix + smooth_penalty).tocsc()
        baseline = spla.spsolve(system_matrix, weights * y)
        if not np.all(np.isfinite(baseline)):
            raise ValueError("arPLS baseline solve produced non-finite values.")
        if cancel_check is not None:
            cancel_check()
        residual = y - baseline
        negative = residual[residual < 0]
        if negative.size == 0:
            break

        neg_mean = float(np.mean(negative))
        neg_std = float(np.std(negative))
        if neg_std <= 0:
            break

        exponent = 2.0 * (residual - (2.0 * neg_std - neg_mean)) / neg_std
        exponent = np.clip(exponent, -60.0, 60.0)
        new_weights = 1.0 / (1.0 + np.exp(exponent))
        denom = np.linalg.norm(weights)
        rel_change = float(np.linalg.norm(new_weights - weights) / denom) if denom > 0 else np.inf
        weights = new_weights
        if rel_change < ratio:
            break

    return np.asarray(baseline, dtype=float)


def linear_endpoint_baseline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.asarray([], dtype=float)
    if x.size == 1:
        return np.full(1, float(y[0]), dtype=float)
    return np.interp(x, [x[0], x[-1]], [y[0], y[-1]])


_PYBASELINES_VERSION = "1.2.1"
_PYBASELINES_METHODS = {"arpls", "asls", "iarpls", "rolling_ball", "snip"}
_WHITTAKER_METHODS = {"arpls", "asls", "iarpls"}


def _finite_provider_number(
    method: str,
    parameters: dict[str, object],
    name: str,
    *,
    positive: bool = True,
    allow_none: bool = False,
) -> float | None:
    value = parameters[name]
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{method} parameter {name} must be finite.")
    number = float(value)
    if positive and number <= 0:
        raise ValueError(f"{method} parameter {name} must be positive.")
    return number


def _positive_provider_integer(
    method: str,
    parameters: dict[str, object],
    name: str,
) -> int:
    value = parameters[name]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{method} parameter {name} must be a positive integer.")
    return value


def _provider_parameters(spec: BaselineSpec) -> dict[str, object]:
    if not _is_frozen_json_mapping(spec.parameters):
        raise ValueError(
            "BaselineSpec.parameters must be a canonical immutable FrozenJsonMap."
        )
    parameters = dict(spec.parameters)
    method = spec.method
    schemas = {
        "endpoint": set(),
        "arpls": {
            "lam", "tol", "max_iter", "diff_order",
            "reference_dx_cm1",
            "stability_comparison_max_iter",
            "stability_max_difference_noise_ratio",
        },
        "asls": {"lam", "p", "tol", "max_iter", "diff_order", "reference_dx_cm1"},
        "iarpls": {
            "lam", "tol", "max_iter", "diff_order",
            "reference_dx_cm1",
            "stability_comparison_max_iter",
            "stability_max_difference_noise_ratio",
        },
        "rolling_ball": {"half_window_cm1", "smooth_half_window_cm1"},
        "snip": {
            "max_half_window_cm1",
            "decreasing",
            "smooth_half_window_cm1",
            "filter_order",
        },
    }
    if method not in schemas:
        raise ValueError(f"Unsupported baseline method: {method!r}.")
    keys = set(parameters)
    if method in {"arpls", "iarpls"}:
        provider_keys = {"lam", "tol", "max_iter", "diff_order"}
        optional_dx = {"reference_dx_cm1"}
        stability_keys = {
            "stability_comparison_max_iter",
            "stability_max_difference_noise_ratio",
        }
        allowed_sets = {
            frozenset(provider_keys),
            frozenset(provider_keys | optional_dx),
            frozenset(provider_keys | stability_keys),
            frozenset(provider_keys | optional_dx | stability_keys),
        }
        if keys not in allowed_sets:
            raise ValueError(
                f"{method} baseline parameters must contain provider parameters and "
                "either both or neither stability policy parameters."
            )
    elif method == "asls":
        if keys not in {frozenset(schemas["asls"] - {"reference_dx_cm1"}), frozenset(schemas["asls"])}:
            expected = "/".join(sorted(schemas[method] - {"reference_dx_cm1"}))
            raise ValueError(f"{method} baseline parameters must contain {expected}.")
    elif keys != schemas[method]:
        expected = "/".join(sorted(schemas[method])) or "no parameters"
        raise ValueError(f"{method} baseline parameters must contain exactly {expected}.")

    if method in _WHITTAKER_METHODS:
        _finite_provider_number(method, parameters, "lam")
        tolerance = _finite_provider_number(
            method,
            parameters,
            "tol",
            positive=False,
        )
        if method != "asls" and tolerance == 0:
            raise ValueError(f"{method} parameter tol must be positive.")
        if tolerance is not None and tolerance < 0:
            raise ValueError(f"{method} parameter tol must be non-negative.")
        max_iter_value = _positive_provider_integer(method, parameters, "max_iter")
        _positive_provider_integer(method, parameters, "diff_order")
        if "reference_dx_cm1" in parameters:
            _finite_provider_number(method, parameters, "reference_dx_cm1")
        if method in {"arpls", "iarpls"} and "stability_comparison_max_iter" in parameters:
            comparison_max_iter = _positive_provider_integer(
                method, parameters, "stability_comparison_max_iter",
            )
            max_diff_ratio = _finite_provider_number(
                method, parameters, "stability_max_difference_noise_ratio",
            )
            if (
                comparison_max_iter <= max_iter_value
                or max_diff_ratio is None
                or max_diff_ratio <= 0.0
            ):
                raise ValueError(
                    f"{method} output stability policy requires stability_comparison_max_iter > max_iter "
                    "and a positive stability_max_difference_noise_ratio."
                )
        if method == "asls":
            probability = _finite_provider_number(method, parameters, "p")
            if probability is None or probability >= 1:
                raise ValueError("asls parameter p must be between zero and one.")
    elif method == "rolling_ball":
        _finite_provider_number(method, parameters, "half_window_cm1")
        _finite_provider_number(method, parameters, "smooth_half_window_cm1")
    elif method == "snip":
        _finite_provider_number(method, parameters, "max_half_window_cm1")
        _finite_provider_number(
            method,
            parameters,
            "smooth_half_window_cm1",
            allow_none=True,
        )
        if not isinstance(parameters["decreasing"], bool):
            raise ValueError("snip parameter decreasing must be bool.")
        filter_order = parameters["filter_order"]
        if (
            isinstance(filter_order, bool)
            or not isinstance(filter_order, int)
            or filter_order not in {2, 4, 6, 8}
        ):
            raise ValueError("snip parameter filter_order must be 2, 4, 6, or 8.")
    return parameters


def _validate_provider_spec(spec: BaselineSpec) -> dict[str, object]:
    if (
        isinstance(spec.context_pad_cm1, bool)
        or not isinstance(spec.context_pad_cm1, Real)
        or not np.isfinite(spec.context_pad_cm1)
        or spec.context_pad_cm1 < 0
    ):
        raise ValueError("BaselineSpec.context_pad_cm1 must be finite and non-negative.")
    if spec.irregular_grid_policy != "uniform_baseline_interpolation":
        raise ValueError("BaselineSpec.irregular_grid_policy is invalid.")
    if spec.method == "endpoint":
        if (
            spec.provider != "project_endpoint"
            or spec.provider_version != "project-endpoint/v1"
        ):
            raise ValueError("endpoint baseline requires project_endpoint/v1 provider.")
    elif spec.method in _PYBASELINES_METHODS:
        if spec.provider != "pybaselines" or spec.provider_version != _PYBASELINES_VERSION:
            raise ValueError(
                f"{spec.method} baseline requires pybaselines {_PYBASELINES_VERSION} provider."
            )
    else:
        raise ValueError(f"Unsupported baseline method: {spec.method!r}.")
    return _provider_parameters(spec)


def _half_window_samples(window_cm1: float, spacing_cm1: float) -> int:
    ratio = float(window_cm1 / spacing_cm1)
    nearest = int(round(ratio))
    if np.isclose(ratio, nearest, rtol=1e-12, atol=1e-12):
        return max(1, nearest)
    return max(1, int(np.ceil(ratio)))


def _uniform_grid(
    x: np.ndarray,
    y: np.ndarray,
    spacing_cm1: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    span_ratio = float((x[-1] - x[0]) / spacing_cm1)
    nearest = int(round(span_ratio))
    intervals = (
        nearest
        if np.isclose(span_ratio, nearest, rtol=1e-12, atol=1e-12)
        else int(np.ceil(span_ratio))
    )
    intervals = max(1, intervals)
    uniform_x = x[0] + spacing_cm1 * np.arange(intervals + 1, dtype=np.float64)
    uniform_y = np.interp(uniform_x, x, y)
    right_extension = max(0.0, float(uniform_x[-1] - x[-1]))
    return uniform_x, uniform_y, right_extension


def _diagnostic_numbers_are_finite(value: object) -> bool:
    if isinstance(value, Mapping):
        return all(_diagnostic_numbers_are_finite(item) for item in value.values())
    if isinstance(value, (tuple, list, np.ndarray)):
        return all(_diagnostic_numbers_are_finite(item) for item in value)
    if isinstance(value, Real) and not isinstance(value, bool):
        return bool(np.isfinite(value))
    return True


def _positive_first_difference_noise(values: np.ndarray) -> float | None:
    differences = np.diff(np.asarray(values, dtype=np.float64))
    if differences.size < 2:
        return None
    centered_mad = float(np.median(np.abs(differences - np.median(differences))))
    if not np.isfinite(centered_mad) or centered_mad <= 0:
        return None
    sigma = first_difference_mad_sigma(values)
    return float(sigma) if np.isfinite(sigma) and sigma > 0 else None


class ProjectBaselineProvider:
    """Concrete staged baseline adapter; current native callers remain unchanged."""

    def __init__(self, *, maximum_spacing_ratio: float = 1.05) -> None:
        if (
            isinstance(maximum_spacing_ratio, bool)
            or not isinstance(maximum_spacing_ratio, Real)
            or not np.isfinite(maximum_spacing_ratio)
            or maximum_spacing_ratio < 1
        ):
            raise ValueError("maximum_spacing_ratio must be finite and at least one.")
        self.maximum_spacing_ratio = float(maximum_spacing_ratio)

    def estimate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        spec: BaselineSpec,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> BaselineResult:
        x_values = np.asarray(x, dtype=np.float64)
        y_values = np.asarray(y, dtype=np.float64)
        if x_values.ndim != 1 or y_values.ndim != 1:
            raise ValueError("Baseline x and y must be one-dimensional.")
        if x_values.size != y_values.size:
            raise ValueError("Baseline x and y must have the same length.")
        if x_values.size < 2:
            raise ValueError("Baseline x and y must contain at least two points.")
        if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
            raise ValueError("Baseline x and y must contain only finite values.")

        spacings = np.diff(x_values)
        if np.any(spacings <= 0):
            raise ValueError("Baseline x must be strictly increasing.")
        requested_parameters = _validate_provider_spec(spec)
        if spec.method in _WHITTAKER_METHODS:
            diff_order = int(requested_parameters["diff_order"])
            if x_values.size <= diff_order:
                raise ValueError(
                    f"{spec.method} requires more points than diff_order."
                )

        median_spacing = float(np.median(spacings))
        spacing_ratio = float(np.max(spacings) / np.min(spacings))
        irregular = spacing_ratio > self.maximum_spacing_ratio
        provider_x = x_values
        provider_y = y_values
        right_extension = 0.0
        interpolate_baseline = irregular
        if interpolate_baseline:
            provider_x, provider_y, right_extension = _uniform_grid(
                x_values,
                y_values,
                median_spacing,
            )

        effective_parameters: dict[str, Any]
        reference_dx_cm1: float | None = None
        scaled_lam: float | None = None
        if spec.method in _WHITTAKER_METHODS:
            effective_parameters = {
                key: value
                for key, value in requested_parameters.items()
                if not key.startswith("stability_") and key != "reference_dx_cm1"
            }
            if "reference_dx_cm1" in requested_parameters:
                reference_dx_cm1 = float(requested_parameters["reference_dx_cm1"])
                scaled_lam = float(requested_parameters["lam"]) * (
                    (reference_dx_cm1 / median_spacing) ** (2 * diff_order)
                )
                effective_parameters["lam"] = scaled_lam
        elif spec.method == "rolling_ball":
            effective_parameters = {
                "half_window": _half_window_samples(
                    float(requested_parameters["half_window_cm1"]),
                    median_spacing,
                ),
                "smooth_half_window": _half_window_samples(
                    float(requested_parameters["smooth_half_window_cm1"]),
                    median_spacing,
                ),
            }
        elif spec.method == "snip":
            smooth_window = requested_parameters["smooth_half_window_cm1"]
            effective_parameters = {
                "max_half_window": _half_window_samples(
                    float(requested_parameters["max_half_window_cm1"]),
                    median_spacing,
                ),
                "decreasing": requested_parameters["decreasing"],
                "smooth_half_window": (
                    None
                    if smooth_window is None
                    else _half_window_samples(float(smooth_window), median_spacing)
                ),
                "filter_order": requested_parameters["filter_order"],
            }
        else:
            effective_parameters = {}

        if cancel_check is not None:
            cancel_check()
        provider_diagnostics: dict[str, Any] = {}
        if spec.method == "endpoint":
            provider_baseline = linear_endpoint_baseline(provider_x, provider_y)
        else:
            import pybaselines

            if pybaselines.__version__ != _PYBASELINES_VERSION:
                raise RuntimeError(
                    "Baseline provider version mismatch: "
                    f"expected {_PYBASELINES_VERSION}, got {pybaselines.__version__}."
                )
            fitter = pybaselines.Baseline(x_data=provider_x)
            if spec.method == "arpls":
                provider_baseline, provider_diagnostics = fitter.arpls(
                    provider_y,
                    **effective_parameters,
                )
            elif spec.method == "asls":
                provider_baseline, provider_diagnostics = fitter.asls(
                    provider_y,
                    **effective_parameters,
                )
            elif spec.method == "iarpls":
                provider_baseline, provider_diagnostics = fitter.iarpls(
                    provider_y,
                    **effective_parameters,
                )
            elif spec.method == "rolling_ball":
                provider_baseline, provider_diagnostics = fitter.rolling_ball(
                    provider_y,
                    **effective_parameters,
                )
            else:
                provider_baseline, provider_diagnostics = fitter.snip(
                    provider_y,
                    **effective_parameters,
                )
        if cancel_check is not None:
            cancel_check()

        provider_baseline = np.asarray(provider_baseline, dtype=np.float64)
        if provider_baseline.shape != provider_x.shape:
            raise RuntimeError("Baseline provider returned an unexpected shape.")
        if not np.all(np.isfinite(provider_baseline)):
            raise RuntimeError("Baseline provider returned non-finite values.")
        baseline = (
            np.interp(x_values, provider_x, provider_baseline)
            if interpolate_baseline
            else provider_baseline
        )
        corrected = y_values - baseline

        diagnostics: dict[str, Any] = {
            "provider": spec.provider,
            "provider_version": spec.provider_version,
            "method": spec.method,
            "requested_parameters": requested_parameters,
            "effective_parameters": effective_parameters,
            "context_pad_cm1": float(spec.context_pad_cm1),
            "irregular_grid_policy": spec.irregular_grid_policy,
            "original_spacing_ratio": spacing_ratio,
            "maximum_spacing_ratio": self.maximum_spacing_ratio,
            "requested_grid_step_cm1": median_spacing,
            "effective_grid_step_cm1": median_spacing,
            "uniform_grid_right_extension_cm1": right_extension,
            "irregular_grid_interpolated": interpolate_baseline,
            "source_point_count": int(x_values.size),
            "provider_point_count": int(provider_x.size),
        }
        if reference_dx_cm1 is not None and scaled_lam is not None:
            diagnostics["reference_dx_cm1"] = reference_dx_cm1
            diagnostics["scaled_lam"] = scaled_lam
        if spec.method in _WHITTAKER_METHODS:
            tolerance_history = tuple(
                float(value)
                for value in np.asarray(
                    provider_diagnostics.get("tol_history", ()),
                    dtype=np.float64,
                )
            )
            if not all(np.isfinite(value) for value in tolerance_history):
                raise RuntimeError("Baseline provider returned non-finite tolerance history.")
            diagnostics["tol_history"] = tolerance_history
            iterations: int | None = len(tolerance_history)
            tolerance = float(requested_parameters["tol"])
            if spec.method in {"arpls", "iarpls"}:
                # pybaselines 1.2.1 omits the failed weighting step from tol_history.
                # Check its exit predicate on the provider grid, before interpolation.
                negative_residual_count = int(np.count_nonzero(provider_y < provider_baseline))
                diagnostics["negative_residual_count"] = negative_residual_count
            else:
                negative_residual_count = None
            if negative_residual_count is not None and negative_residual_count < 2:
                converged: bool | None = False
                termination = "insufficient_negative_residuals"
            elif spec.method == "asls" and tolerance == 0:
                converged = None
                termination = "fixed_iteration_limit"
            else:
                converged = bool(
                    tolerance_history and tolerance_history[-1] < tolerance
                )
                termination = "converged" if converged else "iteration_limit"
        else:
            converged = None
            iterations = None
            termination = spec.method

        if termination == "iteration_limit" and "stability_comparison_max_iter" in requested_parameters:
            stability: dict[str, object] = {
                "policy": "bounded_output_stability/v1",
                "primary_max_iter": int(requested_parameters["max_iter"]),
                "comparison_max_iter": int(requested_parameters["stability_comparison_max_iter"]),
                "maximum_difference_noise_ratio_allowed": float(
                    requested_parameters["stability_max_difference_noise_ratio"]
                ),
                "noise_estimator": "first_difference_mad_div_sqrt2/v1",
                "noise_sigma": None,
                "maximum_difference": None,
                "maximum_difference_noise_ratio": None,
                "primary_diagnostics_finite": _diagnostic_numbers_are_finite(provider_diagnostics),
                "comparison_diagnostics_finite": None,
                "passed": False,
                "reason": "unavailable",
            }
            if cancel_check is not None:
                cancel_check()
            try:
                comparison_parameters = dict(effective_parameters)
                comparison_parameters["max_iter"] = int(
                    requested_parameters["stability_comparison_max_iter"]
                )
                comparison_method = fitter.iarpls if spec.method == "iarpls" else fitter.arpls
                comparison_baseline, comparison_diagnostics = comparison_method(
                    provider_y,
                    **comparison_parameters,
                )
                if cancel_check is not None:
                    cancel_check()
                comparison_baseline = np.asarray(comparison_baseline, dtype=np.float64)
                comparison_finite = (
                    comparison_baseline.shape == provider_x.shape
                    and np.all(np.isfinite(comparison_baseline))
                    and _diagnostic_numbers_are_finite(comparison_diagnostics)
                )
                stability["comparison_diagnostics_finite"] = bool(comparison_finite)
                comparison_negative_count = (
                    int(np.count_nonzero(provider_y < comparison_baseline))
                    if comparison_finite else None
                )
                stability["comparison_negative_residual_count"] = comparison_negative_count
                noise_sigma = _positive_first_difference_noise(corrected)
                stability["noise_sigma"] = noise_sigma
                if not stability["primary_diagnostics_finite"]:
                    stability["reason"] = "nonfinite_primary_diagnostics"
                elif not comparison_finite:
                    stability["reason"] = "nonfinite_comparison_output_or_diagnostics"
                elif comparison_negative_count < 2:
                    stability["reason"] = "comparison_insufficient_negative_residuals"
                elif noise_sigma is None:
                    stability["reason"] = "unsupported_or_nonpositive_noise"
                else:
                    comparison_original_grid = (
                        np.interp(x_values, provider_x, comparison_baseline)
                        if interpolate_baseline
                        else comparison_baseline
                    )
                    maximum_difference = float(
                        np.max(np.abs(baseline - comparison_original_grid))
                    )
                    ratio = float(maximum_difference / noise_sigma)
                    if np.isfinite(maximum_difference) and np.isfinite(ratio):
                        stability["maximum_difference"] = maximum_difference
                        stability["maximum_difference_noise_ratio"] = ratio
                        stability["passed"] = bool(
                            ratio <= stability["maximum_difference_noise_ratio_allowed"]
                        )
                        stability["reason"] = (
                            "stable" if stability["passed"] else "difference_exceeds_budget"
                        )
                    else:
                        stability["reason"] = "nonfinite_baseline_difference"
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                stability["reason"] = "comparison_provider_failure"
                stability["comparison_error"] = f"{type(exc).__name__}: {exc}"
            diagnostics["output_stability"] = stability

        return BaselineResult(
            x=x_values,
            baseline=baseline,
            corrected=corrected,
            diagnostics=diagnostics,
            converged=converged,
            iterations=iterations,
            termination=termination,
        )


_DEFAULT_BASELINE_PROVIDER = ProjectBaselineProvider()


def estimate_baseline(
    x: np.ndarray,
    y: np.ndarray,
    spec: BaselineSpec,
    *,
    cancel_check: CancelCheck | None = None,
) -> BaselineResult:
    """Estimate one staged baseline without changing current native entry points."""
    return _DEFAULT_BASELINE_PROVIDER.estimate(
        x,
        y,
        spec,
        cancel_check=cancel_check,
    )


def _resolve_background_method(background_method: str, use_als: bool) -> str:
    method = (background_method or "auto").strip().lower()
    if method == "auto":
        return "als" if use_als else "endpoint"
    allowed = {"endpoint", "als", "arpls", "poly"}
    if method not in allowed:
        raise ValueError(f"Unsupported background_method: {background_method}")
    return method


def remove_background_roi(
    x_roi: np.ndarray,
    y_roi: np.ndarray,
    use_als: bool = False,
    als_lambda: float = 1e5,
    als_p: float = 0.001,
    als_niter: int = 10,
    background_method: str = "auto",
    arpls_lambda: float = 1e5,
    arpls_ratio: float = 1e-6,
    arpls_niter: int = 50,
    *,
    cancel_check: CancelCheck | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract the requested baseline, rejecting ROIs too short for that method."""
    if cancel_check is not None:
        cancel_check()
    if x_roi.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    method = _resolve_background_method(background_method, use_als=use_als)
    if method in {"als", "arpls"} and y_roi.size <= 3:
        raise ValueError(f"{method} baseline requires at least four ROI points.")
    if method == "poly" and y_roi.size <= 5:
        raise ValueError("Polynomial baseline requires at least six ROI points.")
    if method == "als":
        baseline = als_baseline(
            y_roi,
            lam=als_lambda,
            p=als_p,
            niter=als_niter,
            cancel_check=cancel_check,
        )
    elif method == "arpls":
        baseline = arpls_baseline(
            y_roi,
            lam=arpls_lambda,
            ratio=arpls_ratio,
            niter=arpls_niter,
            cancel_check=cancel_check,
        )
    elif method == "poly":
        baseline = polynomial_baseline(x_roi, y_roi)
    else:
        baseline = linear_endpoint_baseline(x_roi, y_roi)
    if cancel_check is not None:
        cancel_check()
    corrected = y_roi - baseline
    return corrected, baseline


def remove_background_roi_with_context(
    x_full: np.ndarray,
    y_full: np.ndarray,
    roi: Tuple[float, float],
    context_pad_cm1: float = 0.0,
    use_als: bool = False,
    als_lambda: float = 1e5,
    als_p: float = 0.001,
    als_niter: int = 10,
    background_method: str = "auto",
    arpls_lambda: float = 1e5,
    arpls_ratio: float = 1e-6,
    arpls_niter: int = 50,
    *,
    cancel_check: CancelCheck | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove background in ROI using an expanded context window.

    Baseline is estimated on [roi_low-pad, roi_high+pad] and cropped back to
    the original ROI. This stabilizes baseline near ROI boundaries.
    """
    if cancel_check is not None:
        cancel_check()
    if x_full.size == 0:
        empty = np.asarray([], dtype=float)
        return empty, empty, empty

    pad = max(float(context_pad_cm1), 0.0)
    context_roi = (float(roi[0]) - pad, float(roi[1]) + pad)
    x_context, y_context = extract_roi(x_full, y_full, context_roi)
    if cancel_check is not None:
        cancel_check()
    if x_context.size == 0:
        empty = np.asarray([], dtype=float)
        return empty, empty, empty

    corrected_context, baseline_context = remove_background_roi(
        x_context,
        y_context,
        use_als=use_als,
        als_lambda=als_lambda,
        als_p=als_p,
        als_niter=als_niter,
        background_method=background_method,
        arpls_lambda=arpls_lambda,
        arpls_ratio=arpls_ratio,
        arpls_niter=arpls_niter,
        cancel_check=cancel_check,
    )
    if cancel_check is not None:
        cancel_check()
    roi_clip = clip_roi_to_data(x_context, roi)
    mask_roi = (x_context >= roi_clip[0]) & (x_context <= roi_clip[1])
    return x_context[mask_roi], corrected_context[mask_roi], baseline_context[mask_roi]


def sort_spectrum(record: SpectralRecord) -> Tuple[np.ndarray, np.ndarray]:
    """Sort spectrum by wavenumber without background removal."""
    if record.wavenumbers.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    order = np.argsort(record.wavenumbers)
    return record.wavenumbers[order], record.intensities[order]


def min_max_normalize(y: np.ndarray) -> np.ndarray:
    """Normalize intensity to 0..1 using the provided spectrum range."""
    y = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("Min-max normalization requires finite intensities.")
    if y.size == 0:
        return np.asarray([], dtype=float)

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    span = y_max - y_min
    # Do not expand leveling roundoff into full-scale structure. Sixteen eps
    # allows for the tilt solver's 8-eps rtol plus scaling/subtraction rounding.
    # No unit-sized floor: genuinely tiny zero-baseline signals still normalize.
    roundoff = (16.0 * float(np.finfo(np.float64).eps)) * max(abs(y_min), abs(y_max))
    if span <= roundoff:
        return np.zeros_like(y, dtype=float)
    if not np.isfinite(span):
        y = y / max(abs(y_min), abs(y_max))
        y_min = float(np.min(y))
        span = float(np.max(y)) - y_min
    return np.asarray((y - y_min) / span, dtype=float)


def endpoint_equal_min_max_normalize(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Normalize after leveling the two endpoints to the same intensity."""
    if y.size == 0:
        return np.asarray([], dtype=float)
    if x.size != y.size:
        raise ValueError("x and y must have the same size.")

    leveled = np.asarray(y, dtype=float) - linear_endpoint_baseline(x, y)
    return min_max_normalize(leveled)


def prepare_analysis_spectrum(
    record: SpectralRecord,
    wavenumber_range: Tuple[float, float] = ANALYSIS_WAVENUMBER_RANGE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize the full spectrum first, then return the analysis window."""
    x_sorted, y_normalized = prepare_full_range_spectrum(record)
    return extract_roi(x_sorted, y_normalized, wavenumber_range)


def prepare_full_range_spectrum(record: SpectralRecord) -> Tuple[np.ndarray, np.ndarray]:
    """Return the sorted spectrum normalized across the full raw data range."""
    x_sorted, y_sorted = sort_spectrum(record)
    y_normalized = min_max_normalize(y_sorted)
    return x_sorted, y_normalized


def full_wavenumber_range(records: list[SpectralRecord]) -> Tuple[float, float]:
    """Return the aggregate raw wavenumber range across records."""
    mins = [float(np.min(record.wavenumbers)) for record in records if record.wavenumbers.size > 0]
    maxs = [float(np.max(record.wavenumbers)) for record in records if record.wavenumbers.size > 0]
    if not mins or not maxs:
        return ANALYSIS_WAVENUMBER_RANGE
    return float(min(mins)), float(max(maxs))


def prepare_analysis_record(
    record: SpectralRecord,
    wavenumber_range: Tuple[float, float] = ANALYSIS_WAVENUMBER_RANGE,
) -> SpectralRecord:
    """Create a record normalized on the full range, then limited to analysis range."""
    x_window, y_normalized = prepare_analysis_spectrum(record, wavenumber_range)
    metadata = dict(record.metadata)
    metadata["analysis_wavenumber_range"] = tuple(float(v) for v in wavenumber_range)
    metadata["normalization"] = "minmax_full_wavenumber_range_before_analysis_crop"
    return replace(
        record,
        wavenumbers=x_window,
        intensities=y_normalized,
        metadata=metadata,
    )


def prepare_full_range_record(record: SpectralRecord) -> SpectralRecord:
    """Create a record normalized on, and retaining, the full raw data range."""
    x_full, y_normalized = prepare_full_range_spectrum(record)
    metadata = dict(record.metadata)
    if x_full.size:
        metadata["raw_wavenumber_range"] = (float(np.min(x_full)), float(np.max(x_full)))
    metadata["normalization"] = "minmax_full_raw_wavenumber_range"
    return replace(
        record,
        wavenumbers=x_full,
        intensities=y_normalized,
        metadata=metadata,
    )


def _common_grid_for_records(records: list[SpectralRecord], min_points: int = 900) -> np.ndarray:
    valid = [record for record in records if record.wavenumbers.size >= 2 and record.intensities.size >= 2]
    if not valid:
        return np.asarray([], dtype=float)
    low = max(float(np.min(record.wavenumbers)) for record in valid)
    high = min(float(np.max(record.wavenumbers)) for record in valid)
    if low >= high:
        return np.asarray([], dtype=float)
    point_count = max(min_points, max(record.wavenumbers.size for record in valid))
    return np.linspace(low, high, int(point_count))


def _interpolate_minmax_records(
    records: list[SpectralRecord],
    x_grid: np.ndarray,
    *,
    cancel_check: CancelCheck | None = None,
) -> np.ndarray:
    rows = []
    for record in records:
        if cancel_check is not None:
            cancel_check()
        x_sorted, y_sorted = sort_spectrum(record)
        if x_sorted.size < 2:
            continue
        y_normalized = min_max_normalize(y_sorted)
        rows.append(np.interp(x_grid, x_sorted, y_normalized))
        if cancel_check is not None:
            cancel_check()
    return np.vstack(rows) if rows else np.empty((0, x_grid.size), dtype=float)


def detect_major_peak_mask(
    x_grid: np.ndarray,
    y_reference: np.ndarray,
    *,
    max_peaks: int = 4,
    min_prominence_fraction: float = 0.08,
    pad_cm1: float = 18.0,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    if x_grid.size < 5 or y_reference.size != x_grid.size:
        return np.zeros_like(x_grid, dtype=bool), []
    window = min(max((x_grid.size // 35) * 2 + 1, 9), 101)
    if window >= x_grid.size:
        window = x_grid.size - 1 if x_grid.size % 2 == 0 else x_grid.size
    if window < 5:
        smooth = np.asarray(y_reference, dtype=float)
    else:
        smooth = savgol_filter(y_reference, window_length=window, polyorder=2)
    dynamic_range = float(np.nanmax(smooth) - np.nanmin(smooth))
    if dynamic_range <= 0:
        return np.zeros_like(x_grid, dtype=bool), []
    prominence = max(dynamic_range * float(min_prominence_fraction), 1e-6)
    peaks, properties = find_peaks(smooth, prominence=prominence)
    if peaks.size == 0:
        return np.zeros_like(x_grid, dtype=bool), []

    prominences = np.asarray(properties.get("prominences", np.zeros(peaks.size)), dtype=float)
    order = np.argsort(prominences)[::-1][: max(1, int(max_peaks))]
    selected_peaks = peaks[order]
    widths = peak_widths(smooth, selected_peaks, rel_height=0.65)
    left_ips = widths[2]
    right_ips = widths[3]
    mask = np.zeros_like(x_grid, dtype=bool)
    intervals: list[tuple[float, float]] = []
    for peak_index, left_ip, right_ip in zip(selected_peaks, left_ips, right_ips):
        left = float(np.interp(left_ip, np.arange(x_grid.size), x_grid)) - float(pad_cm1)
        right = float(np.interp(right_ip, np.arange(x_grid.size), x_grid)) + float(pad_cm1)
        if not np.isfinite(left) or not np.isfinite(right) or left >= right:
            center = float(x_grid[int(peak_index)])
            left, right = center - float(pad_cm1), center + float(pad_cm1)
        intervals.append((left, right))
        mask |= (x_grid >= left) & (x_grid <= right)
    intervals.sort()
    return mask, intervals


def _fit_background_match_model(
    x_grid: np.ndarray,
    y_values: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    *,
    use_linear: bool,
) -> tuple[np.ndarray, float, tuple[float, float, float, float, float]]:
    x_norm = (x_grid - float(np.mean(x_grid[mask]))) / max(float(np.ptp(x_grid[mask])), 1.0)
    columns = [reference[mask], np.ones(np.sum(mask))]
    if use_linear:
        columns.append(x_norm[mask])
    design = np.column_stack(columns)
    target = y_values[mask]
    fit_mask = np.ones(target.size, dtype=bool)
    coeff = np.asarray([1.0, 0.0, 0.0] if use_linear else [1.0, 0.0], dtype=float)
    for _ in range(5):
        if np.sum(fit_mask) < max(8, design.shape[1] + 2):
            break
        coeff, *_ = np.linalg.lstsq(design[fit_mask], target[fit_mask], rcond=None)
        residual = target - design @ coeff
        scale = 1.4826 * float(np.median(np.abs(residual[fit_mask] - np.median(residual[fit_mask]))))
        if scale <= 1e-8:
            break
        fit_mask = np.abs(residual) <= 3.0 * scale
    scale_coeff = float(coeff[0])
    if abs(scale_coeff) < 1e-8:
        scale_coeff = 1.0
    intercept = float(coeff[1])
    slope = float(coeff[2]) if use_linear and coeff.size > 2 else 0.0
    baseline = intercept + slope * x_norm
    matched = np.asarray((y_values - baseline) / scale_coeff, dtype=float)
    residual = matched[mask] - reference[mask]
    score = float(np.sqrt(np.mean(residual**2))) if residual.size else np.inf
    return (
        matched,
        score,
        (
            scale_coeff,
            intercept,
            slope,
            float(np.mean(x_grid[mask])),
            max(float(np.ptp(x_grid[mask])), 1.0),
        ),
    )


def _apply_background_match_model(
    x_values: np.ndarray,
    y_values: np.ndarray,
    model: tuple[float, float, float, float, float],
) -> np.ndarray:
    scale, intercept, slope, x_center, x_span = model
    x_norm = (x_values - x_center) / x_span
    return np.asarray((y_values - (intercept + slope * x_norm)) / scale, dtype=float)


def _normalization_is_plausible(y_values: np.ndarray, background_mask: np.ndarray) -> bool:
    finite = np.isfinite(y_values)
    if not np.any(finite):
        return False
    y = y_values[finite]
    if float(np.nanmax(y) - np.nanmin(y)) > 8.0:
        return False
    bg = y_values[background_mask & np.isfinite(y_values)]
    if bg.size >= 8:
        bg_low = float(np.percentile(bg, 1.0))
        bg_high = float(np.percentile(bg, 99.0))
        bg_span = max(bg_high - bg_low, 1e-6)
        if float(np.nanmin(y_values)) < bg_low - 2.5 * bg_span:
            return False
    return True


def _robust_background_match_transform(
    x_grid: np.ndarray,
    y_values: np.ndarray,
    reference: np.ndarray,
    background_mask: np.ndarray,
) -> tuple[np.ndarray, str, tuple[float, float, float, float, float] | None]:
    mask = background_mask & np.isfinite(y_values) & np.isfinite(reference)
    if np.sum(mask) < 8:
        return np.asarray(y_values, dtype=float), "fallback_minmax", None
    affine, affine_score, affine_model = _fit_background_match_model(
        x_grid, y_values, reference, mask, use_linear=False
    )
    linear, linear_score, linear_model = _fit_background_match_model(
        x_grid, y_values, reference, mask, use_linear=True
    )
    matched = affine
    model = affine_model
    method = "affine"
    if linear_score < affine_score * 0.88 and _normalization_is_plausible(linear, background_mask):
        matched = linear
        model = linear_model
        method = "affine_linear"
    if not _normalization_is_plausible(matched, background_mask):
        return np.asarray(y_values, dtype=float), "fallback_minmax", None
    return matched, method, model


def background_match_normalize_records(
    records: list[SpectralRecord],
    *,
    wavenumber_range: Tuple[float, float] | None = None,
    retain_full_range: bool = False,
    max_peaks: int = 4,
    peak_pad_cm1: float = 18.0,
    cancel_check: CancelCheck | None = None,
) -> list[SpectralRecord]:
    """Match on the shared domain and apply corrections to native observations.

    Disjoint domains and implausible matches retain individual min-max values.
    Background clipping excludes protected peaks and the unshared domain; the
    fitted correction outside the shared domain remains an extrapolation.
    """
    if cancel_check is not None:
        cancel_check()
    if not records:
        return []
    x_grid = _common_grid_for_records(records)
    if cancel_check is not None:
        cancel_check()
    stack = _interpolate_minmax_records(
        records,
        x_grid,
        cancel_check=cancel_check,
    )
    if x_grid.size == 0 or stack.size == 0:
        processed: list[SpectralRecord] = []
        for record in records:
            if cancel_check is not None:
                cancel_check()
            processed.append(
                prepare_full_range_record(record)
                if retain_full_range
                else prepare_analysis_record(
                    record,
                    wavenumber_range or ANALYSIS_WAVENUMBER_RANGE,
                )
            )
            if cancel_check is not None:
                cancel_check()
        return processed
    reference = np.median(stack, axis=0)
    peak_mask, peak_intervals = detect_major_peak_mask(
        x_grid,
        reference,
        max_peaks=max_peaks,
        pad_cm1=peak_pad_cm1,
    )
    background_mask = ~peak_mask
    if np.sum(background_mask) < max(20, int(0.25 * x_grid.size)):
        background_mask = np.ones_like(x_grid, dtype=bool)

    processed = []
    for record in records:
        if cancel_check is not None:
            cancel_check()
        x_sorted, y_sorted = sort_spectrum(record)
        if x_sorted.size < 2:
            metadata = dict(record.metadata)
            metadata["normalization"] = "skipped_insufficient_points"
            processed.append(
                replace(
                    record,
                    wavenumbers=x_sorted,
                    intensities=y_sorted,
                    metadata=metadata,
                )
            )
            if cancel_check is not None:
                cancel_check()
            continue
        y_base = min_max_normalize(y_sorted)
        y_on_grid = np.interp(x_grid, x_sorted, y_base)
        y_matched_grid, match_method, match_model = _robust_background_match_transform(
            x_grid,
            y_on_grid,
            reference,
            background_mask,
        )
        if cancel_check is not None:
            cancel_check()
        if match_model is None:
            y_matched = y_base
        else:
            # Estimate on the shared grid, but never resample observed intensities.
            y_matched = _apply_background_match_model(x_sorted, y_base, match_model)
            bg_values = y_matched_grid[background_mask]
            if bg_values.size >= 8:
                low = float(np.percentile(bg_values, 1.0))
                high = float(np.percentile(bg_values, 99.0))
                span = max(high - low, 1e-6)
                native_background = (x_sorted >= x_grid[0]) & (x_sorted <= x_grid[-1])
                for peak_low, peak_high in peak_intervals:
                    native_background &= (x_sorted < peak_low) | (x_sorted > peak_high)
                y_matched[native_background] = np.clip(
                    y_matched[native_background], low - 0.5 * span, high + 1.5 * span
                )
        metadata = dict(record.metadata)
        metadata["normalization"] = "background_match_major_peak_excluded_safe"
        metadata["background_match_peak_intervals"] = [
            (float(low), float(high))
            for low, high in peak_intervals
        ]
        metadata["background_match_method"] = match_method
        if retain_full_range:
            x_out, y_out = x_sorted, y_matched
            if x_out.size:
                metadata["raw_wavenumber_range"] = (
                    float(np.min(x_out)),
                    float(np.max(x_out)),
                )
        else:
            roi = wavenumber_range or ANALYSIS_WAVENUMBER_RANGE
            x_out, y_out = extract_roi(x_sorted, y_matched, roi)
            metadata["analysis_wavenumber_range"] = tuple(float(v) for v in roi)
        processed.append(
            replace(
                record,
                wavenumbers=x_out,
                intensities=y_out,
                metadata=metadata,
            )
        )
        if cancel_check is not None:
            cancel_check()
    return processed


def remove_background_full(
    record: SpectralRecord,
    use_als: bool = False,
    als_lambda: float = 1e5,
    als_p: float = 0.001,
    als_niter: int = 10,
    background_method: str = "auto",
    arpls_lambda: float = 1e5,
    arpls_ratio: float = 1e-6,
    arpls_niter: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    if record.wavenumbers.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    order = np.argsort(record.wavenumbers)
    x_sorted = record.wavenumbers[order]
    y_sorted = record.intensities[order]
    corrected, _ = remove_background_roi(
        x_sorted,
        y_sorted,
        use_als=use_als,
        als_lambda=als_lambda,
        als_p=als_p,
        als_niter=als_niter,
        background_method=background_method,
        arpls_lambda=arpls_lambda,
        arpls_ratio=arpls_ratio,
        arpls_niter=arpls_niter,
    )
    return x_sorted, corrected


def polynomial_baseline(x: np.ndarray, y: np.ndarray, poly_degree: int = 3) -> np.ndarray:
    """Polynomial background estimation with savgol-based outlier masking.

    Peaks are excluded from the polynomial fit by first smoothing with a
    Savitzky-Golay filter and masking points that deviate more than 2-sigma
    from the smoothed curve.  This is the method used in the original
    analysis notebook (.bak).
    """
    if x.size < poly_degree + 2:
        return linear_endpoint_baseline(x, y)

    window = max(5, x.size // 20)
    if window % 2 == 0:
        window += 1
    window = min(window, x.size)
    if window % 2 == 0:
        window -= 1
    if window < 5:
        return linear_endpoint_baseline(x, y)

    smooth_y = savgol_filter(y, window, min(2, window - 1))
    residuals = y - smooth_y
    std_residual = float(np.std(residuals))
    if std_residual <= 0:
        return linear_endpoint_baseline(x, y)
    mask = np.abs(residuals) < 2 * std_residual

    # Translate before Polynomial.fit scales the domain; otherwise its affine
    # mapping can lose low-order bits when the coordinate offset is large.
    shifted_x = x - x[0]
    if np.sum(mask) > poly_degree + 1:
        polynomial = np.polynomial.Polynomial.fit(shifted_x[mask], y[mask], poly_degree)
    else:
        polynomial = np.polynomial.Polynomial.fit(shifted_x, y, poly_degree)

    return np.asarray(polynomial(shifted_x), dtype=float)


def clip_roi_to_data(x: np.ndarray, roi: Tuple[float, float]) -> Tuple[float, float]:
    if x.size == 0:
        return roi
    low = max(float(np.min(x)), float(roi[0]))
    high = min(float(np.max(x)), float(roi[1]))
    return low, high


def extract_roi(x: np.ndarray, y: np.ndarray, roi: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    clipped = clip_roi_to_data(x, roi)
    mask = (x >= clipped[0]) & (x <= clipped[1])
    return x[mask], y[mask]
