"""Auditable plug-in noise estimates from selected original native counts.

The caller supplies the loaded original records. This helper neither opens files
nor preprocesses intensities, and cannot establish instrument resolution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from typing import Sequence

import numpy as np

from sers_core.cc_mechanism import NUMERICS
from sers_core.preprocess import first_difference_mad_sigma
from sers_core.types import SpectralRecord


@dataclass(frozen=True, slots=True)
class CCNoiseWindowEstimate:
    window_cm1: tuple[float, float]
    native_indices: tuple[int, ...]
    sigma_counts: float | None
    status: str
    reason: str = ""
    selected_native_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class CCNoiseRecordEstimate:
    source_path: str
    voltage_v: float
    sigma_counts: float | None
    status: str
    windows: tuple[CCNoiseWindowEstimate, ...]
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CCNoiseEstimate:
    sigma_counts: float | None
    status: str
    records: tuple[CCNoiseRecordEstimate, ...]
    windows_cm1: tuple[tuple[float, float], ...]
    minimum_points_per_window: int
    reason: str = ""
    method: str = "first_difference_mad_sigma; median within record, then median across records"
    basis: str = "estimated from selected original native counts; homoscedastic plug-in sigma, not calibrated known noise"

    def audit_payload(self) -> dict[str, object]:
        """Return a detached strict-JSON-safe snapshot of all selected sources."""
        return {"schema_version": "sers-cc-noise-estimate/v1", **json.loads(json.dumps(asdict(self), allow_nan=False))}


def _source_key(path: str | os.PathLike[str]) -> str:
    if not isinstance(path, (str, os.PathLike)) or not os.fsdecode(path).strip():
        raise ValueError("Original source paths must be nonempty.")
    # Lexical identity only: estimation performs no file reads or writes.
    return os.path.normcase(os.path.abspath(os.fsdecode(path)))


def _windows(values: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    windows = []
    for value in values:
        if (not isinstance(value, (tuple, list)) or len(value) != 2
                or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)) for item in value)):
            raise ValueError("Observed windows must contain finite numeric endpoint pairs.")
        low, high = map(float, value)
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("Observed windows require finite increasing endpoints.")
        windows.append((low, high))
    windows.sort()
    if not windows or any(first[1] >= second[0] for first, second in zip(windows, windows[1:])):
        raise ValueError("Observed windows must be nonempty, disjoint and non-touching.")
    return tuple(windows)


def _window_estimate(x: np.ndarray, y: np.ndarray, window: tuple[float, float], minimum: int) -> CCNoiseWindowEstimate:
    indices = np.flatnonzero((x >= window[0]) & (x <= window[1]))
    native_indices = tuple(map(int, indices))
    if x[0] > window[0] or x[-1] < window[1]:
        return CCNoiseWindowEstimate(window, native_indices, None, "uncovered_window", "Native axis does not cover the selected window.")
    if len(indices) < minimum:
        return CCNoiseWindowEstimate(window, native_indices, None, "insufficient_samples", f"At least {minimum} native samples are required in every selected window.")
    values = y[indices]
    if not np.isfinite(values).all():
        return CCNoiseWindowEstimate(window, native_indices, None, "nonfinite_counts", "Selected original counts must all be finite.")
    digest = sha256(np.column_stack((x[indices], values)).astype("<f8").tobytes()).hexdigest()
    # The shared estimator floors its result for numerical uses. A precision floor
    # supplies no estimated variance, so it must not become automatic noise input.
    with np.errstate(over="ignore", invalid="ignore"):
        sigma = float(first_difference_mad_sigma(values))
    scale = float(np.max(np.abs(values), initial=0.0))
    precision = np.finfo(np.float64)
    floor = max(precision.tiny, precision.eps * scale) if scale > 0 else precision.eps
    if not np.isfinite(sigma) or sigma <= floor:
        return CCNoiseWindowEstimate(window, native_indices, None, "not_estimable", "First-difference MAD is nonpositive, nonfinite, or limited to the estimator precision floor.", digest)
    return CCNoiseWindowEstimate(window, native_indices, sigma, "estimated", selected_native_sha256=digest)


def _median(values: Sequence[float]) -> float:
    # Positive finite inputs permit a midpoint that cannot overflow.
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    low, high = ordered[middle - 1:middle + 1]
    return float(low + (high - low) / 2)


def estimate_cc_noise(
    records: Sequence[SpectralRecord],
    *,
    source_paths: Sequence[str | os.PathLike[str]],
    windows_cm1: Sequence[tuple[float, float]],
) -> CCNoiseEstimate:
    """Estimate one common sigma using only explicitly selected raw sources.

    Each selected disjoint window is differenced separately on its original
    native samples. Positive finite window estimates are combined by an unweighted
    median within each record, followed by an unweighted median across records.
    This gives each selected source equal weight despite different sample counts.
    Every source/window must meet the unchanged CC minimum sample and coverage
    requirements. A source with no estimable window makes the overall result
    unavailable; it is never silently dropped from the selected source set.

    Source/configuration errors raise ValueError. Numerical non-estimability is a
    result with sigma_counts=None and explicit per-source/per-window statuses.
    Spectral structure or correlated noise can affect this descriptive estimate;
    it is not an independently calibrated Gaussian noise measurement.
    """
    windows = _windows(windows_cm1)
    selected = tuple(_source_key(path) for path in source_paths)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select a nonempty unique set of original source paths.")
    by_source = {}
    for record in records:
        key = _source_key(record.filepath)
        if key in selected:
            if key in by_source:
                raise ValueError("Selected source occurs more than once in the original catalogue.")
            by_source[key] = record
    if any(key not in by_source for key in selected):
        raise ValueError("Every selected source must be present in the original catalogue.")
    minimum = int(NUMERICS["minimum_points_per_window"])
    estimates = []
    for key in selected:
        record = by_source[key]
        metadata = record.metadata
        if "spot_combination" in metadata:
            raise ValueError("Noise estimation requires original raw records, not combined spot spectra.")
        if (metadata.get("voltage_kind") != "applied" or metadata.get("is_voltage_applied") is not True
                or metadata.get("voltage_type", "V") != "V" or not np.isfinite(record.voltage)):
            raise ValueError("Selected noise sources require explicit finite applied-voltage metadata.")
        source = str(record.filepath)
        voltage = float(record.voltage)
        x, y = np.asarray(record.wavenumbers, dtype=float), np.asarray(record.intensities, dtype=float)
        if (x.ndim != 1 or y.shape != x.shape or len(x) < 2 or not np.isfinite(x).all()
                or not np.all(np.diff(x) > 0)):
            estimates.append(CCNoiseRecordEstimate(source, voltage, None, "not_estimable", (), "Finite strictly increasing native axis and matching count arrays are required."))
            continue
        window_estimates = tuple(_window_estimate(x, y, window, minimum) for window in windows)
        positive = [item.sigma_counts for item in window_estimates if item.sigma_counts is not None]
        invalid = any(item.status in ("uncovered_window", "insufficient_samples", "nonfinite_counts") for item in window_estimates)
        if invalid or not positive:
            estimates.append(CCNoiseRecordEstimate(source, voltage, None, "not_estimable", window_estimates, "Every window needs finite native coverage and each source needs a positive estimable MAD sigma."))
        else:
            estimates.append(CCNoiseRecordEstimate(source, voltage, _median(positive), "estimated", window_estimates))
    result_records = tuple(estimates)
    if any(item.sigma_counts is None for item in result_records):
        return CCNoiseEstimate(None, "not_estimable", result_records, windows, minimum, "At least one selected source has no admissible noise estimate; no source was dropped.")
    sigma = _median([item.sigma_counts for item in result_records if item.sigma_counts is not None])
    return CCNoiseEstimate(sigma, "estimated", result_records, windows, minimum)
