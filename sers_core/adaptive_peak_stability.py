"""Empirical stability of a fixed exploratory model pool on native samples.

This moving-block residual bootstrap measures repeat-selection and fitted-center
spread. Its percentiles are descriptive, not calibrated confidence intervals.
The caller fits every choice to the *same* generated data in each replicate.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from typing import Any

import numpy as np


def _positive_integer(value: int, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _finite_vector(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array.")
    return array


def moving_block_residual_draw(
    residual: object, block_length: int, rng: np.random.Generator,
) -> np.ndarray:
    """Draw overlapping contiguous blocks from one mean-centered residual row.

    The last sampled block is trimmed to retain the original sample count. For
    short records the effective block length is clipped to the record length.
    Input order is retained within each block; spectral samples are not treated
    as independent unless the explicitly requested block length is one.
    """
    _positive_integer(block_length, "block_length")
    values = _finite_vector(residual, "residual")
    # Scale before averaging to avoid overflowing finite, extreme inputs.
    scale = float(np.max(np.abs(values)))
    mean = 0.0 if scale == 0.0 else float(np.mean(values / scale)) * scale
    with np.errstate(over="ignore", invalid="ignore"):
        centered = values - mean
    if not np.all(np.isfinite(centered)):
        raise ValueError("Mean-centered residuals must remain finite.")
    size = values.size
    length = min(block_length, size)
    starts = rng.integers(0, size - length + 1, size=(size + length - 1) // length)
    return np.concatenate([centered[start:start + length] for start in starts])[:size].copy()


def _centers(value: object, record_count: int) -> tuple[tuple[float, ...], ...] | None:
    """Reject missing, ragged, nonfinite or differently sized component rows."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    if isinstance(value, np.ndarray) and value.ndim != 2:
        return None
    if len(value) != record_count:
        return None
    rows = []
    for row in value:
        if not isinstance(row, (list, tuple, np.ndarray)):
            return None
        if isinstance(row, np.ndarray) and row.ndim != 1:
            return None
        if not len(row):
            return None
        if any(isinstance(item, (bool, np.bool_)) or item is None for item in row):
            return None
        try:
            numbers = tuple(float(item) for item in row)
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(isfinite(item) for item in numbers):
            return None
        rows.append(numbers)
    if len({len(row) for row in rows}) != 1:
        return None
    return tuple(rows)


def _center_summary(
    samples: Sequence[tuple[tuple[float, ...], ...]],
) -> list[list[dict[str, float | int | None]]]:
    if not samples:
        return []
    values = np.asarray(samples, dtype=float)
    result = []
    for record in range(values.shape[1]):
        row = []
        for component in range(values.shape[2]):
            draws = values[:, record, component]
            scale = float(np.max(np.abs(draws)))
            normalized = draws if scale == 0.0 else draws / scale
            with np.errstate(over="ignore", invalid="ignore"):
                quantiles = np.percentile(normalized, [2.5, 50.0, 97.5]) * scale
                deviation = float(np.std(normalized, ddof=1) * scale) if draws.size > 1 else None
            row.append({
                "sample_count": int(draws.size),
                "standard_deviation_cm1": (
                    deviation if deviation is not None and isfinite(deviation) else None
                ),
                "percentile_2_5_cm1": float(quantiles[0]),
                "median_cm1": float(quantiles[1]),
                "percentile_97_5_cm1": float(quantiles[2]),
            })
        result.append(row)
    return result


def bootstrap_model_stability(
    predictions: Sequence[object],
    standardized_residuals: Sequence[object],
    sigma_values: Sequence[object],
    choices: Sequence[str],
    fit_sample: Callable[[tuple[np.ndarray, ...]], Sequence[Mapping[str, Any]]],
    *,
    requested_samples: int,
    block_length: int = 8,
    random_seed: int = 0,
    cancel_check: Callable[[], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Refit a fixed choice pool to jointly drawn moving-block replicates.

    ``fit_sample`` is invoked once per replicate and returns one row per choice:
    ``choice_id``, finite ``aicc``, and ``centers[record][component]``. Optional
    nonnegative integer ``n_parameters`` defaults to zero for existing callers.
    Selection ranks by ``(aicc, n_parameters, choice_id)``. A row with
    ``success=False`` or unavailable AICc/centers counts as a failed model fit;
    omitted choices also count as failures. Duplicate or unknown choice IDs are
    a caller contract error. Numerical floating-point/linear-algebra exceptions
    count as a failed replicate; other exceptions (including cancellation) are
    propagated. Center slots must retain identity within each choice; no center
    distribution combines models or different component counts.
    """
    _positive_integer(requested_samples, "requested_samples", allow_zero=True)
    _positive_integer(block_length, "block_length")
    _positive_integer(random_seed, "random_seed", allow_zero=True)
    ids = tuple(choices)
    if not ids or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("choices must contain nonempty choice IDs.")
    if len(set(ids)) != len(ids):
        raise ValueError("choices must contain unique choice IDs.")
    if not len(predictions) or len(predictions) != len(standardized_residuals) or len(predictions) != len(sigma_values):
        raise ValueError("Predictions, residuals and sigma must have identical nonzero record counts.")
    expected = tuple(_finite_vector(row, "prediction") for row in predictions)
    residuals = tuple(_finite_vector(row, "standardized residual") for row in standardized_residuals)
    sigmas = tuple(_finite_vector(row, "sigma") for row in sigma_values)
    for prediction, residual, sigma in zip(expected, residuals, sigmas, strict=True):
        if prediction.shape != residual.shape or prediction.shape != sigma.shape or np.any(sigma <= 0):
            raise ValueError("Each prediction/residual/sigma row must align with strictly positive sigma.")

    counts = dict.fromkeys(ids, 0)
    failures = dict.fromkeys(ids, 0)
    samples: dict[str, list[tuple[tuple[float, ...], ...]]] = {choice: [] for choice in ids}
    successful = 0
    failed = 0
    rng = np.random.default_rng(random_seed)
    for replicate in range(requested_samples):
        if cancel_check is not None:
            cancel_check()
        generated = tuple(
            prediction + sigma * moving_block_residual_draw(residual, block_length, rng)
            for prediction, residual, sigma in zip(expected, residuals, sigmas, strict=True)
        )
        for row in generated:
            row.setflags(write=False)
        try:
            fit_rows = fit_sample(generated)
        except (FloatingPointError, np.linalg.LinAlgError):
            fit_rows = ()
        if cancel_check is not None:
            cancel_check()
        by_choice = {}
        for row in fit_rows:
            choice = row.get("choice_id")
            if choice not in counts or choice in by_choice:
                raise ValueError("Bootstrap fit returned an unknown or duplicate choice ID.")
            by_choice[choice] = row
        ranked = []
        for choice in ids:
            row = by_choice.get(choice)
            aicc = None if row is None else row.get("aicc")
            n_parameters = 0 if row is None else row.get("n_parameters", 0)
            centers = None if row is None else _centers(row.get("centers"), len(expected))
            valid = (
                row is not None and row.get("success", True) is True
                and isinstance(aicc, (int, float, np.integer, np.floating))
                and not isinstance(aicc, (bool, np.bool_)) and isfinite(float(aicc))
                and isinstance(n_parameters, (int, np.integer))
                and not isinstance(n_parameters, (bool, np.bool_)) and n_parameters >= 0
                and centers is not None
            )
            if valid and samples[choice]:
                valid = len(centers[0]) == len(samples[choice][0][0])
            if not valid:
                failures[choice] += 1
                continue
            samples[choice].append(centers)
            ranked.append((float(aicc), int(n_parameters), choice))
        if ranked:
            counts[min(ranked)[2]] += 1
            successful += 1
        else:
            failed += 1
        if progress_callback is not None:
            progress_callback(replicate + 1, requested_samples)

    return {
        "status": "not_computed" if requested_samples == 0 else "computed",
        "method": "moving_block_standardized_residual_bootstrap/v1",
        "interpretation": "empirical_stability_not_calibrated_confidence",
        "requested_samples": requested_samples,
        "successful_samples": successful,
        "failed_samples": failed,
        "block_length": block_length,
        "effective_block_lengths": [min(block_length, row.size) for row in expected],
        "available_block_start_counts": [max(1, row.size - block_length + 1) for row in expected],
        "warnings": ["block_covers_entire_record"] if any(block_length >= row.size for row in expected) else [],
        "random_seed": random_seed,
        "selection_frequency_denominator": requested_samples,
        "selection_policy": ["aicc", "n_parameters", "choice_id"],
        "center_distribution_conditioning": "successful_fits_of_each_fixed_choice",
        "models": [
            {
                "choice_id": choice,
                "selection_count": counts[choice],
                "selection_frequency": counts[choice] / requested_samples if requested_samples else None,
                "successful_fit_count": len(samples[choice]),
                "failed_fit_count": failures[choice],
                "centers_by_record": _center_summary(samples[choice]),
            }
            for choice in ids
        ],
    }
