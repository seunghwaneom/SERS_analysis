"""Reusable synthetic validation protocol for potential-response diagnostics.

This module scores only deterministic synthetic cases supplied by the caller.
It never opens historical corpora or holdouts and never turns a validation
score into a universal acceptance claim.  The command-line runner in
``scripts/run_potential_response_validation.py`` adds scenario generation and
fresh, resumable receipt storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .potential_response import fit_group
from .potential_response_observables import enrich_result

SCENARIOS = (
    "redistribution",
    "shift",
    "both",
    "width",
    "asymmetric_background_misspecification",
    "missing_weak2176",
    "ar_noise",
    "overlap",
)

_MISSING = object()


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    """Explicit validation settings; no corpus or holdout path is accepted."""

    mode: str = "smoke"
    seed: int = 20260917
    include_sensitivity: bool = False
    potential_holdout: str = "not_accessed"
    spectral_block_holdout: str = "not_accessed"

    def __post_init__(self) -> None:
        if self.mode not in {"smoke", "pilot", "full"}:
            raise ValueError("mode must be smoke, pilot, or full")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if (
            self.potential_holdout != "not_accessed"
            or self.spectral_block_holdout != "not_accessed"
        ):
            raise ValueError("this validation protocol cannot open a holdout")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("validation payload cannot contain non-finite numbers")
        return float(value)
    return value


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def content_hash(value: Any) -> str:
    return sha256(canonical_bytes(value)).hexdigest()


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _numeric_vector(value: Any) -> np.ndarray:
    """Return a one-dimensional numeric vector without dropping elements."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return np.empty(0, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    if array.ndim != 1:
        return np.empty(0, dtype=float)
    return array


def _record_rows(value: Any) -> tuple[Any, ...]:
    return tuple(value) if _is_sequence(value) else ()


def _record_id(record: Any) -> str | None:
    if not isinstance(record, Mapping) or "record_id" not in record:
        return None
    value = record.get("record_id")
    if value is None:
        return None
    if isinstance(value, str):
        return value if value else None
    try:
        token = str(value)
    except Exception:
        return None
    return token if token else None


def _record_voltage(record: Any) -> float | None:
    if not isinstance(record, Mapping):
        return None
    try:
        voltage = float(record.get("voltage"))
    except (TypeError, ValueError, OverflowError):
        return None
    return voltage if np.isfinite(voltage) else None


def _declared_model_ids(settings: Any) -> tuple[str, ...] | None:
    """Read model choices when settings expose them, without fitting."""
    declared = (
        settings.get("models", _MISSING)
        if isinstance(settings, Mapping)
        else getattr(settings, "models", _MISSING)
    )
    if declared is _MISSING or isinstance(declared, (str, bytes, bytearray)):
        return None
    if isinstance(declared, Mapping):
        return tuple(str(value) for value in declared)
    if _is_sequence(declared):
        return tuple(str(value) for value in declared)
    return None


def _validate_model_request(
    settings: Any, model_id: str | None, operation: str
) -> str | None:
    """Reject impossible/ambiguous choices before calling the fitter."""
    declared = _declared_model_ids(settings)
    token = None if model_id is None else str(model_id)
    if declared is not None:
        if token is None and len(declared) > 1:
            raise ValueError(
                f"{operation}: model_id is required when multiple models are configured; "
                f"available={list(declared)!r}"
            )
        if token is not None and token not in declared:
            raise ValueError(
                f"{operation}: requested model_id {token!r} is unavailable in settings; "
                f"available={list(declared)!r}"
            )
    return token


def _select_model_id(
    models: Mapping[str, Any], model_id: str | None, operation: str
) -> str:
    """Select only an explicit model or the sole available model."""
    available = tuple(str(key) for key in models)
    if model_id is not None:
        token = str(model_id)
        if token not in models:
            raise ValueError(
                f"{operation}: requested model_id {token!r} is unavailable; available={list(available)!r}"
            )
        return token
    if len(available) == 1:
        return available[0]
    raise ValueError(
        f"{operation}: model_id is required when multiple models are available; available={list(available)!r}"
    )


def _pair_records(fitted_records: Any, truth_records: Any) -> dict[str, Any]:
    """Pair records by IDs, or by unique voltage when IDs are unavailable."""
    fitted = _record_rows(fitted_records)
    truth = _record_rows(truth_records)
    fitted_ids = tuple(_record_id(item) for item in fitted)
    truth_ids = tuple(_record_id(item) for item in truth)
    fitted_has_ids = any(item is not None for item in fitted_ids)
    truth_has_ids = any(item is not None for item in truth_ids)
    pairs: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    matched_fitted: set[int] = set()
    matched_truth: set[int] = set()

    def append_pair(fitted_index: int, truth_index: int, record_id: str | None) -> None:
        matched_fitted.add(fitted_index)
        matched_truth.add(truth_index)
        pairs.append(
            {
                "fitted": fitted[fitted_index],
                "truth": truth[truth_index],
                "record_id": record_id,
                "fit_voltage": _record_voltage(fitted[fitted_index]),
                "truth_voltage": _record_voltage(truth[truth_index]),
                "fitted_index": fitted_index,
                "truth_index": truth_index,
            }
        )

    def pair_by_voltage(*, only_without_ids: bool = False) -> None:
        fitted_by_voltage: dict[float, list[int]] = {}
        truth_by_voltage: dict[float, list[int]] = {}
        for index, record in enumerate(fitted):
            if only_without_ids and fitted_ids[index] is not None:
                continue
            voltage = _record_voltage(record)
            if voltage is not None and index not in matched_fitted:
                fitted_by_voltage.setdefault(voltage, []).append(index)
        for index, record in enumerate(truth):
            if only_without_ids and truth_ids[index] is not None:
                continue
            voltage = _record_voltage(record)
            if voltage is not None and index not in matched_truth:
                truth_by_voltage.setdefault(voltage, []).append(index)
        for truth_index, record in enumerate(truth):
            if truth_index in matched_truth:
                continue
            if only_without_ids and truth_ids[truth_index] is not None:
                continue
            voltage = _record_voltage(record)
            if voltage is None:
                continue
            fitted_indices = fitted_by_voltage.get(voltage, [])
            truth_indices = truth_by_voltage.get(voltage, [])
            if len(fitted_indices) != 1 or len(truth_indices) != 1:
                if fitted_indices or truth_indices:
                    ambiguous.append(
                        {"voltage": voltage, "reason": "non_unique_voltage"}
                    )
                continue
            append_pair(fitted_indices[0], truth_indices[0], None)

    if fitted_has_ids and truth_has_ids:
        strategy = "record_id"
        fitted_by_id: dict[str, list[int]] = {}
        truth_by_id: dict[str, list[int]] = {}
        for index, record_id in enumerate(fitted_ids):
            if record_id is not None:
                fitted_by_id.setdefault(record_id, []).append(index)
        for index, record_id in enumerate(truth_ids):
            if record_id is not None:
                truth_by_id.setdefault(record_id, []).append(index)
        # Iterate in truth order so paired coordinates follow the truth input,
        # while duplicate identifiers are excluded rather than guessed.
        for truth_index, record_id in enumerate(truth_ids):
            if record_id is None:
                continue
            fitted_indices = fitted_by_id.get(record_id, [])
            truth_indices = truth_by_id.get(record_id, [])
            if len(fitted_indices) != 1 or len(truth_indices) != 1:
                if fitted_indices or truth_indices:
                    ambiguous.append(
                        {"record_id": record_id, "reason": "non_unique_record_id"}
                    )
                continue
            append_pair(fitted_indices[0], truth_indices[0], record_id)
        # A case may carry IDs on only some rows.  Rows without IDs can still
        # be paired by a unique voltage, but ID-bearing rows are never guessed.
        if any(item is None for item in fitted_ids) and any(
            item is None for item in truth_ids
        ):
            strategy = "record_id_then_voltage"
            pair_by_voltage(only_without_ids=True)
    else:
        # If one side has no IDs, IDs cannot establish a cross-side identity;
        # use voltage only when each side has one unambiguous row at that value.
        strategy = "voltage"
        pair_by_voltage()

    public_pairs = [
        {
            "record_id": item["record_id"],
            "voltage": item["truth_voltage"],
            "truth_voltage": item["truth_voltage"],
            "fit_voltage": item["fit_voltage"],
        }
        for item in pairs
    ]
    return {
        "pairs": pairs,
        "public_pairs": public_pairs,
        "strategy": strategy,
        "matched_pair_count": len(pairs),
        "matched_pair_denominator": len(truth),
        "matched_pair_metric_denominator": len(pairs),
        "ambiguous_pair_count": len(ambiguous),
        "ambiguous_pairs": ambiguous,
        "unmatched_fitted_count": max(0, len(fitted) - len(matched_fitted)),
        "unmatched_truth_count": max(0, len(truth) - len(matched_truth)),
    }


def _indexwise_errors(estimated: np.ndarray, actual: np.ndarray) -> list[float]:
    """Compare the original component indices; never compact around NaNs."""
    errors: list[float] = []
    for index in range(min(estimated.size, actual.size)):
        estimate = estimated[index]
        target = actual[index]
        if np.isfinite(estimate) and np.isfinite(target):
            errors.append(float(estimate - target))
    return errors


def _unavailable_score(
    scenario: str, *, model_id: str | None = None, reason: str = "no_model"
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "fit_failed",
        "scenario": scenario,
        "spectral_error": None,
        "spectral_error_metric": "center_position_rmse_cm1",
        "spectral_error_units": "cm^-1",
        "spectral_error_is_intensity_residual": False,
        "spectral_error_description": (
            "RMSE of matched component center positions in cm^-1; not an intensity residual"
        ),
        "spectral_error_interpretation": (
            "center-position RMSE in cm^-1, not an intensity residual"
        ),
        "spectral_error_denominator": 0,
        "matched_pairs": [],
        "matched_pair_count": 0,
        "matched_pair_denominator": 0,
        "matched_pair_expected_denominator": 0,
        "matched_pair_metric_denominator": 0,
        "matching": {
            "strategy": "unavailable",
            "matched_pair_count": 0,
            "matched_pair_denominator": 0,
            "matched_pair_metric_denominator": 0,
            "ambiguous_pair_count": 0,
            "ambiguous_pairs": [],
            "unmatched_fitted_count": 0,
            "unmatched_truth_count": 0,
        },
        "slope_bias": None,
        "slope_rmse": None,
        "slope_error_denominator": 0,
        "slope_pair_denominator": 0,
        "slope_voltage_pair_denominator": 0,
        "slope_component_denominator": 0,
        "slope_voltage_delta": None,
        "sign_error_count": None,
        "sign_error_denominator": 0,
        "detection": {
            "status": "unavailable",
            "coverage_scope": "synthetic_case_only",
            "reason": reason,
        },
    }
    if model_id is not None:
        result["model_id"] = model_id
    return result


def score_case(
    scenario: str,
    truth_records: Sequence[Mapping[str, Any]],
    fit_payload: Mapping[str, Any],
    *,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Record center-position and trajectory errors with explicit denominators.

    ``spectral_error`` is a center-position RMSE in cm^-1.  It is not an
    intensity residual.  Component values are compared at their original
    indices; a missing/non-finite component remains unavailable.
    """
    models = fit_payload.get("models", {}) if isinstance(fit_payload, Mapping) else {}
    if not isinstance(models, Mapping) or not models:
        return _unavailable_score(scenario, model_id=model_id)
    selected_id = _select_model_id(models, model_id, "score_case")
    model = models[selected_id]
    if not isinstance(model, Mapping):
        return _unavailable_score(
            scenario, model_id=selected_id, reason="selected_model_not_mapping"
        )

    fitted_records = model.get("records", ())
    truth_rows = _record_rows(truth_records)
    matching = _pair_records(fitted_records, truth_rows)
    pairs = matching["pairs"]
    center_errors: list[float] = []
    for pair in pairs:
        fitted = pair["fitted"]
        truth = pair["truth"]
        estimated = _numeric_vector(
            fitted.get("centers_cm1", ()) if isinstance(fitted, Mapping) else ()
        )
        actual = _numeric_vector(
            truth.get("centers_cm1", ()) if isinstance(truth, Mapping) else ()
        )
        center_errors.extend(_indexwise_errors(estimated, actual))
    denominator = len(center_errors)
    spectral_error = (
        float(np.sqrt(np.mean(np.square(center_errors)))) if center_errors else None
    )

    # Slope contrasts use only retained matching pairs and the first/last
    # distinct true voltages.  The true coordinate is never taken from an
    # unmatched endpoint in the original truth sequence.
    voltage_groups: dict[float, list[dict[str, Any]]] = {}
    for pair in pairs:
        voltage = pair["truth_voltage"]
        if voltage is not None:
            voltage_groups.setdefault(voltage, []).append(pair)
    distinct_voltages = sorted(voltage_groups)
    slope_errors: list[float] = []
    signs: list[bool] = []
    slope_voltage_delta: float | None = None
    slope_pair_denominator = 0
    if len(distinct_voltages) >= 2:
        first = voltage_groups[distinct_voltages[0]][0]
        last = voltage_groups[distinct_voltages[-1]][-1]
        delta_voltage = float(distinct_voltages[-1] - distinct_voltages[0])
        if delta_voltage != 0.0:
            slope_voltage_delta = delta_voltage
            slope_pair_denominator = 1
            first_fit = _numeric_vector(first["fitted"].get("centers_cm1", ()))
            last_fit = _numeric_vector(last["fitted"].get("centers_cm1", ()))
            first_truth = _numeric_vector(first["truth"].get("centers_cm1", ()))
            last_truth = _numeric_vector(last["truth"].get("centers_cm1", ()))
            for index in range(
                min(
                    first_fit.size,
                    last_fit.size,
                    first_truth.size,
                    last_truth.size,
                )
            ):
                values = (
                    first_fit[index],
                    last_fit[index],
                    first_truth[index],
                    last_truth[index],
                )
                if all(np.isfinite(value) for value in values):
                    observed_slope = (
                        last_fit[index] - first_fit[index]
                    ) / delta_voltage
                    true_slope = (
                        last_truth[index] - first_truth[index]
                    ) / delta_voltage
                    slope_errors.append(float(observed_slope - true_slope))
                    signs.append(bool(np.sign(observed_slope) != np.sign(true_slope)))
    if slope_errors:
        slope_bias = float(np.mean(slope_errors))
        slope_rmse = float(np.sqrt(np.mean(np.square(slope_errors))))
        sign_error_count = int(sum(signs))
    else:
        slope_bias = slope_rmse = None
        sign_error_count = None
    slope_error_denominator = len(slope_errors)
    sign_error_denominator = len(slope_errors)

    flags_value = model.get("flags", ())
    flags = [str(flag) for flag in flags_value] if _is_sequence(flags_value) else []
    detected = 0
    for pair in pairs:
        row = pair["fitted"]
        area = (
            _numeric_vector(row.get("areas", ()))
            if isinstance(row, Mapping)
            else np.empty(0)
        )
        if area.size and np.any(np.isfinite(area) & (area > 0.0)):
            detected += 1
    return {
        "status": "available",
        "scenario": scenario,
        "model_id": selected_id,
        "spectral_error": spectral_error,
        "spectral_error_metric": "center_position_rmse_cm1",
        "spectral_error_units": "cm^-1",
        "spectral_error_is_intensity_residual": False,
        "spectral_error_description": (
            "RMSE of matched component center positions in cm^-1; not an intensity residual"
        ),
        "spectral_error_interpretation": (
            "center-position RMSE in cm^-1, not an intensity residual"
        ),
        "spectral_error_denominator": denominator,
        "matched_pairs": matching["public_pairs"],
        "matched_pair_count": matching["matched_pair_count"],
        "matched_pair_denominator": matching["matched_pair_denominator"],
        "matched_pair_expected_denominator": len(truth_rows),
        "matched_pair_metric_denominator": matching["matched_pair_metric_denominator"],
        "matched_record_count": matching["matched_pair_count"],
        "matching": {
            key: value
            for key, value in matching.items()
            if key not in {"pairs", "public_pairs"}
        },
        "slope_bias": slope_bias,
        "slope_rmse": slope_rmse,
        "slope_error_denominator": slope_error_denominator,
        "slope_pair_denominator": slope_pair_denominator,
        "slope_voltage_pair_denominator": slope_pair_denominator,
        "slope_component_denominator": slope_error_denominator,
        "slope_voltage_delta": slope_voltage_delta,
        "sign_error_count": sign_error_count,
        "sign_error_denominator": sign_error_denominator,
        "detection": {
            "status": "available",
            "detected_record_count": detected,
            "expected_record_count": len(truth_rows),
            "matched_record_count": matching["matched_pair_count"],
            "component_identity": "synthetic_role_order",
            "component_identity_scope": "not_mechanism_identity",
            "component_identity_note": (
                "original component indices are retained; non-finite values are unavailable and not reindexed"
            ),
            "coverage_scope": "synthetic_case_only_not_universal_acceptance",
            "noise_failure": any("noise" in flag.casefold() for flag in flags),
        },
    }


def _assert_synthetic_case(
    case: Mapping[str, Any],
    group: Mapping[str, Any],
    scenario: str,
    *,
    truth_records: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Admit only explicitly synthetic, complete input groups."""
    if "source_kind" not in case:
        raise ValueError(f"{scenario}: source_kind is required and must be synthetic")
    declared_source = case.get("source_kind")
    if declared_source != "synthetic":
        raise ValueError(f"{scenario}: source_kind must be synthetic")

    if "source_kind" in group and group.get("source_kind") != "synthetic":
        raise ValueError(f"{scenario}: group.source_kind must be synthetic")

    for container_name, container in (("case", case), ("group", group)):
        for key in ("holdout_access", "measured_holdout_access"):
            value = container.get(key)
            if value not in (None, "none"):
                raise ValueError(
                    f"{scenario}: {container_name}.{key} declares measured/holdout input"
                )

    records = group.get("records", _MISSING)
    if not _is_sequence(records) or not records:
        raise ValueError(f"{scenario}: group.records must be a non-empty sequence")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{scenario}: group.records[{index}] must be a mapping")
        if "source_kind" in record and record.get("source_kind") != "synthetic":
            raise ValueError(
                f"{scenario}: group.records[{index}].source_kind must be synthetic"
            )
        metadata = record.get("metadata", _MISSING)
        if not isinstance(metadata, Mapping):
            raise ValueError(
                f"{scenario}: group.records[{index}].metadata must be a mapping"
            )
        if metadata.get("source_kind") != "synthetic":
            raise ValueError(
                f"{scenario}: group.records[{index}].metadata.source_kind must be synthetic"
            )
        for key in ("holdout_access", "measured_holdout_access"):
            value = metadata.get(key)
            if value not in (None, "none"):
                raise ValueError(
                    f"{scenario}: group.records[{index}].metadata.{key} declares measured/holdout input"
                )

    if not _is_sequence(truth_records) or not truth_records:
        raise ValueError(f"{scenario}: truth_records must be a non-empty sequence")
    for index, truth in enumerate(truth_records):
        if not isinstance(truth, Mapping):
            raise ValueError(f"{scenario}: truth_records[{index}] must be a mapping")
        if "source_kind" in truth and truth.get("source_kind") != "synthetic":
            raise ValueError(
                f"{scenario}: truth_records[{index}].source_kind must be synthetic"
            )
        for key in ("holdout_access", "measured_holdout_access"):
            value = truth.get(key)
            if value not in (None, "none"):
                raise ValueError(
                    f"{scenario}: truth_records[{index}].{key} declares measured/holdout input"
                )
        truth_metadata = truth.get("metadata", _MISSING)
        if truth_metadata is not _MISSING:
            if not isinstance(truth_metadata, Mapping):
                raise ValueError(
                    f"{scenario}: truth_records[{index}].metadata must be a mapping"
                )
            if truth_metadata.get("source_kind") != "synthetic":
                raise ValueError(
                    f"{scenario}: truth_records[{index}].metadata.source_kind must be synthetic"
                )
    return "synthetic"


def validate_case(
    group: Mapping[str, Any],
    settings: Any,
    truth_records: Sequence[Mapping[str, Any]],
    *,
    scenario: str,
    source_kind: str,
    config: ValidationConfig | None = None,
    model_id: str | None = None,
    sensitivity: Callable[[Mapping[str, Any], Any], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit one explicitly supplied synthetic case and return scoped diagnostics."""
    if not isinstance(group, Mapping):
        raise TypeError("group must be a mapping")
    validated_source = _assert_synthetic_case(
        {"source_kind": source_kind},
        group,
        scenario,
        truth_records=truth_records,
    )
    _validate_model_request(settings, model_id, "validate_case")
    protocol = config or ValidationConfig()
    try:
        fitted_group = fit_group(group, settings)
    except Exception as exc:
        fitted_group = {
            "group_id": group.get("group_id"),
            "identity": group.get("identity", {}),
            "models": {},
            "status": "failed",
            "failures": [{"error": f"{type(exc).__name__}: {exc}"}],
            "records": group.get("records", []),
        }
    payload = {
        "schema_version": "sers-potential-response-validation/v1",
        "groups": [fitted_group],
        "settings": settings.to_dict() if hasattr(settings, "to_dict") else {},
        "truth_scope": "synthetic_case_only",
        "holdout_access": "none",
    }
    enriched = enrich_result(payload, settings)
    models = fitted_group.get("models", {})
    selected_id = (
        _select_model_id(models, model_id, "validate_case")
        if isinstance(models, Mapping) and models
        else None
    )
    score = score_case(
        scenario, truth_records, {"models": models}, model_id=selected_id
    )
    if protocol.include_sensitivity and sensitivity is not None:
        sensitivity_result = sensitivity(group, settings)
    else:
        sensitivity_result = {
            "status": "not_run",
            "reason": "not_requested_in_this_validation_mode",
        }
    return {
        "scenario": scenario,
        "source_kind": validated_source,
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "fit": fitted_group,
        "diagnostics": enriched.get("diagnostics", {}),
        "score": score,
        "sensitivity": sensitivity_result,
        "scope": {
            "potential_holdout": protocol.potential_holdout,
            "measured_holdout_access": "none",
            "synthetic_disjoint_from_measured_corpus": True,
            "potential_holdout_conditional_area_background_refit": "not_run",
            "spectral_block_holdout": protocol.spectral_block_holdout,
            "spectral_block_holdout_protocol": "not_run",
            "endpoint_extrapolation": "not_estimated",
            "spot_influence": "caller_declared",
        },
    }


def run_validation_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    settings: Any | None = None,
    config: ValidationConfig | None = None,
    sensitivity: Callable[[Mapping[str, Any], Any], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate caller-supplied synthetic cases in deterministic input order."""
    protocol = config or ValidationConfig()
    results = []
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise TypeError("each validation case must be a mapping")
        group = case.get("group")
        truth = case.get("truth_records", case.get("truth", ()))
        case_settings = case.get("settings", settings)
        scenario = str(case.get("scenario", f"case-{index}"))
        if not isinstance(group, Mapping) or case_settings is None:
            raise ValueError(f"{scenario}: group and settings are required")
        validated_source = _assert_synthetic_case(
            case, group, scenario, truth_records=truth
        )
        model_id = case.get("model_id")
        _validate_model_request(case_settings, model_id, "run_validation_cases")
        result = validate_case(
            group,
            case_settings,
            truth,
            scenario=scenario,
            source_kind=validated_source,
            config=protocol,
            model_id=model_id,
            sensitivity=sensitivity,
        )
        result["case_id"] = str(case.get("case_id", scenario))
        results.append(result)
    return {
        "schema_version": "sers-potential-response-validation/v1",
        "scientific_status": "conditional_unvalidated_not_paper_ready",
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "mode": protocol.mode,
        "n_cases": len(results),
        "results": results,
        "holdout_access": "none",
        "measured_holdout_access": "none",
        "synthetic_disjoint_from_measured_corpus": True,
        "acceptance": "coverage_scoped_validation_not_universal_acceptance",
    }


def receipt(
    case: Mapping[str, Any], *, code_sha256: str, settings_sha256: str
) -> dict[str, Any]:
    """Create an immutable per-case receipt body with a self-hash."""
    body = {
        "schema_version": "sers-potential-response-validation-receipt/v1",
        "case": case,
        "code_sha256": str(code_sha256),
        "settings_sha256": str(settings_sha256),
    }
    return {**body, "receipt_sha256": content_hash(body)}


def verify_receipt(
    value: Mapping[str, Any], *, code_sha256: str, settings_sha256: str
) -> None:
    """Validate immutable receipt and resume guards."""
    if (
        value.get("code_sha256") != code_sha256
        or value.get("settings_sha256") != settings_sha256
    ):
        raise ValueError("validation receipt code/settings guard failed")
    body = {key: item for key, item in value.items() if key != "receipt_sha256"}
    if value.get("receipt_sha256") != content_hash(body):
        raise ValueError("validation receipt content hash mismatch")


def append_receipt(root: str | Path, value: Mapping[str, Any], *, case_id: str) -> Path:
    """Write a new receipt only; an existing receipt is never overwritten."""
    if (
        not isinstance(case_id, str)
        or not case_id
        or case_id in {".", ".."}
        or any(token in case_id for token in ("/", "\\"))
    ):
        raise ValueError("case_id must be a non-empty path-safe token")
    destination = Path(root) / "receipts" / f"{case_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(
            f"immutable validation receipt already exists: {destination}"
        )
    destination.write_bytes(canonical_bytes(value))
    return destination


__all__ = [
    "SCENARIOS",
    "ValidationConfig",
    "canonical_bytes",
    "content_hash",
    "score_case",
    "validate_case",
    "run_validation_cases",
    "receipt",
    "verify_receipt",
    "append_receipt",
]
