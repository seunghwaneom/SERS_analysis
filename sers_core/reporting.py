from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from numbers import Real
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, get_args, get_type_hints

import matplotlib.pyplot as plt
import numpy as np

from .io import _extract_date_from_path
from .publication_export import export_publication_figure
from .publication_aggregation import AggregateProvenance
from .publication_inference import SlopeInference
from .publication_provenance import ProvenanceGraph, canonical_json_bytes, report_provenance_attachment, validate_report_provenance

from .plotting import (
    CENTER_VOLTAGE_MANIFEST_FILENAME,
    MATPLOTLIB_LOCK,
    export_staged_center_voltage_plots,
    iter_analysis_gallery_figures,
    iter_staged_fit_overlay_figures,
)
from .types import AnalysisResult, ModelChoice, ResolvedAnalysisPlan
from .scenarios import _recommendation_from_dict, archived_analysis_plan_from_dict, analysis_plan_to_dict
from .assessment_reporting import _redact_paths

CM_INV = "cm\u207b\u00b9"
R2_LABEL = "R\u00b2"

if TYPE_CHECKING:
    from .batch_plan import FrozenBatchPlan


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^\w\-. ]+", "_", text.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    if cleaned in {".", ".."}:
        return "group"
    return cleaned or "group"


def _unique_safe_name(text: str, used: dict[str, str]) -> str:
    base = _safe_name(text)
    owner = used.get(base)
    if owner is None or owner == text:
        used[base] = text
        return base
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    unique = f"{base}_{digest}"
    used[unique] = text
    return unique


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_json_safe(value):
    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def resolve_report_output_path(
    base_dir: str | Path,
    output_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    save_scope: str = "selected",
) -> Path:
    """Return the report directory without touching the filesystem."""
    if output_dir is not None:
        return Path(output_dir)
    if output_root is None:
        project_root = Path(__file__).resolve().parents[1]
        data_root = project_root / "Data"
    else:
        data_root = Path(output_root)
    date_tag = _extract_date_from_path(str(base_dir))
    dataset_tag = _safe_name(Path(base_dir).name)
    return data_root / date_tag / _safe_name(save_scope) / dataset_tag


REPORT_MANIFEST_SCHEMA_VERSION = "sers-report-manifest/v2"
REPORT_MANIFEST_TYPE = "sers-report-manifest"
_REPORT_MANIFEST_FILENAME = "summary_manifest.json"

_VOLTAGE_MATRIX_STATUSES = frozenset({
    "global_eligible",
    "global_ineligible_insufficient_voltage",
    "input_integrity_error",
})
_VOLTAGE_MATRIX_ROW_STATUSES = frozenset({
    "included_global",
    "duplicate_replicate",
    "individual_only_non_applied",
    "individual_only_nonfinite_voltage",
})
_MATRIX_EXCLUSION_STATUSES = frozenset({"excluded_missing_record"})
_QC_CELL_STATUSES = frozenset({
    "observed",
    "duplicate_replicate",
    "missing_expected_voltage",
})
_ASSESSMENT_OPERATION_STATUSES = frozenset({
    "ready",
    "peak_selection_required",
    "unsupported_selection",
    "running",
    "failed",
    "cancelled",
    "stale_discarded",
})
_DECISION_STATUSES = frozenset({"recommended", "ambiguous", "no_eligible_model"})
_FIT_STATUSES = frozenset({"fit_success", "fit_failed"})
_MODEL_CHOICE_HINTS = get_type_hints(ModelChoice)
_SUPPORTED_MODEL_FAMILIES = frozenset(get_args(_MODEL_CHOICE_HINTS["family"]))
_CENTER_COVARIANCE_SOURCES = frozenset({"winning_full_native_grid_weighted_jacobian"})
_SLOPE_COVARIANCE_SOURCES = frozenset({"center_covariance_gls_propagation"})
_ASSESSMENT_METRICS = (
    "neg2_log_likelihood",
    "aic",
    "aicc",
    "bic",
    "chi2",
    "chi2_dof",
    "reduced_chi2",
    "covariance_condition",
)


class ReportPublicationError(RuntimeError):
    """Report publication failed; prior output may require manual recovery."""

    def __init__(
        self,
        message: str,
        *,
        recovery_backup: Path | None = None,
    ) -> None:
        self.recovery_backup = recovery_backup
        super().__init__(message)


class ReportManifestView(Mapping[str, object]):
    """Immutable, validated view of a report manifest."""

    __slots__ = ("_payload",)
    is_legacy = False
    publishable = True

    def __init__(self, payload: Mapping[str, object]) -> None:
        self._payload = MappingProxyType(
            {str(key): _readonly_json(value) for key, value in payload.items()}
        )

    def __getitem__(self, key: str) -> object:
        return self._payload[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._payload)

    def __len__(self) -> int:
        return len(self._payload)

    @property
    def inference_support(self) -> str:
        rows = [
            row for region in self._payload.get("regions", ())
            for name in ("spot_slopes", "aggregate_slopes")
            for row in region.get(name, ())
        ]
        supported = {"none", "single_spot", "arithmetic_mean_spot_slopes",
                     "correlated_gls_spot_slopes", "correlated_gls", "descriptive_ols"}
        if any(row.get("method") not in supported for row in rows):
            return "unsupported_method"
        if not rows or any(row.get("inference") is None for row in rows):
            return "legacy_unspecified"
        return "declared_conditional_or_descriptive"

    @property
    def experimental_inference_supported(self) -> bool:
        return False

    @property
    def provenance_graph(self) -> ProvenanceGraph | None:
        if "provenance" not in self._payload:
            return None
        return validate_report_provenance(json.loads(canonical_json_bytes(self._payload)))


class LegacyReportManifestView(ReportManifestView):
    """Read-only view of a schema-less report v1 artifact."""

    is_legacy = True
    publishable = False


def _readonly_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _readonly_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_readonly_json(item) for item in value)
    return value


def _plain_json(value: object) -> object:
    if isinstance(value, (SlopeInference, AggregateProvenance)):
        return value.to_dict()
    if is_dataclass(value):
        return {
            item.name: _plain_json(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, np.ndarray):
        return [_plain_json(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        if type(value).__name__ == "_FrozenJsonObject" or (
            bool(value)
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {item[0]: _plain_json(item[1]) for item in value}
        return [_plain_json(item) for item in value]
    if isinstance(value, list):
        return [_plain_json(item) for item in value]
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _sha256_identity(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _compatible_plan_payload(plan: ResolvedAnalysisPlan) -> dict[str, object]:
    return analysis_plan_to_dict(plan)


def _finite_or_none(value: object) -> int | float | None:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    return None


def _matrix_payload(matrix: object) -> dict[str, object]:
    active = np.asarray(matrix.active_mask, dtype=bool)
    rows = [
        {
            "matrix_id": row.matrix_id,
            "spot_id": row.spot_id,
            "voltage_hex": row.voltage_hex,
            "record_id": row.record_id,
            "canonical_filepath_id": _sha256_identity(row.canonical_filepath),
            "row_status": row.row_status,
        }
        for row in matrix.rows
    ]
    return {
        "matrix_id": matrix.matrix_id,
        "matrix_input_sha256": matrix.matrix_input_sha256,
        "region_id": matrix.region_id,
        "region_bounds_cm1": _plain_json(matrix.region_bounds_cm1),
        "canonical_parent_id": _sha256_identity(matrix.canonical_parent),
        "selected_candidate_ids": list(matrix.selected_candidate_ids),
        "status": matrix.status,
        "dimensions": {
            "stored_rows": int(active.shape[0]),
            "max_points": int(active.shape[1]),
            "active_points": int(np.count_nonzero(active)),
        },
        "rows": rows,
        "exclusions": [
            {
                "region_id": item.region_id,
                "canonical_parent_id": _sha256_identity(item.canonical_parent),
                "reference_id": item.reference_id,
                "status": item.status,
                "reason": item.reason,
            }
            for item in matrix.exclusions
        ],
        "qc_cells": [
            {
                "matrix_id": item.matrix_id,
                "spot_id": item.spot_id,
                "voltage_hex": float(np.float64(0.0 if item.voltage == 0.0 else item.voltage)).hex(),
                "status": item.status,
                "record_ids": list(item.record_ids),
            }
            for item in matrix.qc_cells
        ],
        "input_errors": [
            {
                "canonical_parent_id": _sha256_identity(item.canonical_parent),
                "record_id": item.record_id,
                "field": item.field,
                "reason": item.reason,
            }
            for item in matrix.input_errors
        ],
    }


def _center_covariance_payload(provenance: object) -> dict[str, object]:
    covariance = provenance.center_covariance
    if covariance is None:
        return {
            "values": None,
            "order": [],
            "source": None,
            "method": None,
            "condition_number": None,
            "validity": {"status": "unavailable", "reason": "center_covariance_unavailable"},
        }
    return {
        "values": _plain_json(covariance.values),
        "order": [_plain_json(item) for item in covariance.order],
        "source": covariance.source,
        "method": covariance.method,
        "condition_number": covariance.condition_number,
        "validity": {"status": "valid", "reason": None},
    }


def _matrix_fit_payload(item: object) -> dict[str, object]:
    return {
        "matrix_id": item.matrix_id,
        "matrix_input_sha256": item.matrix_input_sha256,
        "assessment_input_sha256": item.assessment_input_sha256,
        "choice_id": item.choice_id,
        "fit_status": item.fit_status,
        "decision_status": item.decision_status,
        "objective_row_ids": [list(identity) for identity in item.objective_row_ids],
        "used_all_active_native_points": item.used_all_active_native_points,
        "center_covariance_axis_ids": [list(identity) for identity in item.center_covariance_axis_ids],
        "center_covariance": _center_covariance_payload(item),
    }


def _assessment_payload(
    recommendation: object, selected_choice: ModelChoice | None = None
) -> dict[str, object]:
    choices: list[dict[str, object]] = []
    metric_names = (
        "neg2_log_likelihood", "aic", "aicc", "bic", "chi2",
        "chi2_dof", "reduced_chi2", "covariance_condition",
    )
    for assessment in recommendation.assessments:
        unavailable = {
            name: "scientific_value_unavailable"
            for name in metric_names
            if _finite_or_none(getattr(assessment, name)) is None
        }
        unavailable["chi2_p_value"] = "not_calibrated_for_estimated_noise"
        matrix_fits = [
            _matrix_fit_payload(item)
            for item in assessment.matrix_fit_provenance
        ]
        choice_id = f"{assessment.choice.family}_{assessment.choice.component_count}"
        choices.append({
            "choice_id": choice_id,
            "family": assessment.choice.family,
            "component_count": assessment.choice.component_count,
            "record_count": assessment.record_count,
            "n": assessment.n_points,
            "k": assessment.n_parameters,
            **{name: _finite_or_none(getattr(assessment, name)) for name in metric_names},
            "chi2_p_value": None,
            "eligible": assessment.eligible,
            "rejection_reasons": list(assessment.rejection_reasons),
            "residuals": _plain_json(assessment.residuals),
            "fit_status": assessment.fit_status,
            "matrix_fits": matrix_fits,
            "unavailable_reasons": unavailable,
        })
    selected = selected_choice if selected_choice is not None else recommendation.recommendation
    return {
        "assessment_operation": recommendation.assessment_operation,
        "decision_status": recommendation.status,
        "selected_choice_id": None if selected is None else f"{selected.family}_{selected.component_count}",
        "assessment_input_sha256": recommendation.assessment_input_sha256,
        "choices": choices,
    }


def _spot_slope_payload(item: object, slope_covariance: object | None) -> dict[str, object]:
    payload = _plain_json(item)
    assert isinstance(payload, dict)
    available = slope_covariance is not None and item.status == "slope_included"
    payload["covariance_provenance"] = {
        "source": slope_covariance.source if available else None,
        "interval_type": slope_covariance.interval_type if available else None,
        "availability": "available" if available else "unavailable",
        "reason": None if available else (item.uncertainty_unavailable_reason or "correlated_covariance_unavailable"),
    }
    return payload


def _slope_covariance_payload(value: object | None) -> dict[str, object] | None:
    if value is None:
        return None
    return {
        "values": _plain_json(value.values),
        "order": [_plain_json(item) for item in value.order],
        "source": value.source,
        "interval_type": value.interval_type,
        "validity": {"status": "valid", "reason": None},
    }


def _closed_object(
    value: object,
    location: str,
    allowed: set[str],
    required: set[str] | None = None,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be an object.")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{location} has unknown field: {unknown[0]}.")
    missing = sorted((required or allowed) - set(value))
    if missing:
        raise ValueError(f"{location} is missing required field: {missing[0]}.")
    return value


def _validated_slope_inference(
    value: object,
    method: object,
    interval_type: object,
    has_interval: bool,
    voltage_count: int | None,
) -> SlopeInference:
    inference = SlopeInference.from_dict(_plain_json(value))
    inference.validate_result(method, interval_type, has_interval, voltage_count)
    return inference


def _closed_sequence(value: object, location: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{location} must be an array.")
    return value


def _require_sha256(value: object, location: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{location} must be a lowercase SHA-256 digest.")


def _require_nonblank_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a nonblank string.")
    return value


def _require_locked_status(
    value: object, location: str, allowed: frozenset[str]
) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{location} is invalid.")
    return value


def _validate_finite_json(value: object, location: str) -> None:
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"{location} contains a non-finite number.")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} contains a non-string key.")
            _validate_finite_json(item, location)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _validate_finite_json(item, location)


def _validate_finite_real(value: object, location: str, *, nonnegative: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{location} must be a finite real number.")
    if nonnegative and value < 0:
        raise ValueError(f"{location} must be a non-negative finite real number.")


def _validate_model_choice_identity(
    family: object, component_count: object, location: str
) -> str:
    family_value = _require_nonblank_string(family, f"{location}.family")
    if family_value not in _SUPPORTED_MODEL_FAMILIES:
        raise ValueError(f"{location}.family is not a supported model family.")
    if (
        type(component_count) is not int
        or component_count < 1
    ):
        raise ValueError(f"{location}.component_count is not a supported component count.")
    return f"{family_value}_{component_count}"


def _validate_covariance_payload(
    value: object,
    location: str,
    order_keys: set[str],
    *,
    allowed_sources: frozenset[str] | None = None,
) -> Mapping[str, object]:
    data = _closed_object(
        value, location,
        {"values", "order", "source", "method", "condition_number", "validity"},
    )
    validity = _closed_object(data["validity"], f"{location}.validity", {"status", "reason"})
    order = _closed_sequence(data["order"], f"{location}.order")
    for index, item in enumerate(order):
        _closed_object(item, f"{location}.order[{index}]", order_keys)
    if validity["status"] == "valid":
        if (
            validity["reason"] is not None
            or not isinstance(data["source"], str)
            or not data["source"].strip()
            or not isinstance(data["method"], str)
            or not data["method"].strip()
            or (allowed_sources is not None and data["source"] not in allowed_sources)
        ):
            raise ValueError(f"{location} has invalid available provenance.")
        _validate_finite_real(
            data["condition_number"],
            f"{location}.condition_number",
            nonnegative=True,
        )
        values = _closed_sequence(data["values"], f"{location}.values")
        if len(values) != len(order):
            raise ValueError(f"{location}.values must match its canonical order.")
        for row_index, row in enumerate(values):
            row_values = _closed_sequence(row, f"{location}.values[{row_index}]")
            if len(row_values) != len(order):
                raise ValueError(f"{location}.values must be square.")
            for column_index, item in enumerate(row_values):
                _validate_finite_real(
                    item,
                    f"{location}.values[{row_index}][{column_index}]",
                )
    elif validity["status"] == "unavailable":
        if data["values"] is not None or order or any(data[key] is not None for key in ("source", "method", "condition_number")) or not isinstance(validity["reason"], str):
            raise ValueError(f"{location} has invalid unavailable provenance.")
    else:
        raise ValueError(f"{location}.validity.status is invalid.")
    return data


def _validate_assessment_payload(value: object, location: str) -> Mapping[str, object]:
    assessment = _closed_object(
        value, location,
        {"assessment_operation", "decision_status", "selected_choice_id", "assessment_input_sha256", "choices"},
    )
    assessment_digest = assessment["assessment_input_sha256"]
    _require_sha256(assessment_digest, f"{location}.assessment_input_sha256", optional=True)
    _require_locked_status(
        assessment["assessment_operation"],
        f"{location}.assessment_operation",
        _ASSESSMENT_OPERATION_STATUSES,
    )
    _require_locked_status(
        assessment["decision_status"], f"{location}.decision_status", _DECISION_STATUSES
    )
    choice_keys = {
        "choice_id", "family", "component_count", "record_count", "n", "k",
        "neg2_log_likelihood", "aic", "aicc", "bic", "chi2", "chi2_dof",
        "reduced_chi2", "chi2_p_value", "covariance_condition", "eligible",
        "rejection_reasons", "residuals", "fit_status", "matrix_fits", "unavailable_reasons",
    }
    matrix_fit_keys = {
        "matrix_id", "matrix_input_sha256", "assessment_input_sha256", "choice_id",
        "fit_status", "decision_status", "objective_row_ids", "used_all_active_native_points",
        "center_covariance_axis_ids", "center_covariance",
    }
    choice_ids: list[str] = []
    for choice_index, choice in enumerate(_closed_sequence(assessment["choices"], f"{location}.choices")):
        choice_data = _closed_object(choice, f"{location}.choices[{choice_index}]", choice_keys)
        model_choice_id = _validate_model_choice_identity(
            choice_data["family"],
            choice_data["component_count"],
            f"{location}.choices[{choice_index}]",
        )
        choice_id = _require_nonblank_string(
            choice_data["choice_id"], f"{location}.choices[{choice_index}].choice_id"
        )
        if choice_id != model_choice_id:
            raise ValueError(f"{location}.choices[{choice_index}].choice_id does not match its model choice.")
        if choice_id in choice_ids:
            raise ValueError(f"{location}.choices[{choice_index}].choice_id is duplicated.")
        choice_ids.append(choice_id)
        if any(type(choice_data[key]) is not int or choice_data[key] < 0 for key in ("record_count", "n", "k")):
            raise ValueError(f"{location}.choices[{choice_index}] has invalid counts.")
        if choice_data["fit_status"] is not None:
            _require_locked_status(
                choice_data["fit_status"],
                f"{location}.choices[{choice_index}].fit_status",
                _FIT_STATUSES,
            )
        unavailable = _closed_object(
            choice_data["unavailable_reasons"], f"{location}.choices[{choice_index}].unavailable_reasons",
            {"neg2_log_likelihood", "aic", "aicc", "bic", "chi2", "chi2_dof", "reduced_chi2", "covariance_condition", "chi2_p_value"},
            required={"chi2_p_value"},
        )
        if choice_data["chi2_p_value"] is not None or unavailable["chi2_p_value"] != "not_calibrated_for_estimated_noise":
            raise ValueError(f"{location}.choices[{choice_index}] implies calibrated frequentist coverage.")
        for metric in _ASSESSMENT_METRICS:
            metric_value = choice_data[metric]
            if metric_value is None:
                reason = unavailable.get(metric)
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(
                        f"{location}.choices[{choice_index}].{metric} lacks an unavailable reason."
                    )
            else:
                _validate_finite_real(
                    metric_value, f"{location}.choices[{choice_index}].{metric}"
                )
        for fit_index, fit in enumerate(_closed_sequence(choice_data["matrix_fits"], f"{location}.choices[{choice_index}].matrix_fits")):
            fit_data = _closed_object(
                fit, f"{location}.choices[{choice_index}].matrix_fits[{fit_index}]",
                matrix_fit_keys,
            )
            _require_locked_status(
                fit_data["fit_status"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].fit_status",
                _FIT_STATUSES,
            )
            _require_locked_status(
                fit_data["decision_status"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].decision_status",
                _DECISION_STATUSES,
            )
            for key in ("matrix_id", "matrix_input_sha256", "assessment_input_sha256"):
                _require_sha256(fit_data[key], f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].{key}")
            if assessment_digest is None or fit_data["assessment_input_sha256"] != assessment_digest:
                raise ValueError(
                    f"{location}.assessment_input_sha256 does not match "
                    f"choices[{choice_index}].matrix_fits[{fit_index}].assessment_input_sha256."
                )
            fit_choice_id = _require_nonblank_string(
                fit_data["choice_id"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].choice_id",
            )
            if fit_choice_id != choice_id:
                raise ValueError(
                    f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].choice_id "
                    "does not match its parent choice_id."
                )
            covariance = _validate_covariance_payload(
                fit_data["center_covariance"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].center_covariance",
                {"matrix_id", "spot_id", "voltage_hex", "record_id", "candidate_id", "component_id"},
                allowed_sources=_CENTER_COVARIANCE_SOURCES,
            )
            covariance_order = _closed_sequence(
                covariance["order"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].center_covariance.order",
            )
            expected_axis_ids = tuple(
                tuple(item[key] for key in (
                    "matrix_id", "spot_id", "voltage_hex", "record_id",
                    "candidate_id", "component_id",
                ))
                for item in covariance_order
            )
            axis_ids = tuple(
                tuple(_closed_sequence(axis_id, f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].center_covariance_axis_ids[{axis_index}]"))
                for axis_index, axis_id in enumerate(_closed_sequence(
                    fit_data["center_covariance_axis_ids"],
                    f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].center_covariance_axis_ids",
                ))
            )
            if any(len(axis_id) != 6 or any(not isinstance(item, str) or not item for item in axis_id) for axis_id in axis_ids):
                raise ValueError(f"{location}.choices[{choice_index}].matrix_fits[{fit_index}] has an invalid center covariance axis.")
            validity = _closed_object(
                covariance["validity"],
                f"{location}.choices[{choice_index}].matrix_fits[{fit_index}].center_covariance.validity",
                {"status", "reason"},
            )
            if (validity["status"] == "valid" and axis_ids != expected_axis_ids) or (
                validity["status"] == "unavailable" and axis_ids
            ):
                raise ValueError(f"{location}.choices[{choice_index}].matrix_fits[{fit_index}] center covariance axis does not match its canonical order.")
    selected_choice_id = assessment["selected_choice_id"]
    if selected_choice_id is not None:
        selected_choice_id = _require_nonblank_string(
            selected_choice_id, f"{location}.selected_choice_id"
        )
        if selected_choice_id not in choice_ids:
            raise ValueError(f"{location}.selected_choice_id does not identify a reported choice.")
    return assessment


def _validate_region_decision_copies(
    region: Mapping[str, object], assessment: Mapping[str, object], location: str
) -> None:
    selected_choice_id = assessment["selected_choice_id"]
    recommendation = _closed_object(
        region["recommendation"],
        f"{location}.recommendation",
        {
            "region_id", "status", "recommendation", "assessments", "rationale",
            "assessment_operation", "assessment_input_sha256",
        },
    )
    final_decision = _closed_object(
        region["final_decision"],
        f"{location}.final_decision",
        {"region_id", "choice", "origin", "override_reason", "decided_by", "decided_at"},
    )
    if recommendation["status"] != assessment["decision_status"]:
        raise ValueError(f"{location}.recommendation.status is inconsistent.")
    if recommendation["assessment_operation"] != assessment["assessment_operation"]:
        raise ValueError(f"{location}.recommendation.assessment_operation is inconsistent.")
    if recommendation["assessment_input_sha256"] != assessment["assessment_input_sha256"]:
        raise ValueError(f"{location}.recommendation.assessment_input_sha256 is inconsistent.")
    if selected_choice_id is None:
        if recommendation["recommendation"] is not None:
            raise ValueError(f"{location}.recommendation.recommendation is inconsistent.")
        return
    selected_choice = next(
        choice
        for choice in _closed_sequence(assessment["choices"], f"{location}.global_assessment.choices")
        if isinstance(choice, Mapping) and choice["choice_id"] == selected_choice_id
    )
    expected_choice_id = _validate_model_choice_identity(
        selected_choice["family"],
        selected_choice["component_count"],
        f"{location}.global_assessment.selected_choice",
    )
    final_location = f"{location}.final_decision.choice"
    final_choice = _closed_object(
        final_decision["choice"], final_location, {"family", "component_count"}
    )
    if _validate_model_choice_identity(
        final_choice["family"], final_choice["component_count"], final_location
    ) != expected_choice_id:
        raise ValueError(f"{final_location} is inconsistent with global_assessment.")
    recommended_choice = recommendation["recommendation"]
    if recommended_choice is not None:
        recommended_location = f"{location}.recommendation.recommendation"
        recommended_data = _closed_object(
            recommended_choice, recommended_location, {"family", "component_count"}
        )
        recommended_choice_id = _validate_model_choice_identity(
            recommended_data["family"], recommended_data["component_count"], recommended_location
        )
        if recommended_choice_id not in {choice["choice_id"] for choice in assessment["choices"]}:
            raise ValueError(f"{recommended_location} does not identify a reported choice.")
        if (
            final_decision["origin"] != "analyst_override"
            and recommended_choice_id != expected_choice_id
        ):
            raise ValueError(f"{recommended_location} is inconsistent with global_assessment.")


def _validate_interval_95(value: object, location: str) -> None:
    interval = _closed_sequence(value, location)
    if len(interval) != 2:
        raise ValueError(f"{location} is invalid.")
    for bound_index, bound in enumerate(interval):
        _validate_finite_real(bound, f"{location}[{bound_index}]")
    if interval[0] > interval[1]:
        raise ValueError(f"{location} is invalid.")


def _validate_global_region_payload(
    region: Mapping[str, object], location: str, *, validate_decision_copies: bool = False
) -> None:
    matrix_keys = {
        "matrix_id", "matrix_input_sha256", "region_id", "region_bounds_cm1",
        "canonical_parent_id", "selected_candidate_ids", "status", "dimensions",
        "rows", "exclusions", "qc_cells", "input_errors",
    }
    row_keys = {"matrix_id", "spot_id", "voltage_hex", "record_id", "canonical_filepath_id", "row_status"}
    for matrix_index, matrix in enumerate(_closed_sequence(region["voltage_matrices"], f"{location}.voltage_matrices")):
        matrix_data = _closed_object(matrix, f"{location}.voltage_matrices[{matrix_index}]", matrix_keys)
        _require_locked_status(
            matrix_data["status"],
            f"{location}.voltage_matrices[{matrix_index}].status",
            _VOLTAGE_MATRIX_STATUSES,
        )
        _require_sha256(matrix_data["matrix_id"], f"{location}.voltage_matrices[{matrix_index}].matrix_id")
        _require_sha256(matrix_data["matrix_input_sha256"], f"{location}.voltage_matrices[{matrix_index}].matrix_input_sha256", optional=True)
        _require_sha256(matrix_data["canonical_parent_id"], f"{location}.voltage_matrices[{matrix_index}].canonical_parent_id")
        dimensions = _closed_object(matrix_data["dimensions"], f"{location}.voltage_matrices[{matrix_index}].dimensions", {"stored_rows", "max_points", "active_points"})
        if any(type(dimensions[key]) is not int or dimensions[key] < 0 for key in dimensions):
            raise ValueError(f"{location}.voltage_matrices[{matrix_index}].dimensions is invalid.")
        rows = _closed_sequence(matrix_data["rows"], f"{location}.voltage_matrices[{matrix_index}].rows")
        if dimensions["stored_rows"] != len(rows):
            raise ValueError(f"{location}.voltage_matrices[{matrix_index}] row count is inconsistent.")
        for row_index, row in enumerate(rows):
            row_data = _closed_object(row, f"{location}.voltage_matrices[{matrix_index}].rows[{row_index}]", row_keys)
            _require_sha256(row_data["canonical_filepath_id"], f"{location}.voltage_matrices[{matrix_index}].rows[{row_index}].canonical_filepath_id")
            _require_locked_status(
                row_data["row_status"],
                f"{location}.voltage_matrices[{matrix_index}].rows[{row_index}].row_status",
                _VOLTAGE_MATRIX_ROW_STATUSES,
            )
        for name, keys in (
            ("exclusions", {"region_id", "canonical_parent_id", "reference_id", "status", "reason"}),
            ("qc_cells", {"matrix_id", "spot_id", "voltage_hex", "status", "record_ids"}),
            ("input_errors", {"canonical_parent_id", "record_id", "field", "reason"}),
        ):
            for item_index, item in enumerate(_closed_sequence(matrix_data[name], f"{location}.voltage_matrices[{matrix_index}].{name}")):
                item_data = _closed_object(item, f"{location}.voltage_matrices[{matrix_index}].{name}[{item_index}]", keys)
                if name == "exclusions":
                    _require_locked_status(
                        item_data["status"],
                        f"{location}.voltage_matrices[{matrix_index}].{name}[{item_index}].status",
                        _MATRIX_EXCLUSION_STATUSES,
                    )
                elif name == "qc_cells":
                    _require_locked_status(
                        item_data["status"],
                        f"{location}.voltage_matrices[{matrix_index}].{name}[{item_index}].status",
                        _QC_CELL_STATUSES,
                    )
    assessment = _validate_assessment_payload(
        region["global_assessment"], f"{location}.global_assessment"
    )
    if validate_decision_copies:
        _validate_region_decision_copies(region, assessment, location)
    selected_choice_id = assessment["selected_choice_id"]
    final_fits = _closed_sequence(region.get("final_matrix_fits", ()), f"{location}.final_matrix_fits")
    if final_fits:
        selected = next((choice for choice in assessment["choices"] if choice["choice_id"] == selected_choice_id), None)
        if selected is None:
            raise ValueError(f"{location}.final_matrix_fits has no selected assessment choice.")
        if not all(isinstance(item, Mapping) for item in final_fits):
            raise ValueError(f"{location}.final_matrix_fits must contain objects.")
        final_digest = final_fits[0].get("assessment_input_sha256")
        _validate_assessment_payload({
            **assessment,
            "assessment_input_sha256": final_digest,
            "choices": [{**selected, "matrix_fits": final_fits}],
        }, f"{location}.final_matrix_fits")
        matrices_by_id = {matrix["matrix_id"]: matrix for matrix in region["voltage_matrices"]}
        seen_ids = set()
        for fit in final_fits:
            matrix = matrices_by_id.get(fit["matrix_id"])
            if matrix is None or fit["matrix_id"] in seen_ids or fit["matrix_input_sha256"] != matrix["matrix_input_sha256"]:
                raise ValueError(f"{location}.final_matrix_fits has an inconsistent matrix identity.")
            seen_ids.add(fit["matrix_id"])
            expected_rows = [
                [row[key] for key in ("matrix_id", "spot_id", "voltage_hex", "record_id")]
                for row in matrix["rows"] if row["row_status"] in ("included_global", "duplicate_replicate")
            ]
            if fit["objective_row_ids"] != expected_rows:
                raise ValueError(f"{location}.final_matrix_fits has inconsistent objective rows.")
            if fit["fit_status"] == "fit_success" and not fit["used_all_active_native_points"]:
                raise ValueError(f"{location}.final_matrix_fits must use all active native points.")
    slope_keys = {
        "region_id", "matrix_id", "selected_choice_id", "candidate_id", "component_id", "spot_id",
        "status", "method", "voltage_count", "slope", "standard_error", "interval_95",
        "interval_type", "uncertainty_unavailable_reason", "covariance_provenance",
    }
    included_slopes: list[tuple[tuple[object, ...], Mapping[str, object], int]] = []
    for index, slope in enumerate(_closed_sequence(region["spot_slopes"], f"{location}.spot_slopes")):
        slope_data = _closed_object(slope, f"{location}.spot_slopes[{index}]", slope_keys | {"inference"}, slope_keys)
        if slope_data.get("inference") is not None:
            _validated_slope_inference(
                slope_data["inference"],
                slope_data["method"], slope_data["interval_type"],
                slope_data["interval_95"] is not None, slope_data["voltage_count"],
            )
        _require_sha256(slope_data["matrix_id"], f"{location}.spot_slopes[{index}].matrix_id")
        for identity_key in (
            "region_id", "selected_choice_id", "candidate_id", "component_id", "spot_id"
        ):
            _require_nonblank_string(
                slope_data[identity_key], f"{location}.spot_slopes[{index}].{identity_key}"
            )
        if selected_choice_id is not None and slope_data["selected_choice_id"] != selected_choice_id:
            raise ValueError(f"{location}.spot_slopes[{index}].selected_choice_id is inconsistent.")
        covariance_provenance = _closed_object(
            slope_data["covariance_provenance"],
            f"{location}.spot_slopes[{index}].covariance_provenance",
            {"source", "interval_type", "availability", "reason"},
        )
        if slope_data["status"] not in {
            "slope_included", "slope_ineligible_insufficient_voltage",
            "slope_ineligible_candidate_identity", "slope_ci_unavailable",
        }:
            raise ValueError(f"{location}.spot_slopes[{index}].status is invalid.")
        if slope_data["method"] not in {"correlated_gls", "descriptive_ols", "none"}:
            raise ValueError(f"{location}.spot_slopes[{index}].method is invalid.")
        if type(slope_data["voltage_count"]) is not int or slope_data["voltage_count"] < 0:
            raise ValueError(f"{location}.spot_slopes[{index}].voltage_count is invalid.")
        if slope_data["interval_type"] not in {None, "local-linear correlated-covariance 95% interval"}:
            raise ValueError(f"{location}.spot_slopes[{index}].interval_type is invalid.")
        if slope_data["status"] == "slope_included" and (
            selected_choice_id is None
            or slope_data["method"] != "correlated_gls"
            or slope_data["voltage_count"] < 3
            or slope_data["interval_type"] != "local-linear correlated-covariance 95% interval"
        ):
            raise ValueError(f"{location}.spot_slopes[{index}] has invalid included-slope provenance.")
        if slope_data["status"] == "slope_included":
            _validate_finite_real(
                slope_data["slope"], f"{location}.spot_slopes[{index}].slope"
            )
            _validate_finite_real(
                slope_data["standard_error"],
                f"{location}.spot_slopes[{index}].standard_error",
                nonnegative=True,
            )
            _validate_interval_95(
                slope_data["interval_95"], f"{location}.spot_slopes[{index}].interval_95"
            )
            if (
                covariance_provenance["availability"] != "available"
                or covariance_provenance["source"] not in _SLOPE_COVARIANCE_SOURCES
                or covariance_provenance["interval_type"] != slope_data["interval_type"]
                or covariance_provenance["reason"] is not None
            ):
                raise ValueError(
                    f"{location}.spot_slopes[{index}] has invalid covariance provenance."
                )
            if slope_data["uncertainty_unavailable_reason"] is not None:
                raise ValueError(
                    f"{location}.spot_slopes[{index}].uncertainty_unavailable_reason "
                    "must be null for an included slope."
                )
            included_slopes.append((
                tuple(slope_data[key] for key in (
                    "region_id", "matrix_id", "selected_choice_id",
                    "candidate_id", "component_id", "spot_id",
                )),
                covariance_provenance,
                index,
            ))
        else:
            if slope_data["slope"] is not None:
                _validate_finite_real(
                    slope_data["slope"], f"{location}.spot_slopes[{index}].slope"
                )
            if (
                slope_data["standard_error"] is not None
                or slope_data["interval_95"] is not None
                or slope_data["interval_type"] is not None
                or not isinstance(slope_data["uncertainty_unavailable_reason"], str)
                or not slope_data["uncertainty_unavailable_reason"].strip()
                or covariance_provenance["availability"] != "unavailable"
                or covariance_provenance["source"] is not None
                or covariance_provenance["interval_type"] is not None
                or not isinstance(covariance_provenance["reason"], str)
                or not covariance_provenance["reason"].strip()
            ):
                raise ValueError(f"{location}.spot_slopes[{index}] has invalid unavailable provenance.")
    aggregate_keys = {
        "region_id", "candidate_id", "component_id", "status", "method", "valid_spot_count",
        "total_spot_count", "mean_slope", "standard_error", "interval_95", "interval_type",
        "uncertainty_unavailable_reason", "between_spot_sd",
    }
    for index, aggregate in enumerate(_closed_sequence(region["aggregate_slopes"], f"{location}.aggregate_slopes")):
        aggregate_data = _closed_object(aggregate, f"{location}.aggregate_slopes[{index}]", aggregate_keys | {"inference", "aggregation"}, aggregate_keys)
        if aggregate_data.get("inference") is not None:
            _validated_slope_inference(
                aggregate_data["inference"],
                aggregate_data["method"], aggregate_data["interval_type"],
                aggregate_data["interval_95"] is not None, None,
            )
        if aggregate_data["status"] not in {
            "aggregate_slope_available", "aggregate_slope_single_spot",
            "aggregate_slope_ci_unavailable", "aggregate_slope_unavailable_no_valid_spots",
        }:
            raise ValueError(f"{location}.aggregate_slopes[{index}].status is invalid.")
        if aggregate_data["method"] not in {
            "none", "single_spot", "arithmetic_mean_spot_slopes",
            "correlated_gls_spot_slopes", "random_effects_spot_slopes",
            "correlated_gls", "descriptive_ols",
        }:
            raise ValueError(f"{location}.aggregate_slopes[{index}].method is invalid.")
        valid_count = aggregate_data["valid_spot_count"]
        total_count = aggregate_data["total_spot_count"]
        if type(valid_count) is not int or type(total_count) is not int or not 0 <= valid_count <= total_count:
            raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid spot counts.")
        if aggregate_data["status"] == "aggregate_slope_single_spot" and valid_count != 1:
            raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid single-spot count.")
        if aggregate_data["interval_type"] not in {None, "local-linear correlated-covariance 95% interval"}:
            raise ValueError(f"{location}.aggregate_slopes[{index}].interval_type is invalid.")
        for key, nonnegative in (
            ("mean_slope", False),
            ("standard_error", True),
            ("between_spot_sd", True),
        ):
            if aggregate_data[key] is not None:
                _validate_finite_real(
                    aggregate_data[key],
                    f"{location}.aggregate_slopes[{index}].{key}",
                    nonnegative=nonnegative,
                )
        if aggregate_data["interval_95"] is not None:
            _validate_interval_95(
                aggregate_data["interval_95"],
                f"{location}.aggregate_slopes[{index}].interval_95",
            )
        status = aggregate_data["status"]
        reason = aggregate_data["uncertainty_unavailable_reason"]
        if status == "aggregate_slope_unavailable_no_valid_spots":
            if (
                valid_count != 0
                or any(
                    aggregate_data[key] is not None
                    for key in ("mean_slope", "standard_error", "interval_95", "between_spot_sd")
                )
                or reason != "no_valid_spot_slopes"
            ):
                raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid unavailable values.")
        elif status == "aggregate_slope_available":
            if (
                valid_count < 2
                or aggregate_data["mean_slope"] is None
                or aggregate_data["standard_error"] is None
                or aggregate_data["interval_95"] is None
                or aggregate_data["interval_type"] != "local-linear correlated-covariance 95% interval"
            ):
                raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid available values.")
        elif status == "aggregate_slope_single_spot":
            if (
                aggregate_data["mean_slope"] is None
                or aggregate_data["between_spot_sd"] is not None
                or (
                    aggregate_data["standard_error"] is None
                    and reason != "single_spot_uncertainty_unavailable"
                )
            ):
                raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid single-spot values.")
        elif (
            valid_count < 1
            or aggregate_data["mean_slope"] is None
            or aggregate_data["standard_error"] is not None
            or aggregate_data["interval_95"] is not None
            or reason != "correlated_covariance_unavailable"
        ):
            raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid CI-unavailable values.")
    slope_covariance = region["slope_covariance"]
    covariance_order_ids: set[tuple[object, ...]] = set()
    if slope_covariance is not None:
        covariance = _closed_object(slope_covariance, f"{location}.slope_covariance", {"values", "order", "source", "interval_type", "validity"})
        validity = _closed_object(covariance["validity"], f"{location}.slope_covariance.validity", {"status", "reason"})
        order = _closed_sequence(covariance["order"], f"{location}.slope_covariance.order")
        values = _closed_sequence(covariance["values"], f"{location}.slope_covariance.values")
        if validity != {"status": "valid", "reason": None} or len(values) != len(order):
            raise ValueError(f"{location}.slope_covariance is invalid.")
        covariance_source = _require_nonblank_string(
            covariance["source"], f"{location}.slope_covariance.source"
        )
        if covariance_source not in _SLOPE_COVARIANCE_SOURCES:
            raise ValueError(f"{location}.slope_covariance.source is invalid.")
        if covariance["interval_type"] != "local-linear correlated-covariance 95% interval":
            raise ValueError(f"{location}.slope_covariance.interval_type is invalid.")
        for row_index, row in enumerate(values):
            row_values = _closed_sequence(row, f"{location}.slope_covariance.values[{row_index}]")
            if len(row_values) != len(order):
                raise ValueError(f"{location}.slope_covariance.values must be square.")
            for column_index, item in enumerate(row_values):
                _validate_finite_real(
                    item,
                    f"{location}.slope_covariance.values[{row_index}][{column_index}]",
                )
        for index, item in enumerate(order):
            order_data = _closed_object(item, f"{location}.slope_covariance.order[{index}]", {"region_id", "matrix_id", "selected_choice_id", "candidate_id", "component_id", "spot_id"})
            _require_sha256(
                order_data["matrix_id"], f"{location}.slope_covariance.order[{index}].matrix_id"
            )
            for identity_key in (
                "region_id", "selected_choice_id", "candidate_id", "component_id", "spot_id"
            ):
                _require_nonblank_string(
                    order_data[identity_key],
                    f"{location}.slope_covariance.order[{index}].{identity_key}",
                )
            if (
                selected_choice_id is not None
                and order_data["selected_choice_id"] != selected_choice_id
            ):
                raise ValueError(
                    f"{location}.slope_covariance.order[{index}].selected_choice_id is inconsistent."
                )
            identity = tuple(order_data[key] for key in (
                "region_id", "matrix_id", "selected_choice_id",
                "candidate_id", "component_id", "spot_id",
            ))
            if identity in covariance_order_ids:
                raise ValueError(f"{location}.slope_covariance.order contains a duplicate identity.")
            covariance_order_ids.add(identity)
        for identity, provenance, index in included_slopes:
            if identity not in covariance_order_ids:
                raise ValueError(
                    f"{location}.spot_slopes[{index}] is absent from slope_covariance.order."
                )
            if provenance["source"] != covariance_source:
                raise ValueError(
                    f"{location}.spot_slopes[{index}] covariance provenance source is inconsistent."
                )
    elif included_slopes:
        raise ValueError(f"{location}.slope_covariance is required for included spot slopes.")
    _validate_aggregate_provenance(region, location)


def _validate_aggregate_provenance(region: Mapping[str, object], location: str) -> None:
    annotated = [row for row in region["aggregate_slopes"] if row.get("aggregation") is not None]
    if not annotated:
        return
    from .analysis import aggregate_spot_slopes
    from .types import SlopeCovariance, SlopeCovarianceOrderEntry, SpotSlopeResult

    slopes = []
    for row in region["spot_slopes"]:
        values = {item.name: row[item.name] for item in fields(SpotSlopeResult) if item.name in row}
        if values.get("inference") is not None:
            values["inference"] = _validated_slope_inference(
                values["inference"],
                values["method"], values["interval_type"],
                values["interval_95"] is not None, values["voltage_count"],
            )
        slopes.append(SpotSlopeResult(**values))
    covariance_data = region["slope_covariance"]
    covariance = None if covariance_data is None else SlopeCovariance(
        np.asarray(covariance_data["values"], dtype=float),
        tuple(SlopeCovarianceOrderEntry(**row) for row in covariance_data["order"]),
        covariance_data["source"], covariance_data["interval_type"],
    )
    expected = {
        (row.region_id, row.candidate_id, row.component_id): row
        for row in aggregate_spot_slopes(slopes, covariance)
    }
    by_identity = {row.identity: row for row in slopes}
    for row in annotated:
        provenance = AggregateProvenance.from_dict(_plain_json(row["aggregation"]))
        key = (row["region_id"], row["candidate_id"], row["component_id"])
        reference = expected.get(key)
        if reference is None or provenance.to_dict() != reference.aggregation.to_dict():
            raise ValueError(f"{location} aggregate provenance disagrees with its members or covariance basis.")
        if row["status"] != reference.status or row["valid_spot_count"] != reference.valid_spot_count or row["total_spot_count"] != reference.total_spot_count:
            raise ValueError(f"{location} aggregate status or membership count is inconsistent.")
        provenance.validate_result(
            row["mean_slope"], row["standard_error"],
            [by_identity[identity].slope for identity in provenance.ordered_member_ids], row["method"],
        )


def _validate_plot_manifest(value: object, assets: Sequence[object], location: str = "report manifest plot_manifest") -> None:
    by_path = {str(item["path"]): item for item in assets if isinstance(item, Mapping)}
    seen_keys: set[str] = set()
    seen_paths: set[str] = set()
    for index, item in enumerate(_closed_sequence(value, location)):
        data = _closed_object(item, f"{location}[{index}]", {"order", "asset_key", "kind", "path", "byte_size", "sha256"})
        if data["order"] != index or not isinstance(data["asset_key"], str) or data["asset_key"] in seen_keys or data["path"] in seen_paths:
            raise ValueError(f"{location}[{index}] is not uniquely ordered.")
        if data["asset_key"] != f"{data['kind']}:{data['path']}":
            raise ValueError(f"{location}[{index}].asset_key is invalid.")
        asset = by_path.get(str(data["path"]))
        if asset is None or any(data[key] != asset[key] for key in ("kind", "path", "byte_size", "sha256")):
            raise ValueError(f"{location}[{index}] does not match its asset.")
        if data["kind"] == "analysis_report":
            raise ValueError(f"{location}[{index}] is not a plot asset.")
        seen_keys.add(str(data["asset_key"]))
        seen_paths.add(str(data["path"]))


def _validate_report_manifest_v2(
    payload: Mapping[str, object],
    *,
    manifest_dir: Path | None = None,
) -> Mapping[str, object]:
    top_keys = {
        "schema_version",
        "type",
        "generated_at",
        "plan",
        "records",
        "regions",
        "diagnostics",
        "assets",
        "plot_manifest",
        "provenance",
    }
    data = _closed_object(
        payload,
        "report manifest",
        top_keys,
        required=top_keys - {"plot_manifest", "provenance"},
    )
    if data["schema_version"] != REPORT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported report manifest schema_version: "
            f"{data['schema_version']!r}."
        )
    if data["type"] != REPORT_MANIFEST_TYPE:
        raise ValueError(f"Unsupported report manifest type: {data['type']!r}.")
    plan_payload = _closed_object(
        data["plan"],
        "report manifest plan",
        {
            "artifact_type",
            "schema_version",
            "acquisition_profile",
            "candidates",
            "selected_regions",
            "recommendations",
            "final_decisions",
            "preprocessing_provenance",
            "content_sha256",
        },
    )
    plan = archived_analysis_plan_from_dict(plan_payload)
    if not isinstance(plan, ResolvedAnalysisPlan):
        raise ValueError("Report manifest requires a resolved analysis plan.")
    record_keys = {
        "source_id",
        "source_content",
        "datetime",
        "voltage",
        "suffix",
        "spot_folder",
        "spot_letter",
        "metadata",
    }
    source_ids: set[str] = set()
    for index, record in enumerate(_closed_sequence(data["records"], "report manifest records")):
        record_data = _closed_object(record, f"report manifest records[{index}]", record_keys)
        source_ids.add(_require_nonblank_string(
            record_data["source_id"], f"report manifest records[{index}].source_id"
        ))
    region_keys = {
        "region",
        "recommendation",
        "final_decision",
        "fits",
        "summaries",
        "voltage_matrices",
        "global_assessment",
        "spot_slopes",
        "slope_covariance",
        "aggregate_slopes",
        "final_matrix_fits",
    }
    region_required_keys = region_keys - {
        "voltage_matrices", "global_assessment", "spot_slopes",
        "slope_covariance", "aggregate_slopes", "final_matrix_fits",
    }
    fit_keys = {
        "source_id",
        "region_id",
        "region_bounds_cm1",
        "model_family",
        "components",
        "parameter_order",
        "success",
        "error",
        "voltage",
        "voltage_label",
        "is_voltage_applied",
        "spot_folder",
        "spot_letter",
        "metal_group",
        "compound",
        "metrics",
        "background_method",
        "baseline_provenance",
        "likelihood",
        "fit_strategy",
        "global_fit_id",
        "global_shared_parameters",
        "numeric_evidence",
    }
    fit_required_keys = fit_keys - {
        "fit_strategy",
        "global_fit_id",
        "global_shared_parameters",
    }
    component_keys = {
        "component_id",
        "candidate_id",
        "height",
        "center_cm1",
        "sigma_cm1",
        "eta",
        "asymmetry",
        "fwhm_cm1",
        "standard_errors",
    }
    selected_regions = {item.region_id: _plain_json(item) for item in plan.selected_regions}
    final_decisions = {item.region_id: _plain_json(item) for item in plan.final_decisions}
    recommendations = {item.region_id: _plain_json(item) for item in plan.recommendations}
    seen_region_ids: set[str] = set()
    for region_index, region in enumerate(
        _closed_sequence(data["regions"], "report manifest regions")
    ):
        region_data = _closed_object(
            region,
            f"report manifest regions[{region_index}]",
            region_keys,
            region_required_keys,
        )
        location = f"report manifest regions[{region_index}]"
        selected_region = _closed_object(
            region_data["region"], f"{location}.region",
            {"region_id", "bounds_cm1", "candidate_ids", "selection_origin", "rationale"},
        )
        region_id = _require_nonblank_string(selected_region["region_id"], f"{location}.region.region_id")
        if region_id not in selected_regions or region_id in seen_region_ids:
            raise ValueError(f"{location} must identify a unique selected region from the plan.")
        if _plain_json(selected_region) != selected_regions[region_id]:
            raise ValueError(f"{location}.region is inconsistent with the plan selected region.")
        seen_region_ids.add(region_id)
        recommendation = region_data["recommendation"]
        if not isinstance(recommendation, Mapping) or recommendation.get("region_id") != region_id:
            raise ValueError(f"{location}.recommendation does not identify its selected region.")
        for fit_index, fit in enumerate(
            _closed_sequence(
                region_data["fits"],
                f"report manifest regions[{region_index}].fits",
            )
        ):
            fit_data = _closed_object(
                fit,
                f"report manifest regions[{region_index}].fits[{fit_index}]",
                fit_keys,
                fit_required_keys,
            )
            fit_location = f"{location}.fits[{fit_index}]"
            source_id = _require_nonblank_string(fit_data["source_id"], f"{fit_location}.source_id")
            if source_id not in source_ids:
                raise ValueError(f"{fit_location}.source_id is not registered in report records.")
            if (
                fit_data["region_id"] != region_id
                or _plain_json(fit_data["region_bounds_cm1"]) != selected_regions[region_id]["bounds_cm1"]
            ):
                raise ValueError(f"{fit_location} is inconsistent with its selected region.")
            if fit_data["model_family"] != final_decisions[region_id]["choice"]["family"]:
                raise ValueError(f"{fit_location}.model_family is inconsistent with the plan final decision.")
            if type(fit_data["success"]) is not bool:
                raise ValueError(
                    f"report manifest regions[{region_index}].fits[{fit_index}].success is invalid."
                )
            if fit_data["success"] and fit_data["error"] is not None:
                raise ValueError(
                    f"report manifest regions[{region_index}].fits[{fit_index}] has an invalid success/error pair."
                )
            if (
                not fit_data["success"]
                and (
                    not isinstance(fit_data["error"], str)
                    or not fit_data["error"].strip()
                )
            ):
                raise ValueError(
                    f"report manifest regions[{region_index}].fits[{fit_index}] has an invalid success/error pair."
                )
            for component_index, component in enumerate(
                _closed_sequence(
                    fit_data["components"],
                    f"report manifest regions[{region_index}].fits[{fit_index}].components",
                )
            ):
                _closed_object(
                    component,
                    "report manifest "
                    f"regions[{region_index}].fits[{fit_index}].components[{component_index}]",
                    component_keys,
                )
        additive = {
            "voltage_matrices", "global_assessment", "spot_slopes",
            "slope_covariance", "aggregate_slopes",
        }
        if additive.intersection(region_data) and not additive.issubset(region_data):
            raise ValueError(
                f"report manifest regions[{region_index}] has an incomplete global analysis payload."
            )
        if additive.issubset(region_data):
            _validate_global_region_payload(
                region_data,
                f"report manifest regions[{region_index}]",
                validate_decision_copies=True,
            )
        if _plain_json(region_data["final_decision"]) != final_decisions[region_id]:
            raise ValueError(f"{location}.final_decision is inconsistent with the plan.")
        parsed_recommendation = _recommendation_from_dict(recommendation)
        if _plain_json(parsed_recommendation) != recommendations[region_id]:
            raise ValueError(f"{location}.recommendation is inconsistent with the plan.")
        if "global_assessment" in region_data:
            choice = final_decisions[region_id]["choice"]
            expected_assessment = _assessment_payload(
                parsed_recommendation, ModelChoice(choice["family"], choice["component_count"])
            )
            if _plain_json(region_data["global_assessment"]) != expected_assessment:
                raise ValueError(f"{location}.global_assessment is inconsistent with the plan.")
    if tuple(region["region"]["region_id"] for region in data["regions"]) != tuple(selected_regions):
        raise ValueError("Report manifest regions must cover every plan selected region exactly once in plan order.")
    asset_keys = {"kind", "path", "byte_size", "sha256"}
    seen_asset_paths: set[str] = set()
    for index, asset in enumerate(_closed_sequence(data["assets"], "report manifest assets")):
        asset_data = _closed_object(
            asset,
            f"report manifest assets[{index}]",
            asset_keys,
        )
        path_value = asset_data["path"]
        if not isinstance(path_value, str):
            raise ValueError(f"report manifest assets[{index}].path is unsafe.")
        if path_value in seen_asset_paths:
            raise ValueError(f"report manifest assets[{index}] is a duplicate descriptor.")
        seen_asset_paths.add(path_value)
        relative = PurePosixPath(path_value)
        if (
            not path_value
            or "\\" in path_value
            or path_value.endswith("/")
            or relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative.as_posix() != path_value
        ):
            raise ValueError(f"report manifest assets[{index}].path is unsafe.")
        byte_size = asset_data["byte_size"]
        if type(byte_size) is not int or byte_size < 0:
            raise ValueError(f"report manifest assets[{index}].byte_size is invalid.")
        digest = asset_data["sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"report manifest assets[{index}].sha256 is invalid.")
        if manifest_dir is not None:
            asset_path = manifest_dir.joinpath(*relative.parts)
            if not asset_path.is_file():
                raise ValueError(
                    f"report manifest assets[{index}].path must name a file."
                )
            payload_bytes = asset_path.read_bytes()
            if len(payload_bytes) != byte_size:
                raise ValueError(
                    f"report manifest assets[{index}].byte_size does not match its file."
                )
            if hashlib.sha256(payload_bytes).hexdigest() != digest:
                raise ValueError(
                    f"report manifest assets[{index}].sha256 does not match its file."
                )
    if "plot_manifest" in data:
        _validate_plot_manifest(data["plot_manifest"], data["assets"])
    if "provenance" in data:
        validate_report_provenance(data)
    _validate_finite_json(data, "report manifest")
    return data


def load_report_manifest(source: str | Path | Mapping[str, object]) -> ReportManifestView:
    """Read immutable v2 evidence or expose a schema-less v1 artifact as legacy data."""

    manifest_dir: Path | None = None
    if isinstance(source, Mapping):
        payload: object = dict(source)
    else:
        path = Path(source)
        manifest_dir = path.parent

        def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in items:
                if key in result:
                    raise ValueError(f"Report manifest contains duplicate key: {key!r}.")
                result[key] = value
            return result

        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Report manifest contains non-finite number: {value}.")
            ),
        )
    if not isinstance(payload, Mapping):
        raise ValueError("Report manifest must contain a JSON object.")
    if "schema_version" not in payload:
        return LegacyReportManifestView(payload)
    if payload["schema_version"] != REPORT_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported report manifest schema_version: "
            f"{payload['schema_version']!r}."
        )
    return ReportManifestView(
        _validate_report_manifest_v2(payload, manifest_dir=manifest_dir)
    )


def _cancelled(cancel_check) -> None:
    if cancel_check is not None and cancel_check():
        raise RuntimeError("Report publication cancelled.")


def _asset_name(source: Path, used: set[str]) -> str:
    name = _safe_name(source.name)
    candidate = name
    index = 2
    while candidate.casefold() in used:
        candidate = f"{Path(name).stem}-{index}{Path(name).suffix}"
        index += 1
    used.add(candidate.casefold())
    return candidate


def _staged_fit_payload(fit: object) -> dict[str, object]:
    metric_values = {
        "rmse": fit.rmse,
        "r2_like": fit.r2_like,
        "reduced_chi2": fit.reduced_chi2,
        "neg2_log_likelihood": fit.neg2_log_likelihood,
        "aic": fit.aic,
        "aicc": fit.aicc,
        "bic": fit.bic,
        "background_score": fit.background_score,
    }
    metrics = {name: _numeric_evidence(value) for name, value in metric_values.items()}
    raw_components = _plain_json(fit.components)
    components_finite = _all_finite_numbers(fit.components)
    components = raw_components
    return {
        "source_id": _source_id(str(fit.filepath)),
        "region_id": fit.region_id,
        "region_bounds_cm1": _plain_json(fit.region_bounds_cm1),
        "model_family": fit.model_family,
        "components": components,
        "parameter_order": _plain_json(fit.parameter_order),
        "success": fit.success,
        "error": fit.error,
        "voltage": fit.voltage,
        "voltage_label": fit.voltage_label,
        "is_voltage_applied": fit.is_voltage_applied,
        "spot_folder": fit.spot_folder,
        "spot_letter": fit.spot_letter,
        "metal_group": fit.metal_group,
        "compound": fit.compound,
        "metrics": metrics,
        "background_method": fit.background_method,
        "baseline_provenance": _plain_json(fit.baseline_provenance),
        "likelihood": _plain_json(fit.likelihood),
        "fit_strategy": fit.fit_strategy,
        "global_fit_id": fit.global_fit_id,
        "global_shared_parameters": _plain_json(fit.global_shared_parameters),
        "numeric_evidence": {
            "availability": "available"
            if components_finite and all(item["availability"] == "available" for item in metrics.values())
            else "partial",
            "reason": None
            if components_finite and all(item["availability"] == "available" for item in metrics.values())
            else "One or more fitted numeric values were unavailable or non-finite.",
            "component_parameters_finite": components_finite,
            "covariance": _numeric_array_evidence(fit.covariance, "Covariance was not produced by the fit."),
            "x_roi": _numeric_array_evidence(fit.x_roi, "ROI coordinates were not retained by the fit."),
            "y_roi": _numeric_array_evidence(fit.y_roi, "ROI observations were not retained by the fit."),
            "fitted_y": _numeric_array_evidence(fit.fitted_y, "Fitted vector was not retained by the fit."),
            "x_corrected": _numeric_array_evidence(fit.x_corrected, "Corrected coordinates were not retained by the fit."),
            "y_corrected": _numeric_array_evidence(fit.y_corrected, "Corrected observations were not retained by the fit."),
            "sigma": _numeric_array_evidence(fit.sigma, "Fit sigma was not retained by the fit."),
            "fit_mask": _numeric_array_evidence(fit.fit_mask, "Fit mask was not retained by the fit."),
            "baseline": _numeric_array_evidence(fit.baseline, "Baseline vector was not retained by the fit."),
        },
    }


def staged_fit_payload(fit: object) -> dict[str, object]:
    """Public no-fit projection used by frozen session publication adapters."""
    return _staged_fit_payload(fit)


def render_frozen_cn_report(
    result: AnalysisResult | None, plan: FrozenBatchPlan
) -> str:
    """Project retained CN fits with the same fit/residual renderer as Panel."""
    from base64 import b64encode
    from html import escape
    from io import BytesIO

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from .plotting import (
        _result_intensity_units,
        build_representative_fit_residual_figure,
        headless_figures,
    )

    rows = [
        (record.source_path, band.status, band.reason)
        for record in plan.records
        for band in record.bands
        if band.band == "CN"
    ]
    sections = [
        '<section class="p0-cn"><style>'
        '.p0-cn{max-width:1100px;margin:16px auto;padding:16px;color:#173034;'
        'background:#FBFAF6;font-family:system-ui,sans-serif}'
        '.p0-cn article{margin:16px 0;padding:16px;border:1px solid #C8D0C8}'
        '.p0-cn table{border-collapse:collapse;width:100%}'
        '.p0-cn th,.p0-cn td{padding:8px;border:1px solid #C8D0C8;text-align:left}'
        '.p0-cn pre,.p0-cn code,.p0-cn td{white-space:pre-wrap;overflow-wrap:anywhere}'
        '.p0-cn img{display:block;width:100%;height:auto}'
        '</style><h2>Staged CN diagnostics</h2>'
        '<p>Existing staged preprocessing and native fit coordinates are retained. '
        'Raw arrays and complete numerical evidence are in results.json. '
        'Unconfirmed metadata remain unconfirmed; these empirical fits do not '
        'establish chemical assignments, calibrated confidence or Stark slopes.</p>'
        '<table><thead><tr><th>Source</th><th>Computation state</th><th>Reason</th>'
        '</tr></thead><tbody>',
        *(
            f"<tr><td>{escape(path)}</td><td>{escape(status)}</td>"
            f"<td>{escape(reason or '')}</td></tr>"
            for path, status, reason in rows
        ),
        "</tbody></table>",
    ]
    if result is not None:
        records = {record.filepath: record for record in result.records}
        for region in result.region_results:
            for fit in region.fits:
                with MATPLOTLIB_LOCK, headless_figures():
                    figure = build_representative_fit_residual_figure(
                        region, fit, intensity_units=_result_intensity_units(result)
                    )
                    try:
                        stream = BytesIO()
                        FigureCanvasAgg(figure).print_png(stream)
                        encoded = b64encode(stream.getvalue()).decode("ascii")
                    finally:
                        plt.close(figure)
                        figure.clear()
                metrics = {
                    name: _numeric_evidence(value)["value"]
                    for name, value in (
                        ("AICc", fit.aicc), ("BIC", fit.bic), ("RMSE", fit.rmse)
                    )
                }
                metadata = json.dumps(
                    _plain_json(records[fit.filepath].metadata),
                    indent=2, ensure_ascii=False, allow_nan=False,
                )
                sections.extend((
                    f"<article><h3>{escape(Path(fit.filepath).name)}</h3>"
                    f"<p><code>{escape(fit.filepath)}</code></p>"
                    f"<p>Model: {escape(fit.model_family)} / {len(fit.components)} "
                    f"components; fit success: {fit.success}</p>",
                    "<dl>" + "".join(
                        f"<dt>{name}</dt><dd>{'unavailable' if value is None else value}</dd>"
                        for name, value in metrics.items()
                    ) + "</dl>",
                    f'<div class="figure"><img alt="Retained CN observed fit components and residual" '
                    f'src="data:image/png;base64,{encoded}"></div>',
                    "<details><summary>Metadata and field provenance</summary>"
                    f"<pre>{escape(metadata)}</pre></details></article>",
                ))
    sections.append("</section>")
    return "\n".join(sections)


def _numeric_evidence(value: object) -> dict[str, object]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
        return {"value": value, "availability": "available", "reason": None}
    return {
        "value": None,
        "availability": "unavailable",
        "reason": "Metric was not produced by the fit." if value is None else "Metric was non-finite.",
    }


def _all_finite_numbers(value: object) -> bool:
    if is_dataclass(value):
        return all(_all_finite_numbers(getattr(value, item.name)) for item in fields(value))
    if isinstance(value, Mapping):
        return all(_all_finite_numbers(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite_numbers(item) for item in value)
    return not isinstance(value, (float, np.floating)) or bool(np.isfinite(value))


def _numeric_array_evidence(value: object, missing_reason: str) -> dict[str, object]:
    """Serialize retained fit arrays without emitting invalid JSON numeric values."""
    if value is None:
        return {"value": None, "availability": "unavailable", "reason": missing_reason}
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        return {
            "value": None,
            "availability": "unavailable",
            "reason": "Fit evidence contained non-finite values.",
        }
    return {
        "value": _plain_json(array),
        "availability": "available",
        "reason": None,
    }


def _source_content_evidence(filepath: str) -> dict[str, object]:
    try:
        payload = Path(filepath).read_bytes()
    except OSError:
        return {
            "sha256": None,
            "availability": "unavailable",
            "reason": "Source content was unavailable at report publication time.",
        }
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "availability": "available",
        "reason": None,
    }


def _source_id(filepath: str) -> str:
    """Stable opaque source identity that does not disclose an acquisition path."""
    return hashlib.sha256(filepath.encode("utf-8")).hexdigest()


def _runtime_provenance() -> dict[str, object]:
    import platform
    import scipy

    source_hashes: dict[str, str] = {}
    source_root = Path(__file__).resolve().parent
    for name in ("analysis.py", "fitters.py", "pipeline.py", "reporting.py"):
        source_hashes[name] = hashlib.sha256(
            (source_root / name).read_bytes()
        ).hexdigest()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "source_sha256": source_hashes,
    }


def _redact_absolute_paths(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _redact_absolute_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_absolute_paths(item) for item in value]
    if isinstance(value, str):
        value = _redact_paths(value)
    return value


def _canonical_report_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def _report_json_block(value: object) -> list[str]:
    return ["```json", _canonical_report_json(value), "```"]


def _markdown_text(value: object) -> str:
    """Escape manifest-supplied text used outside JSON code blocks."""
    if value is None:
        return "null"
    text = str(value)
    return (
        text.replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("*", "\\*")
        .replace("_", "\\_")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("<", "\\<")
        .replace(">", "\\>")
    )


def _report_mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _public_execution_provenance(value: object) -> dict[str, object]:
    """Project execution evidence without record identifiers or arbitrary notes."""
    provenance = _report_mapping(value)
    execution = _report_mapping(provenance.get("discovery_execution"))
    primary_records = execution.get("primary_records")
    records: list[dict[str, object]] = []
    if isinstance(primary_records, Sequence) and not isinstance(
        primary_records, (str, bytes, bytearray)
    ):
        for primary in primary_records:
            item = _report_mapping(primary)
            records.append(
                {
                    "input_stage": item.get("input_stage"),
                    "despike": item.get("despike"),
                    "normalization": item.get("normalization"),
                    "baseline": item.get("baseline"),
                    "noise": item.get("noise"),
                    "smoothing": item.get("smoothing"),
                }
            )
    return {
        "schema": execution.get("schema"),
        "primary_record_count": len(records),
        "primary_records": records,
    }


def _public_candidate_rows(value: object) -> list[dict[str, object]]:
    candidates = _report_mapping(value).get("candidates")
    if not isinstance(candidates, Sequence) or isinstance(
        candidates, (str, bytes, bytearray)
    ):
        return []
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        item = _report_mapping(candidate)
        rows.append(
            {
                "candidate_id": item.get("candidate_id"),
                "center_cm1": item.get("center_cm1"),
                "prominence": item.get("prominence"),
                "width_cm1": item.get("width_cm1"),
                "support_record_count": item.get("support_record_count"),
                "total_record_count": item.get("total_record_count"),
                "support_fraction": item.get("support_fraction"),
                "flags": item.get("flags"),
            }
        )
    return sorted(rows, key=lambda item: str(item["candidate_id"]))


def _public_fit_payload(value: object) -> dict[str, object]:
    """Project fit evidence without source paths or collection-specific identifiers."""
    fit = _report_mapping(value)
    return {
        "region_id": fit.get("region_id"),
        "region_bounds_cm1": fit.get("region_bounds_cm1"),
        "model_family": fit.get("model_family"),
        "success": fit.get("success"),
        "error": fit.get("error"),
        "voltage_label": fit.get("voltage_label"),
        "voltage": fit.get("voltage"),
        "is_voltage_applied": fit.get("is_voltage_applied"),
        "metrics": fit.get("metrics"),
        "background_method": fit.get("background_method"),
        "baseline_provenance": fit.get("baseline_provenance"),
        "likelihood": fit.get("likelihood"),
        "parameter_order": fit.get("parameter_order"),
        "components": fit.get("components"),
    }


def _render_analysis_report(manifest: Mapping[str, object]) -> str:
    """Render a deterministic, privacy-bounded Markdown projection of a v2 manifest."""
    plan = _report_mapping(manifest.get("plan"))
    profile = _report_mapping(plan.get("acquisition_profile"))
    discovery = _report_mapping(profile.get("discovery"))
    region_search = _report_mapping(profile.get("region_search"))
    candidates = _report_mapping(plan.get("candidates"))
    preprocessed = _report_mapping(plan.get("preprocessing_provenance"))
    selected_regions = plan.get("selected_regions")
    recommendations = plan.get("recommendations")
    final_decisions = plan.get("final_decisions")
    manifest_regions = manifest.get("regions")
    assets = manifest.get("assets")

    selected = (
        list(selected_regions)
        if isinstance(selected_regions, Sequence)
        and not isinstance(selected_regions, (str, bytes, bytearray))
        else []
    )
    recommendation_by_region = {
        str(_report_mapping(item).get("region_id")): item
        for item in (recommendations or [])
        if isinstance(item, Mapping)
    }
    decision_by_region = {
        str(_report_mapping(item).get("region_id")): item
        for item in (final_decisions or [])
        if isinstance(item, Mapping)
    }
    requested_preprocessing = {
        key: preprocessed.get(key)
        for key in (
            "profile_id",
            "profile_sha256",
            "profile_source_kind",
            "profile_base_id",
            "normalization",
            "despike",
            "endpoint_leveling",
            "processing_order",
            "fitting",
        )
        if key in preprocessed
    }
    candidate_protocol = {
        "search_range_cm1": candidates.get("search_range_cm1"),
        "minimum_prominence_noise_ratio": discovery.get(
            "minimum_prominence_noise_ratio"
        ),
        "minimum_width_cm1": discovery.get("minimum_width_cm1"),
        "maximum_width_cm1": discovery.get("maximum_width_cm1"),
        "minimum_separation_cm1": discovery.get("minimum_separation_cm1"),
        "aggregation_tolerance_cm1": discovery.get("aggregation_tolerance_cm1"),
        "minimum_support_fraction": discovery.get("minimum_support_fraction"),
        "minimum_support_records": discovery.get("minimum_support_records"),
        "maximum_candidates": discovery.get("maximum_candidates"),
        "smoothing_window_cm1": discovery.get("smoothing_window_cm1"),
        "warnings": candidates.get("warnings"),
    }
    noise_formula = {
        "noise_sigma": "max(1.4826 * median(abs(diff(corrected_search) - median(diff(corrected_search)))) / sqrt(2.0), numpy.finfo(numpy.float64).eps)",
        "numerical_prominence_floor": "sqrt(numpy.finfo(numpy.float64).eps) * max(1.0, max(abs(raw_search)), max(abs(baseline_search)))",
        "prominence_threshold": "max(minimum_prominence_noise_ratio * noise_sigma, numerical_prominence_floor)",
    }

    endpoint = _report_mapping(preprocessed.get("endpoint_leveling"))
    if endpoint.get("enabled") is True:
        leveling_step = "3. Level the full-range endpoints after despiking and before normalization."
    elif endpoint.get("enabled") is False:
        leveling_step = "3. Endpoint leveling is disabled."
    else:
        leveling_step = "3. Endpoint leveling was not recorded in this legacy plan."
    normalization = preprocessed.get("normalization")
    normalization_step = (
        "4. Preserve native intensity; normalization is disabled."
        if normalization == "none"
        else "4. Apply the requested full-range normalization after the preceding steps."
        if normalization is not None
        else "4. The requested normalization was not recorded."
    )
    lines = [
        "# SERS/Raman analysis methodology report",
        "",
        "`summary_manifest.json` is the authoritative machine-readable record for this analysis.",
        "",
        "## Analysis identity",
        "",
        * _report_json_block({
            "plan_content_sha256": plan.get("content_sha256"),
            "acquisition_profile_schema_version": profile.get("schema_version"),
            "acquisition_profile_id": profile.get("profile_id"),
            "record_count": len(manifest.get("records", [])),
            "region_count": len(manifest.get("regions", [])),
        }),
        "",
        "## Acquisition and preprocessing",
        "",
        "### Region search",
        *_report_json_block(region_search),
        "",
        "### Discovery baseline provider, method, and parameters",
        *_report_json_block(discovery.get("baseline")),
        "",
        "### Challenger protocol",
        *_report_json_block(discovery.get("challengers")),
        "",
        "### Preprocessing order",
        "",
        "1. Sort the full spectrum.",
        "2. Despike the sorted spectrum when enabled, retaining its audit.",
        leveling_step,
        normalization_step,
        "5. Estimate the discovery baseline on the context range and correct the search trace.",
        "6. Estimate noise on the corrected trace, smooth only for detection, then apply the peak threshold.",
        "",
        "### Requested normalization, despike audit, and fitting provenance",
        *_report_json_block(requested_preprocessing),
        "",
        "### Executed primary-record preprocessing evidence",
        *_report_json_block(_public_execution_provenance(preprocessed)),
        "",
        "### Noise estimator and peak threshold",
        *_report_json_block(noise_formula),
        "",
        "### Smoothing, candidate support, and flags",
        *_report_json_block(candidate_protocol),
        "",
        "### Candidate table",
        *_report_json_block(_public_candidate_rows(candidates)),
        "",
        "## Region selection and model decisions",
        "",
    ]
    if not selected:
        lines.append("No regions were selected.")
    for selected_region in selected:
        region = _report_mapping(selected_region)
        region_id = str(region.get("region_id"))
        lines.extend(
            [
                f"### Region `{_markdown_text(region_id)}`",
                *_report_json_block(
                    {
                        "region": region,
                        "recommendation": recommendation_by_region.get(region_id),
                        "final_decision": decision_by_region.get(region_id),
                    }
                ),
                "",
            ]
        )

    lines.extend(["## Fit results", ""])
    display_regions = sorted(
        (item for item in (manifest_regions or []) if isinstance(item, Mapping)),
        key=lambda item: str(_report_mapping(item.get("region")).get("region_id")),
    )
    if not display_regions:
        lines.append("No fit results were produced.")
    for region_result in display_regions:
        region = _report_mapping(region_result.get("region"))
        region_id = str(region.get("region_id"))
        fits = region_result.get("fits")
        display_fits = sorted(
            (item for item in (fits or []) if isinstance(item, Mapping)),
            key=lambda item: _canonical_report_json(_public_fit_payload(item)),
        )
        lines.extend([f"### Region `{_markdown_text(region_id)}`", ""])
        if display_fits:
            for fit in display_fits:
                lines.extend(_report_json_block(_public_fit_payload(fit)))
                lines.append("")
        else:
            lines.append("No fits were produced for this region.")
            lines.append("")
        lines.extend(["#### Region summaries", *_report_json_block(region_result.get("summaries")), ""])

    lines.extend(["## Managed figures", ""])
    figures = sorted(
        (
            _report_mapping(asset)
            for asset in (assets or [])
            if isinstance(asset, Mapping)
            and _report_mapping(asset).get("kind") != "analysis_report"
        ),
        key=lambda item: (str(item.get("kind")), str(item.get("path"))),
    )
    if figures:
        for figure in figures:
            kind = _markdown_text(figure.get("kind"))
            path = str(figure.get("path"))
            lines.append(
                f"- [{kind}]({path}) - {figure.get('byte_size')} bytes; SHA-256 `{figure.get('sha256')}`"
            )
    else:
        lines.append("No managed figures were produced.")

    lines.extend(
        [
            "",
            "## Provenance limits",
            "",
            "Raw spectra, absolute source paths, output paths, unstructured diagnostics, timestamps, and UI scenario state are not reproduced here. They remain in the machine manifest or source system as appropriate.",
            "",
            "This static report cannot rerun analysis. To recover a published report, validate the managed asset byte size and SHA-256 against `summary_manifest.json` before using the corresponding source-system evidence.",
            "",
        ]
    )
    report = "\n".join(lines)
    return report


def _promote_staged_report(stage: Path, output: Path, cancel_check=None) -> None:
    for attempt in range(6):
        _cancelled(cancel_check)
        if os.path.lexists(output):
            raise FileExistsError(f"Report output appeared before promotion: {output}.")
        try:
            os.replace(stage, output)
            return
        except OSError as error:
            if (os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33}
                    or attempt == 5):
                raise
            _cancelled(cancel_check)
            time.sleep(0.05 * 2 ** attempt)


def write_report_manifest(
    completed_result: AnalysisResult,
    output_dir: str | Path,
    *,
    assets: Mapping[str, Sequence[str | Path]] | None = None,
    generated_at: str | None = None,
    cancel_check=None,
    provenance_graph: ProvenanceGraph | Callable[[Mapping[str, object]], ProvenanceGraph] | None = None,
) -> dict[str, object]:
    """Atomically publish a staged v2 report manifest and its managed assets."""

    if completed_result.plan is None or completed_result.draft is not None:
        raise ValueError("Report v2 requires a resolved staged analysis result.")
    output = Path(output_dir).resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(8)
    stage = output.parent / f".{output.name}.staging-{token}"
    backup = output.parent / f".{output.name}.recovery-backup-{token}"
    promoted = False
    backed_up = False
    try:
        _cancelled(cancel_check)
        stage.mkdir()
        asset_payloads: list[dict[str, object]] = []
        for kind in sorted(assets or {}):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(kind)):
                raise ValueError(f"Invalid report asset kind: {kind!r}.")
            destination_dir = stage / "assets" / str(kind)
            destination_dir.mkdir(parents=True, exist_ok=True)
            used: set[str] = set()
            for source_value in assets[kind]:
                _cancelled(cancel_check)
                source = Path(source_value)
                if not source.is_file():
                    raise ValueError(f"Report asset does not exist: {source.name!r}.")
                name = _asset_name(source, used)
                destination = destination_dir / name
                shutil.copyfile(source, destination)
                payload = destination.read_bytes()
                asset_payloads.append(
                    {
                        "kind": str(kind),
                        "path": destination.relative_to(stage).as_posix(),
                        "byte_size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
        _cancelled(cancel_check)
        records = [
            {
                "source_id": _source_id(str(record.filepath)),
                "source_content": _source_content_evidence(str(record.filepath)),
                "datetime": _plain_json(record.datetime),
                "voltage": record.voltage,
                "suffix": record.suffix,
                "spot_folder": record.spot_folder,
                "spot_letter": record.spot_letter,
                "metadata": _plain_json(record.metadata),
            }
            for record in completed_result.records
        ]
        regions = [
            {
                "region": _plain_json(item.region),
                "recommendation": _plain_json(item.recommendation),
                "final_decision": _plain_json(item.final_decision),
                "fits": [_staged_fit_payload(fit) for fit in item.fits],
                "summaries": _plain_json(item.summaries),
                "voltage_matrices": [_matrix_payload(matrix) for matrix in item.voltage_matrices],
                "global_assessment": _assessment_payload(item.recommendation, item.final_decision.choice),
                "final_matrix_fits": [_matrix_fit_payload(provenance) for provenance in item.final_fit_provenance],
                "spot_slopes": [
                    _spot_slope_payload(slope, item.slope_covariance)
                    for slope in item.spot_slopes
                ],
                "slope_covariance": _slope_covariance_payload(item.slope_covariance),
                "aggregate_slopes": [_plain_json(slope) for slope in item.aggregate_slopes],
            }
            for item in completed_result.region_results
        ]
        diagnostics = _redact_absolute_paths(
            _plain_json(completed_result.diagnostics)
        )
        if not isinstance(diagnostics, dict):
            diagnostics = {"analysis": diagnostics}
        diagnostics["runtime_provenance"] = _runtime_provenance()
        manifest: dict[str, object] = {
            "schema_version": REPORT_MANIFEST_SCHEMA_VERSION,
            "type": REPORT_MANIFEST_TYPE,
            "generated_at": generated_at
            or datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "plan": _compatible_plan_payload(completed_result.plan),
            "records": records,
            "regions": regions,
            "diagnostics": diagnostics,
            "assets": sorted(
                asset_payloads,
                key=lambda item: (str(item["kind"]), str(item["path"])),
            ),
            "plot_manifest": [],
        }
        report_payload = _render_analysis_report(manifest).encode("utf-8")
        report_path = stage / "analysis_report.md"
        report_path.write_bytes(report_payload)
        asset_payloads.append(
            {
                "kind": "analysis_report",
                "path": "analysis_report.md",
                "byte_size": len(report_payload),
                "sha256": hashlib.sha256(report_payload).hexdigest(),
            }
        )
        manifest["assets"] = sorted(
            asset_payloads,
            key=lambda item: (str(item["kind"]), str(item["path"])),
        )
        manifest["plot_manifest"] = [
            {
                "order": index,
                "asset_key": f"{asset['kind']}:{asset['path']}",
                "kind": asset["kind"],
                "path": asset["path"],
                "byte_size": asset["byte_size"],
                "sha256": asset["sha256"],
            }
            for index, asset in enumerate(
                item for item in asset_payloads
                if item["kind"] != "analysis_report"
            )
        ]
        if provenance_graph is not None:
            graph = provenance_graph(_readonly_json(manifest)) if callable(provenance_graph) else provenance_graph
            if not isinstance(graph, ProvenanceGraph):
                raise ValueError("Report provenance builder must return a ProvenanceGraph.")
            manifest["provenance"] = report_provenance_attachment(graph, manifest)
        _validate_report_manifest_v2(manifest, manifest_dir=stage)
        (stage / _REPORT_MANIFEST_FILENAME).write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        _cancelled(cancel_check)
        if output.exists():
            try:
                os.replace(output, backup)
            except OSError as exc:
                raise ReportPublicationError(
                    "Report promotion failed before the prior output was moved."
                ) from exc
            backed_up = True
        try:
            _promote_staged_report(stage, output, cancel_check)
        except (OSError, RuntimeError) as promotion_error:
            if backed_up:
                try:
                    if os.path.lexists(output):
                        raise FileExistsError(f"Report output appeared before rollback: {output}.")
                    os.replace(backup, output)
                except OSError as rollback_error:
                    raise ReportPublicationError(
                        "Report promotion and rollback failed; "
                        f"recoverable backup preserved at {backup}.",
                        recovery_backup=backup,
                    ) from rollback_error
                backed_up = False
                if not isinstance(promotion_error, OSError):
                    raise
                raise ReportPublicationError(
                    "Report promotion failed; the exact prior output was restored."
                ) from promotion_error
            if not isinstance(promotion_error, OSError):
                raise
            raise ReportPublicationError(
                "Report promotion failed before any output was published."
            ) from promotion_error
        promoted = True
        if backed_up:
            try:
                shutil.rmtree(backup)
            except OSError as cleanup_error:
                logging.getLogger(__name__).warning(
                    "Report saved successfully to %s; some previous-output backup "
                    "files could not be removed from %s: %s",
                    output,
                    backup,
                    cleanup_error,
                )
            else:
                backed_up = False
        return manifest
    finally:
        if not promoted and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def all_data_summary_to_png(
    completed_result: AnalysisResult,
    output_dir: str | Path,
    *,
    group: str = "all",
    generated_at: str | None = None,
    cancel_check=None,
) -> dict[str, object]:
    """Render generic staged figures and atomically publish an explicit v2 report."""

    output = Path(output_dir).resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)

    def plotting_cancel() -> None:
        _cancelled(cancel_check)

    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.plots-",
        dir=output.parent,
    ) as temporary:
        temporary_root = Path(temporary)
        center_dir = temporary_root / "center_voltage"
        center_paths = tuple(
            export_staged_center_voltage_plots(
                completed_result,
                center_dir,
                group=group,
                cancel_check=plotting_cancel,
            ).values()
        )
        center_paths = tuple(
            companion
            for path in center_paths
            for extension in (".png", ".pdf", ".svg")
            if (companion := path.with_suffix(extension)).is_file()
        )
        overlay_dir = temporary_root / "fit_overlays"
        overlay_paths: list[Path] = []
        figures = iter_staged_fit_overlay_figures(
            completed_result,
            group=group,
            cancel_check=plotting_cancel,
            headless=True,
        )
        try:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            used: set[str] = set()
            for (region_id, filepath), figure in figures:
                try:
                    plotting_cancel()
                    source_name = Path(filepath).stem
                    base = _safe_name(f"{group}_{region_id}_{source_name}_fit.png")
                    name = base
                    index = 2
                    while name.casefold() in used:
                        name = f"{Path(base).stem}-{index}.png"
                        index += 1
                    used.add(name.casefold())
                    destination = overlay_dir / name
                    companions = export_publication_figure(figure, destination.with_suffix(""))
                finally:
                    with MATPLOTLIB_LOCK:
                        plt.close(figure)
                        figure.clear()
                overlay_paths.extend(companions.values())
        finally:
            figures.close()
        managed_assets: dict[str, Sequence[str | Path]] = {}
        if center_paths:
            # Keep exact captions and image identities beside their companions.
            managed_assets["center_voltage"] = (
                *center_paths, center_dir / CENTER_VOLTAGE_MANIFEST_FILENAME,
            )
        if overlay_paths:
            managed_assets["fit_overlays"] = tuple(overlay_paths)
        # Rebuild headless assets; never resize or restyle cached GUI canvases.
        gallery_paths: dict[str, list[Path]] = {}
        used_gallery_names: set[str] = set()
        figures = iter_analysis_gallery_figures(
            completed_result, cancel_check=plotting_cancel,
        )
        try:
            for (region_id, figure_name), figure in figures:
                try:
                    plotting_cancel()
                    gallery_dir = temporary_root / figure_name
                    gallery_dir.mkdir(parents=True, exist_ok=True)
                    name = _asset_name(
                        Path(_safe_name(f"{group}_{region_id}_{figure_name}.png")),
                        used_gallery_names,
                    )
                    destination = gallery_dir / name
                    companions = export_publication_figure(
                        figure, destination.with_suffix(""), column="double",
                    )
                finally:
                    with MATPLOTLIB_LOCK:
                        plt.close(figure)
                        figure.clear()
                gallery_paths.setdefault(figure_name, []).extend(companions.values())
        finally:
            figures.close()
        managed_assets.update(gallery_paths)
        return write_report_manifest(
            completed_result,
            output,
            assets=managed_assets,
            generated_at=generated_at,
            cancel_check=cancel_check,
        )


# Assessment-only publication is deliberately separate from resolved v2 reports.
from .assessment_reporting import load_assessment_report_manifest, write_assessment_report
