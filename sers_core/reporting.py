from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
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

import matplotlib
import numpy as np

from .io import _extract_date_from_path
from .config import acquisition_profile_sha256, validate_acquisition_profile
from .publication_export import export_publication_figure
from .publication_aggregation import AggregateProvenance
from .publication_inference import SlopeInference
from .publication_provenance import ProvenanceGraph, canonical_json_bytes, report_provenance_attachment, validate_report_provenance
from .types import canonical_json_bytes as _types_canonical_json_bytes

from .plotting import (
    CENTER_VOLTAGE_MANIFEST_FILENAME,
    MATPLOTLIB_LOCK,
    export_staged_center_voltage_plots,
    iter_analysis_gallery_figures,
    iter_staged_fit_overlay_figures,
)
from .types import (
    AcquisitionProfile,
    AdmissionLedgerSnapshot,
    AnalysisResult,
    ComponentRecommendation,
    FrozenJsonMap,
    ModelChoice,
    NATIVE_CONTENT_METADATA_FIELDS,
    ProducerAdmissionBinding,
    ResolvedAnalysisPlan,
    SPECTRAL_RECORD_CONTENT_SCHEMA,
    SpectralRecord,
    canonical_sha256,
    freeze_json_mapping,
    native_record_content_sha256,
    verify_record_admission_binding,
)
from .scenarios import _profile_from_dict, _recommendation_from_dict, archived_analysis_plan_from_dict, analysis_plan_to_dict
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
_V2_DECISION_STATUSES = frozenset({"recommended", "review_required_no_finite_aicc", "fit_failed"})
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


SERS_A_RESULT_PROJECTION_SCHEMA = "sers-a-result-projection/v1"
SERS_A_EVIDENCE_PROJECTION_SCHEMA = "sers-a-evidence-projection/v1"
SERS_A_RESULT_HASH_DOMAIN = "sers-reviewed-result/a/v1"
SERS_A_EVIDENCE_HASH_DOMAIN = "sers-reviewed-evidence/v1"
SERS_A_PRODUCER_POLICY_VERSION = "sers-a-producer-policy/v2"
_LEGACY_A_PRODUCER_POLICY_VERSION = "sers-a-producer-policy/v1"


def _a_frozen_object(value: object) -> bool:
    return type(value).__name__ == "_FrozenJsonObject"


@dataclass(frozen=True, slots=True)
class AReference:
    """Domain-separated immutable hash of one closed A projection."""

    schema_version: str
    sha256: str
    projection: FrozenJsonMap

    def __post_init__(self) -> None:
        if self.schema_version not in {
            SERS_A_RESULT_PROJECTION_SCHEMA,
            SERS_A_EVIDENCE_PROJECTION_SCHEMA,
        }:
            raise ValueError("A reference projection schema is unknown.")
        _require_sha256(self.sha256, "A reference sha256")
        projection = self.projection
        if isinstance(projection, Mapping):
            projection = freeze_json_mapping(projection)
        if not _a_frozen_object(projection):
            raise TypeError("A reference projection must be a frozen JSON object.")
        object.__setattr__(self, "projection", projection)
        plain = json.loads(_types_canonical_json_bytes(projection))
        if self.schema_version == SERS_A_RESULT_PROJECTION_SCHEMA:
            _a_validate_result_projection(plain)
        else:
            _a_validate_evidence_projection(plain)
        expected = a_reference_sha256(self.schema_version, projection)
        if self.sha256 != expected:
            raise ValueError("A reference sha256 does not match its projection.")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "sha256": self.sha256,
            "projection": json.loads(_types_canonical_json_bytes(self.projection)),
        }


@dataclass(frozen=True, slots=True)
class AReferenceBundle:
    """Paired immutable scientific-result and producer-evidence references."""

    result_ref: AReference
    evidence_ref: AReference

    def __post_init__(self) -> None:
        if self.result_ref.schema_version != SERS_A_RESULT_PROJECTION_SCHEMA:
            raise ValueError("A result_ref must use the result projection schema.")
        if self.evidence_ref.schema_version != SERS_A_EVIDENCE_PROJECTION_SCHEMA:
            raise ValueError("An evidence_ref must use the evidence projection schema.")
        evidence = json.loads(_types_canonical_json_bytes(self.evidence_ref.projection))
        if evidence.get("result_ref_sha256") != self.result_ref.sha256:
            raise ValueError("evidence_ref does not link to result_ref.")
        _a_validate_bundle_links(
            json.loads(_types_canonical_json_bytes(self.result_ref.projection)),
            evidence,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "result_ref": self.result_ref.to_dict(),
            "evidence_ref": self.evidence_ref.to_dict(),
        }


def a_reference_sha256(schema_version: str, projection: Mapping[str, object]) -> str:
    """Return the domain-separated digest for a closed A projection."""
    domains = {
        SERS_A_RESULT_PROJECTION_SCHEMA: SERS_A_RESULT_HASH_DOMAIN,
        SERS_A_EVIDENCE_PROJECTION_SCHEMA: SERS_A_EVIDENCE_HASH_DOMAIN,
    }
    try:
        domain = domains[schema_version]
    except KeyError as exc:
        raise ValueError("A reference projection schema is unknown.") from exc
    projection = json.loads(_types_canonical_json_bytes(projection))
    return canonical_sha256({
        "domain": domain,
        "projection": projection,
    })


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
            if item.name != "peak_names" or getattr(value, item.name)
            if item.name not in {"power", "ratio"} or getattr(value, item.name) is not None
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


def _report_recommendation_payload(recommendation: ComponentRecommendation) -> dict[str, object]:
    """Keep the existing region-copy shape; the versioned plan owns v2 warnings."""
    payload = _plain_json(recommendation)
    payload.pop("warning_codes", None)
    for assessment in payload["assessments"]:
        assessment.pop("warning_codes", None)
        assessment.pop("warning_evidence", None)
    return payload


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


def _validate_assessment_payload(
    value: object, location: str, *, decision_statuses: frozenset[str] = _DECISION_STATUSES,
) -> Mapping[str, object]:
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
        assessment["decision_status"], f"{location}.decision_status", decision_statuses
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
                decision_statuses,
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
        {"region_id", "choice", "origin", "override_reason", "decided_by", "decided_at", "peak_names"},
        required={"region_id", "choice", "origin", "override_reason", "decided_by", "decided_at"},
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
    if "peak_names" in final_decision:
        names = _closed_sequence(final_decision["peak_names"], f"{location}.final_decision.peak_names")
        if len(names) != final_choice["component_count"] or any(
            not isinstance(name, str) or name != name.strip() for name in names
        ):
            raise ValueError(f"{location}.final_decision.peak_names is invalid.")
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
    region: Mapping[str, object], location: str, *, validate_decision_copies: bool = False,
    decision_statuses: frozenset[str] = _DECISION_STATUSES,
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
        region["global_assessment"], f"{location}.global_assessment",
        decision_statuses=decision_statuses,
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
        }, f"{location}.final_matrix_fits", decision_statuses=decision_statuses)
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
            "aggregate_slope_unavailable_incompatible_targets",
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
        elif status == "aggregate_slope_unavailable_incompatible_targets":
            if (
                valid_count < 1 or aggregate_data["method"] != "none"
                or reason != "incompatible_target_mappings"
                or any(aggregate_data.get(key) is not None for key in (
                    "mean_slope", "standard_error", "interval_95", "interval_type",
                    "between_spot_sd", "inference", "aggregation",
                ))
            ):
                raise ValueError(f"{location}.aggregate_slopes[{index}] has invalid incompatible-target values.")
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
    annotated = [
        row for row in region["aggregate_slopes"]
        if row.get("aggregation") is not None
        or row["status"] == "aggregate_slope_unavailable_incompatible_targets"
    ]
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
        for row in aggregate_spot_slopes(slopes, covariance, withhold_incompatible_targets=True)
    }
    by_identity = {row.identity: row for row in slopes}
    for row in annotated:
        key = (row["region_id"], row["candidate_id"], row["component_id"])
        reference = expected.get(key)
        if row["status"] == "aggregate_slope_unavailable_incompatible_targets":
            if reference is None or _plain_json(reference) != {
                name: row.get(name) for name in _plain_json(reference)
            }:
                raise ValueError(f"{location} withheld aggregate disagrees with its members or target mappings.")
            continue
        provenance = AggregateProvenance.from_dict(_plain_json(row["aggregation"]))
        if reference is None or reference.aggregation is None or provenance.to_dict() != reference.aggregation.to_dict():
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
    recommendations = {item.region_id: _report_recommendation_payload(item) for item in plan.recommendations}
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
                    component_keys | (
                        {"power"} if fit_data["model_family"] == "generalized_gaussian"
                        else {"ratio"} if fit_data["model_family"] == "uniform_lorentzian" else set()
                    ),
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
                decision_statuses=(_V2_DECISION_STATUSES if plan.schema_version == 2 else _DECISION_STATUSES),
            )
        if _plain_json(region_data["final_decision"]) != final_decisions[region_id]:
            raise ValueError(f"{location}.final_decision is inconsistent with the plan.")
        parsed_recommendation = _recommendation_from_dict(recommendation, 1)
        expected_recommendation = recommendations[region_id]
        if any(recommendation[key] != expected_recommendation[key]
               for key in recommendation if key != "assessments") or any(
            any(value != expected_recommendation["assessments"][index][key]
                for key, value in assessment.items())
            for index, assessment in enumerate(recommendation["assessments"])
        ) or len(parsed_recommendation.assessments) != len(expected_recommendation["assessments"]):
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
        "matplotlib": matplotlib.__version__,
        "source_sha256": source_hashes,
    }


_A_PRODUCER_CONTEXT_SCHEMA = "sers-a-producer-context/v1"
_A_PREPROCESSING_FIELDS = frozenset({
    "schema",
    "normalization",
    "despike",
    "endpoint_leveling",
    "processing_order",
    "fitting",
    "profile_id",
    "profile_sha256",
    "profile_source_kind",
    "profile_base_id",
    "spot_combination",
    "discovery_execution",
    "iterative_refit",
    "baseline_review",
    "legacy_requested_region",
    "legacy_requested_choice",
    "assessment_policy",
    "search_range_review",
    "fit_window_review",
    "candidate_window",
    "explorer_stage",
    "provisional",
    "record_ids",
    "optimization_audit",
})
_A_RESULT_PREPROCESSING_FIELDS = frozenset({
    "schema",
    "normalization",
    "despike",
    "endpoint_leveling",
    "processing_order",
    "fitting",
    "profile_id",
    "profile_sha256",
    "profile_source_kind",
    "profile_base_id",
    "spot_combination",
    "discovery_execution",
    "iterative_refit",
    "baseline_review",
    "assessment_policy",
    "candidate_window",
})
_A_DIAGNOSTIC_FIELDS = frozenset({
    "record_count",
    "region_count",
    "fit_count",
    "success_count",
    "lifecycle",
    "profile_id",
    "profile_sha256",
    "plan_content_sha256",
    "normalization",
    "despike_enabled",
    "endpoint_leveling_enabled",
    "endpoint_leveling_fraction",
    "final_optimizer",
    "final_optimization_audit",
    "assessment_policy",
    "discovery_plot_evidence",
    "execution_timing_seconds",
    "region_suggestion_empty_reason",
})
_A_FIT_METRIC_FIELDS = frozenset({
    "rmse", "r2_like", "reduced_chi2", "neg2_log_likelihood",
    "aic", "aicc", "bic", "background_score",
})
_A_FIT_ARRAY_FIELDS = frozenset({
    "covariance", "x_roi", "y_roi", "fitted_y", "x_corrected",
    "y_corrected", "sigma", "fit_mask", "baseline",
})
_A_FULL_RANGE_PREPROCESSING_SCHEMA = "nir-full-range-preprocessing/v2"
# These algorithms use the same closed settings schema. Preserve the recorded
# version so historical evidence is validated, never relabelled or replayed.
_A_DESPIKE_ALGORITHMS = (
    "guarded_modified_z_aggregate_edges/v2",
    "guarded_modified_z_aggregate_edges/v3",
    "guarded_modified_z_aggregate_edges/v4",
)
_A_ENDPOINT_ALGORITHM = "robust_edge_median_linear_tilt/v1"
_A_PROCESSING_ORDER = (
    "sort_native_full_range",
    "despike_full_range",
    "endpoint_level_full_range",
    "optional_normalization_full_range",
)


def _a_plain(value: object, location: str) -> object:
    """Convert typed producer values without lossy NaN/null substitution."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{location} contains a non-finite number.")
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return {
            item.name: _a_plain(getattr(value, item.name), f"{location}.{item.name}")
            for item in fields(value)
            if item.name not in {"power", "ratio"} or getattr(value, item.name) is not None
        }
    if isinstance(value, Mapping):
        output: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} contains a non-string key.")
            output[key] = _a_plain(item, f"{location}.{key}")
        return output
    if isinstance(value, tuple):
        if type(value).__name__ == "_FrozenJsonObject":
            return {
                item[0]: _a_plain(item[1], f"{location}.{item[0]}")
                for item in value
            }
        if type(value).__name__ == "_FrozenJsonArray":
            return [
                _a_plain(item, f"{location}[{index}]")
                for index, item in enumerate(value)
            ]
        if value and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return {
                item[0]: _a_plain(item[1], f"{location}.{item[0]}")
                for item in value
            }
        return [_a_plain(item, f"{location}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, list):
        return [_a_plain(item, f"{location}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        if not np.issubdtype(value.dtype, np.bool_) and not np.all(np.isfinite(value)):
            raise ValueError(f"{location} contains a non-finite array value.")
        return _a_plain(value.tolist(), location)
    raise TypeError(f"{location} has an unsupported value type: {type(value).__name__}.")


def _a_closed(value: object, location: str, fields_allowed: frozenset[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be an object.")
    unknown = set(value) - fields_allowed
    if unknown:
        raise ValueError(f"{location} has unknown field: {sorted(unknown)[0]}.")
    if set(value) != fields_allowed:
        missing = fields_allowed - set(value)
        raise ValueError(f"{location} is missing required field: {sorted(missing)[0]}.")
    return value


def _a_sha256(value: object, location: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{location} must be a lowercase SHA-256 digest.")
    return value


def _a_text(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a nonblank string.")
    return value


def _a_count(value: object, location: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{location} must be an integer >= {minimum}.")
    return value


def _a_array(
    value: object,
    location: str,
    *,
    missing_reason: str,
) -> dict[str, object]:
    if value is None:
        return {
            "dtype": None,
            "shape": None,
            "order": None,
            "values": None,
            "availability": "unavailable",
            "reason": missing_reason,
        }
    array = np.asarray(value)
    if array.dtype.kind not in {"b", "i", "u", "f"}:
        raise TypeError(f"{location} has unsupported array dtype {array.dtype}.")
    if array.dtype.kind != "b" and not np.all(np.isfinite(array)):
        raise ValueError(f"{location} contains a non-finite array value.")
    contiguous = np.ascontiguousarray(array)
    dtype = "bool" if contiguous.dtype.kind == "b" else str(contiguous.dtype)
    return {
        "dtype": dtype,
        "shape": [int(item) for item in contiguous.shape],
        "order": "C",
        "values": _a_plain(contiguous.tolist(), location),
        "availability": "available",
        "reason": None,
    }


def _a_scalar(value: object, location: str, *, missing_reason: str) -> dict[str, object]:
    if value is None:
        return {"value": None, "availability": "unavailable", "reason": missing_reason}
    if isinstance(value, (bool, int)) and not isinstance(value, bool):
        return {"value": value, "availability": "available", "reason": None}
    if isinstance(value, bool):
        return {"value": value, "availability": "available", "reason": None}
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError(f"{location} must be finite when available.")
        return {"value": float(value), "availability": "available", "reason": None}
    raise TypeError(f"{location} has an unsupported scalar type.")


def _a_binding_payload(binding: ProducerAdmissionBinding, location: str) -> dict[str, object]:
    if not isinstance(binding, ProducerAdmissionBinding):
        raise TypeError(f"{location} must be a ProducerAdmissionBinding.")
    if binding.native_content_schema != SPECTRAL_RECORD_CONTENT_SCHEMA:
        raise ValueError(f"{location}.native_content_schema is unsupported.")
    return {
        "record_id": _a_text(binding.record_id, f"{location}.record_id"),
        "raw_bytes_sha256": _a_sha256(binding.raw_bytes_sha256, f"{location}.raw_bytes_sha256"),
        "raw_byte_length": _a_count(binding.raw_byte_length, f"{location}.raw_byte_length"),
        "native_content_schema": binding.native_content_schema,
        "native_content_sha256": _a_sha256(
            binding.native_content_sha256,
            f"{location}.native_content_sha256",
        ),
    }


def _a_record_payload(
    record: SpectralRecord,
    location: str,
    *,
    require_binding: bool,
    include_binding: bool = True,
) -> dict[str, object]:
    if not isinstance(record, SpectralRecord):
        raise TypeError(f"{location} must be a SpectralRecord.")
    binding = record.admission_binding
    if require_binding:
        if binding is None:
            raise ValueError(f"{location} requires a producer admission binding.")
        verify_record_admission_binding(record)
    metadata = {
        key: _a_plain(record.metadata[key], f"{location}.metadata.{key}")
        for key in NATIVE_CONTENT_METADATA_FIELDS
        if key in record.metadata
    }
    native_x = np.asarray(record.wavenumbers)
    native_y = np.asarray(record.intensities)
    if (
        native_x.ndim != 1
        or native_y.ndim != 1
        or native_x.shape != native_y.shape
        or native_x.size < 1
    ):
        raise ValueError(f"{location} native arrays must be matching non-empty vectors.")
    payload = {
        "record_id": _a_text(record.filepath, f"{location}.record_id"),
        "datetime": _a_plain(record.datetime, f"{location}.datetime"),
        "voltage": _a_scalar(record.voltage, f"{location}.voltage", missing_reason="voltage_unavailable"),
        "suffix": _a_count(record.suffix, f"{location}.suffix"),
        "spot_folder": _a_text(record.spot_folder, f"{location}.spot_folder"),
        "spot_letter": None if record.spot_letter is None else _a_text(record.spot_letter, f"{location}.spot_letter"),
        "metadata": metadata,
        "wavenumbers": _a_array(record.wavenumbers, f"{location}.wavenumbers", missing_reason="native_wavenumbers_unavailable"),
        "intensities": _a_array(record.intensities, f"{location}.intensities", missing_reason="native_intensities_unavailable"),
        "admission_binding": (
            None
            if not include_binding or binding is None
            else _a_binding_payload(binding, f"{location}.admission_binding")
        ),
    }
    return payload


def _a_profile_payload(profile: object) -> dict[str, object]:
    payload = _a_plain(profile, "effective_profile")
    if not isinstance(payload, dict):
        raise ValueError("effective_profile must be a typed object.")
    return payload


def _a_validate_profile_payload(value: object, location: str) -> AcquisitionProfile:
    profile = _a_closed(
        value,
        location,
        frozenset({"schema_version", "profile_id", "region_search", "discovery"}),
    )
    _a_count(profile["schema_version"], f"{location}.schema_version", minimum=1)
    _a_text(profile["profile_id"], f"{location}.profile_id")
    region = _a_closed(
        profile["region_search"],
        f"{location}.region_search",
        frozenset({
            "search_range_cm1", "fallback_region_cm1", "suggested_region_width_cm1",
            "step_cm1", "minimum_region_points", "optimization_iterations",
            "minimum_points_for_score", "selection_policy", "candidate_filter_cm1",
        }),
    )
    for key in (
        "search_range_cm1", "fallback_region_cm1", "candidate_filter_cm1",
    ):
        if region[key] is not None:
            bounds = _closed_sequence(region[key], f"{location}.region_search.{key}")
            if len(bounds) != 2:
                raise ValueError(f"{location}.region_search.{key} must contain two values.")
            for index, bound in enumerate(bounds):
                _validate_finite_real(bound, f"{location}.region_search.{key}[{index}]")
    for key in (
        "suggested_region_width_cm1", "step_cm1",
    ):
        _validate_finite_real(region[key], f"{location}.region_search.{key}")
    for key in (
        "minimum_region_points", "optimization_iterations", "minimum_points_for_score",
    ):
        _a_count(region[key], f"{location}.region_search.{key}", minimum=1)
    _a_text(region["selection_policy"], f"{location}.region_search.selection_policy")
    discovery = _a_closed(
        profile["discovery"],
        f"{location}.discovery",
        frozenset({
            "minimum_prominence_noise_ratio", "minimum_relative_prominence",
            "minimum_separation_cm1", "minimum_width_cm1", "maximum_width_cm1",
            "maximum_candidates", "baseline", "challengers",
            "smoothing_window_cm1", "aggregation_tolerance_cm1",
            "minimum_support_fraction", "minimum_support_records",
            "maximum_spacing_ratio", "plateau_minimum_samples",
            "saturation_relative_tolerance", "instrument_ceiling_fraction",
        }),
    )
    for key in (
        "minimum_prominence_noise_ratio", "minimum_relative_prominence",
        "minimum_separation_cm1", "minimum_width_cm1", "maximum_width_cm1",
        "smoothing_window_cm1", "aggregation_tolerance_cm1",
        "minimum_support_fraction", "maximum_spacing_ratio",
        "saturation_relative_tolerance", "instrument_ceiling_fraction",
    ):
        if discovery[key] is not None:
            _validate_finite_real(discovery[key], f"{location}.discovery.{key}")
    for key in (
        "maximum_candidates", "minimum_support_records", "plateau_minimum_samples",
    ):
        _a_count(discovery[key], f"{location}.discovery.{key}", minimum=1)
    baseline = _a_closed(
        discovery["baseline"],
        f"{location}.discovery.baseline",
        frozenset({
            "method", "parameters", "context_pad_cm1", "provider",
            "provider_version", "irregular_grid_policy",
        }),
    )
    _a_text(baseline["method"], f"{location}.discovery.baseline.method")
    if not isinstance(baseline["parameters"], Mapping):
        raise ValueError(f"{location}.discovery.baseline.parameters must be an object.")
    _validate_finite_json(baseline["parameters"], f"{location}.discovery.baseline.parameters")
    _validate_finite_real(
        baseline["context_pad_cm1"],
        f"{location}.discovery.baseline.context_pad_cm1",
    )
    _a_text(baseline["provider"], f"{location}.discovery.baseline.provider")
    _a_text(baseline["provider_version"], f"{location}.discovery.baseline.provider_version")
    _a_text(
        baseline["irregular_grid_policy"],
        f"{location}.discovery.baseline.irregular_grid_policy",
    )
    challengers = _a_closed(
        discovery["challengers"],
        f"{location}.discovery.challengers",
        frozenset({
            "enabled", "methods", "center_drift_cm1",
            "width_relative_drift", "count_mismatch_is_sensitive",
        }),
    )
    if type(challengers["enabled"]) is not bool or type(challengers["count_mismatch_is_sensitive"]) is not bool:
        raise ValueError(f"{location}.discovery.challengers flags must be boolean.")
    _validate_finite_real(
        challengers["center_drift_cm1"],
        f"{location}.discovery.challengers.center_drift_cm1",
    )
    _validate_finite_real(
        challengers["width_relative_drift"],
        f"{location}.discovery.challengers.width_relative_drift",
    )
    methods = _closed_sequence(challengers["methods"], f"{location}.discovery.challengers.methods")
    if any(not isinstance(method, str) or not method for method in methods):
        raise ValueError(f"{location}.discovery.challengers.methods is invalid.")
    return validate_acquisition_profile(_profile_from_dict(profile))


def _a_validate_profile_context(
    profile: AcquisitionProfile,
    preprocessing: Mapping[str, object],
    context: Mapping[str, object],
) -> None:
    if acquisition_profile_sha256(profile) != context["profile_sha256"]:
        raise ValueError("A projection profile hash differs from its effective profile.")
    if preprocessing["profile_id"] != profile.profile_id:
        raise ValueError("A projection preprocessing profile ID differs from its effective profile.")
    for key in ("profile_sha256", "profile_source_kind", "profile_base_id"):
        if preprocessing[key] != context[key]:
            raise ValueError(f"A projection producer context {key} differs from preprocessing.")
    if "search_range_review" in preprocessing:
        interval = tuple(preprocessing["search_range_review"]["interval"])
        if (interval != profile.region_search.search_range_cm1
                or interval != profile.region_search.fallback_region_cm1):
            raise ValueError("A search range review differs from its effective profile bounds.")


def _a_validate_optimization_audit(
    value: object, location: str, stage: str, *, policy_version: str | None = None,
) -> None:
    """Validate evidence envelopes while retaining producer-owned solver histories."""
    audit = _a_closed(value, location, frozenset({"schema", "stage", "regions"}))
    expected_schema = {
        _LEGACY_A_PRODUCER_POLICY_VERSION: "sers-a-optimization-audit/v1",
        SERS_A_PRODUCER_POLICY_VERSION: "sers-a-optimization-audit/v2",
    }.get(policy_version)
    if audit["schema"] not in ({expected_schema} if expected_schema else {
        "sers-a-optimization-audit/v1", "sers-a-optimization-audit/v2"
    }) or audit["stage"] != stage:
        raise ValueError(f"{location} has an unsupported schema or stage.")
    regions = _closed_sequence(audit["regions"], f"{location}.regions")
    region_ids = []
    for region in regions:
        region_fields = {"region_id", "assessment_input_sha256"}
        region_fields |= (
            {"choices"} if stage == "assessment"
            else {"choice_id", "decision_status", "matrices", "record_runs"}
        )
        row = _a_closed(region, f"{location}.region", frozenset(region_fields))
        region_ids.append(_a_text(row["region_id"], f"{location}.region_id"))
        if row["assessment_input_sha256"] is not None:
            _a_sha256(row["assessment_input_sha256"], f"{location}.assessment_input_sha256")
        choices = (
            _closed_sequence(row["choices"], f"{location}.choices")
            if stage == "assessment" else (row,)
        )
        choice_ids = []
        for choice in choices:
            if stage == "assessment":
                choice_fields = {
                    "choice_id", "eligible", "fit_status", "matrices",
                    "record_runs", "rejection_reasons", "scope",
                }
                if audit["schema"] == "sers-a-optimization-audit/v2":
                    choice_fields.add("warning_codes")
                choice = _a_closed(choice, f"{location}.choice", frozenset(choice_fields))
                if "warning_codes" in choice:
                    for warning in _closed_sequence(choice["warning_codes"], location):
                        _a_text(warning, f"{location}.warning_codes")
                if type(choice["eligible"]) is not bool:
                    raise ValueError(f"{location}.eligible must be boolean.")
                _a_text(choice["fit_status"], f"{location}.fit_status")
                if choice["scope"] not in {"pooled_matrix", "independent_record"}:
                    raise ValueError(f"{location}.scope is unsupported.")
                for reason in _closed_sequence(choice["rejection_reasons"], location):
                    _a_text(reason, f"{location}.rejection_reasons")
            else:
                _a_text(choice["decision_status"], f"{location}.decision_status")
            choice_ids.append(_a_text(choice["choice_id"], f"{location}.choice_id"))
            runs = list(_closed_sequence(choice["record_runs"], f"{location}.record_runs"))
            for matrix in _closed_sequence(choice["matrices"], f"{location}.matrices"):
                if stage == "assessment":
                    matrix = _a_closed(matrix, f"{location}.matrix", frozenset({
                        "fit_status", "matrix_id", "matrix_input_sha256", "optimization",
                        "optimization_round_history", "optimization_rounds",
                        "optimization_termination",
                    }))
                    _a_sha256(matrix["matrix_id"], f"{location}.matrix_id")
                    if matrix["matrix_input_sha256"] is not None:
                        _a_sha256(matrix["matrix_input_sha256"], f"{location}.matrix_input_sha256")
                    _closed_sequence(matrix["optimization_round_history"], f"{location}.round_history")
                    runs.append(matrix["optimization"])
                else:
                    runs.append(matrix)
            for run in runs:
                if not isinstance(run, Mapping) or run.get("scope") not in {
                    "matrix", "independent_record",
                }:
                    raise ValueError(f"{location}.run scope is unsupported.")
                run_fields = {
                    "schema", "scope", "region_id", "choice_id", "execution",
                    "nonexecution_reason", "fit_attempts", "fit_maxfev", "rng", "rounds",
                }
                run_fields |= (
                    {"matrix_id"} if run["scope"] == "matrix"
                    else {"record_id", "events"}
                )
                run_fields |= {"matrix_input_sha256", "termination"} & run.keys()
                if run["scope"] == "matrix" and "voltage_solver" in run:
                    run_fields.add("voltage_solver")
                if "covariance_conditioning" in run:
                    run_fields.add("covariance_conditioning")
                if "width_parametrization" in run:
                    run_fields.add("width_parametrization")
                run = _a_closed(run, f"{location}.run", frozenset(run_fields))
                if "voltage_solver" in run:
                    solver = _a_closed(
                        run["voltage_solver"], f"{location}.voltage_solver",
                        frozenset({"requested", "applied", "reason"}),
                    )
                    if (
                        solver["requested"] != "dense_exact"
                        or solver["applied"] not in {"dense_exact", "lsmr_fallback"}
                        or solver["reason"] != (
                            "size_cutoff" if solver["applied"] == "lsmr_fallback" else None
                        )
                    ):
                        raise ValueError(f"{location}.voltage_solver is unsupported.")
                if (
                    "covariance_conditioning" in run
                    and run["covariance_conditioning"] != "column_scaled"
                ):
                    raise ValueError(
                        f"{location}.covariance_conditioning is unsupported."
                    )
                if (
                    "width_parametrization" in run
                    and run["width_parametrization"] != "fwhm"
                ):
                    raise ValueError(
                        f"{location}.width_parametrization is unsupported."
                    )
                if run["schema"] != audit["schema"]:
                    raise ValueError(f"{location}.run schema is unsupported.")
                if run["region_id"] != row["region_id"] or run["choice_id"] != choice["choice_id"]:
                    raise ValueError(f"{location}.run identity differs from its region or choice.")
                if run["execution"] not in {"executed", "not_executed"}:
                    raise ValueError(f"{location}.run execution is unsupported.")
                for key in ("fit_attempts", "fit_maxfev"):
                    if run[key] is not None:
                        _a_count(run[key], f"{location}.{key}", minimum=1)
                rng = _a_closed(run["rng"], f"{location}.rng", frozenset({
                    "kind", "seed", "seed_reason", "schedule",
                }))
                if rng["kind"] != "collective_unit_stream":
                    raise ValueError(f"{location}.rng kind is unsupported.")
                if rng["seed"] is not None:
                    _a_count(rng["seed"], f"{location}.rng.seed")
                expected_schedule = (
                    "round_then_attempt_slot" if run["scope"] == "matrix"
                    else "attempt_index_order"
                )
                if rng["schedule"] != expected_schedule:
                    raise ValueError(f"{location}.rng schedule differs from its scope.")
                _closed_sequence(run["rounds"], f"{location}.rounds")
                if "events" in run:
                    _closed_sequence(run["events"], f"{location}.events")
        if len(choice_ids) != len(set(choice_ids)):
            raise ValueError(f"{location}.choice IDs must be unique.")
    if len(region_ids) != len(set(region_ids)):
        raise ValueError(f"{location}.region IDs must be unique.")
    _validate_finite_json(audit, location)


def _a_preprocessing_payload(
    value: object,
    *,
    scientific_only: bool = False,
) -> dict[str, object]:
    payload = _a_plain(value, "preprocessing")
    if not isinstance(payload, dict):
        raise ValueError("preprocessing must be an object.")
    unknown = set(payload) - _A_PREPROCESSING_FIELDS
    if unknown:
        raise ValueError(f"preprocessing has unsupported source variant: {sorted(unknown)[0]}.")
    required = {
        "schema", "normalization", "despike", "endpoint_leveling",
        "processing_order", "fitting", "profile_id", "profile_sha256",
        "profile_source_kind", "profile_base_id",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"preprocessing is missing required field: {sorted(missing)[0]}."
        )
    if payload["schema"] != _A_FULL_RANGE_PREPROCESSING_SCHEMA:
        raise ValueError("preprocessing.schema is unsupported.")
    if payload["normalization"] not in {"none", "minmax", "background_match"}:
        raise ValueError("preprocessing.normalization is unsupported.")
    _a_text(payload["profile_id"], "preprocessing.profile_id")
    _a_sha256(payload["profile_sha256"], "preprocessing.profile_sha256")
    if payload["profile_source_kind"] not in {
        "built_in", "file", "workspace", "cli_override", "ui_override",
    }:
        raise ValueError("preprocessing.profile_source_kind is unsupported.")
    _a_text(payload["profile_base_id"], "preprocessing.profile_base_id")
    processing_order = _closed_sequence(
        payload["processing_order"],
        "preprocessing.processing_order",
    )
    if tuple(processing_order) != _A_PROCESSING_ORDER:
        raise ValueError("preprocessing.processing_order is unsupported.")
    despike = _a_closed(
        payload["despike"],
        "preprocessing.despike",
        frozenset({
            "algorithm", "enabled", "threshold", "max_passes", "max_width_cm1",
        }),
    )
    if despike["algorithm"] not in _A_DESPIKE_ALGORITHMS:
        raise ValueError("preprocessing.despike.algorithm is unsupported.")
    if type(despike["enabled"]) is not bool:
        raise ValueError("preprocessing.despike.enabled must be boolean.")
    _validate_finite_real(
        despike["threshold"],
        "preprocessing.despike.threshold",
        nonnegative=True,
    )
    _a_count(despike["max_passes"], "preprocessing.despike.max_passes", minimum=1)
    _validate_finite_real(
        despike["max_width_cm1"],
        "preprocessing.despike.max_width_cm1",
        nonnegative=True,
    )
    endpoint = _a_closed(
        payload["endpoint_leveling"],
        "preprocessing.endpoint_leveling",
        frozenset({
            "enabled", "fraction", "algorithm", "anchor", "intensity_units",
        }),
    )
    if type(endpoint["enabled"]) is not bool:
        raise ValueError("preprocessing.endpoint_leveling.enabled must be boolean.")
    _validate_finite_real(
        endpoint["fraction"],
        "preprocessing.endpoint_leveling.fraction",
        nonnegative=True,
    )
    if endpoint["fraction"] > 0.25:
        raise ValueError("preprocessing.endpoint_leveling.fraction is too large.")
    if endpoint["algorithm"] != _A_ENDPOINT_ALGORITHM:
        raise ValueError("preprocessing.endpoint_leveling.algorithm is unsupported.")
    if endpoint["anchor"] != "full_range_midpoint":
        raise ValueError("preprocessing.endpoint_leveling.anchor is unsupported.")
    if endpoint["intensity_units"] != "native":
        raise ValueError("preprocessing.endpoint_leveling.intensity_units is unsupported.")
    fitting = _a_closed(
        payload["fitting"],
        "preprocessing.fitting",
        frozenset({
            "assessment_fit_attempts", "assessment_fit_maxfev",
            "assessment_fit_tolerance", "fit_attempts", "fit_maxfev",
            "random_seed", "likelihood",
        }),
    )
    for key in (
        "assessment_fit_attempts", "assessment_fit_maxfev",
        "fit_attempts", "fit_maxfev",
    ):
        _a_count(fitting[key], f"preprocessing.fitting.{key}", minimum=1)
    _validate_finite_real(
        fitting["assessment_fit_tolerance"],
        "preprocessing.fitting.assessment_fit_tolerance",
    )
    if fitting["assessment_fit_tolerance"] <= 0:
        raise ValueError("preprocessing.fitting.assessment_fit_tolerance must be positive.")
    _a_count(fitting["random_seed"], "preprocessing.fitting.random_seed")
    if fitting["likelihood"] != "estimated_noise_gaussian":
        raise ValueError("preprocessing.fitting.likelihood is unsupported.")
    if "optimization_audit" in payload:
        _a_validate_optimization_audit(
            payload["optimization_audit"], "preprocessing.optimization_audit", "assessment",
        )
    explorer_fields = {"explorer_stage", "provisional", "record_ids"}
    if explorer_fields & payload.keys():
        if not explorer_fields <= payload.keys():
            raise ValueError("preprocessing Explorer provenance must include its complete field set.")
        if payload["explorer_stage"] not in {
            "configuration", "preview", "formal_assessment", "baseline_review",
        }:
            raise ValueError("preprocessing.explorer_stage is unsupported.")
        if type(payload["provisional"]) is not bool or (
            payload["provisional"] != (payload["explorer_stage"] == "preview")
        ):
            raise ValueError("preprocessing.provisional differs from the declared Explorer stage.")
        record_ids = _closed_sequence(payload["record_ids"], "preprocessing.record_ids")
        for record_id in record_ids:
            _a_text(record_id, "preprocessing.record_ids")
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("preprocessing.record_ids must be unique.")
    if "search_range_review" in payload:
        review = _a_closed(
            payload["search_range_review"], "preprocessing.search_range_review",
            frozenset({
                "schema", "mode", "envelope", "interval", "narrowed",
                "proposal_digest", "confirmed",
            }),
        )
        if review["schema"] != "cohort-search-range/v1" or review["mode"] != "automatic":
            raise ValueError("preprocessing.search_range_review has an unsupported schema or mode.")
        ranges = []
        for key in ("envelope", "interval"):
            bounds = _closed_sequence(review[key], f"preprocessing.search_range_review.{key}")
            if len(bounds) != 2:
                raise ValueError(f"preprocessing.search_range_review.{key} requires two bounds.")
            for bound in bounds:
                _validate_finite_real(bound, f"preprocessing.search_range_review.{key}")
            if bounds[0] >= bounds[1]:
                raise ValueError(f"preprocessing.search_range_review.{key} must increase.")
            ranges.append(bounds)
        envelope, interval = ranges
        if interval[0] < envelope[0] or interval[1] > envelope[1]:
            raise ValueError("preprocessing.search_range_review exceeds its native envelope.")
        if type(review["narrowed"]) is not bool or review["narrowed"] != (interval != envelope):
            raise ValueError("preprocessing.search_range_review.narrowed differs from its ranges.")
        if review["confirmed"] is not True:
            raise ValueError("preprocessing.search_range_review requires confirmed approval.")
        if review["narrowed"]:
            _a_sha256(review["proposal_digest"], "preprocessing.search_range_review.proposal_digest")
        elif review["proposal_digest"] is not None:
            raise ValueError("preprocessing.search_range_review has an unexpected proposal digest.")
    if "fit_window_review" in payload:
        history = payload["fit_window_review"]
        reviews = [history] if isinstance(history, Mapping) else _closed_sequence(
            history, "preprocessing.fit_window_review",
        )
        if not reviews:
            raise ValueError("preprocessing.fit_window_review must not be empty.")
        for review in reviews:
            location = "preprocessing.fit_window_review"
            review = _a_closed(review, location, frozenset({
                "policy", "selected_candidate_ids", "padding_cm1",
                "requested_bounds_cm1", "actual_bounds_cm1", "clipped",
                "additional_candidate_ids", "width_unavailable_candidate_ids", "caveat",
            }))
            if review["policy"] != "observed_FWHM_envelope_plus_padding_clipped_to_native_domain":
                raise ValueError(f"{location}.policy is unsupported.")
            _validate_finite_real(review["padding_cm1"], f"{location}.padding_cm1", nonnegative=True)
            groups = {}
            for key in ("selected_candidate_ids", "additional_candidate_ids",
                        "width_unavailable_candidate_ids"):
                ids = _closed_sequence(review[key], f"{location}.{key}")
                for candidate_id in ids:
                    _a_text(candidate_id, f"{location}.{key}")
                if len(ids) != len(set(ids)):
                    raise ValueError(f"{location}.{key} must be unique.")
                groups[key] = set(ids)
            selected = groups["selected_candidate_ids"]
            if (not selected or selected & groups["additional_candidate_ids"]
                    or not groups["width_unavailable_candidate_ids"] <= selected):
                raise ValueError(f"{location} has inconsistent candidate IDs.")
            ranges = []
            for key in ("requested_bounds_cm1", "actual_bounds_cm1"):
                bounds = _closed_sequence(review[key], f"{location}.{key}")
                if len(bounds) != 2:
                    raise ValueError(f"{location}.{key} requires two bounds.")
                for bound in bounds:
                    _validate_finite_real(bound, f"{location}.{key}")
                if bounds[0] >= bounds[1]:
                    raise ValueError(f"{location}.{key} must increase.")
                ranges.append(bounds)
            requested, actual = ranges
            if actual[0] < requested[0] or actual[1] > requested[1]:
                raise ValueError(f"{location}.actual_bounds_cm1 exceeds requested bounds.")
            if type(review["clipped"]) is not bool or review["clipped"] != (actual != requested):
                raise ValueError(f"{location}.clipped differs from its bounds.")
            _a_text(review["caveat"], f"{location}.caveat")
    if "candidate_window" in payload:
        window_fields = frozenset({
            "policy", "range_cm1", "source_discovery_range_cm1",
        })
        window_value = payload["candidate_window"]
        if not (scientific_only and isinstance(window_value, Mapping)
                and set(window_value) == window_fields):
            window_fields |= {"included_candidate_ids", "excluded_candidate_ids"}
        window = _a_closed(
            window_value, "preprocessing.candidate_window", window_fields,
        )
        if window["policy"] != "filter_full_domain_candidate_centers":
            raise ValueError("preprocessing.candidate_window.policy is unsupported.")
        ranges = []
        for key in ("range_cm1", "source_discovery_range_cm1"):
            bounds = _closed_sequence(window[key], f"preprocessing.candidate_window.{key}")
            if len(bounds) != 2:
                raise ValueError(f"preprocessing.candidate_window.{key} requires two bounds.")
            for bound in bounds:
                _validate_finite_real(bound, f"preprocessing.candidate_window.{key}")
            if bounds[0] >= bounds[1]:
                raise ValueError(f"preprocessing.candidate_window.{key} must increase.")
            ranges.append(bounds)
        selected, source = ranges
        if selected[0] < source[0] or selected[1] > source[1]:
            raise ValueError("preprocessing.candidate_window exceeds source discovery coverage.")
        candidate_ids = []
        for key in ("included_candidate_ids", "excluded_candidate_ids"):
            if key in window:
                ids = _closed_sequence(window[key], f"preprocessing.candidate_window.{key}")
                for candidate_id in ids:
                    _a_text(candidate_id, f"preprocessing.candidate_window.{key}")
                candidate_ids.extend(ids)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("preprocessing.candidate_window candidate IDs must be unique and disjoint.")
    if "spot_combination" in payload:
        combination = _a_closed(
            payload["spot_combination"],
            "preprocessing.spot_combination",
            frozenset({"schema_version", "mode", "spot_ids", "source_sha256"}),
        )
        if combination["schema_version"] != 1:
            raise ValueError("preprocessing.spot_combination.schema_version is unsupported.")
        if combination["mode"] not in {"sum", "mean"}:
            raise ValueError("preprocessing.spot_combination.mode is unsupported.")
        spots = _closed_sequence(combination["spot_ids"], "preprocessing.spot_combination.spot_ids")
        if not spots or any(not isinstance(spot, str) or not spot.strip() for spot in spots):
            raise ValueError("preprocessing.spot_combination.spot_ids is invalid.")
        if len(set(spots)) != len(spots):
            raise ValueError("preprocessing.spot_combination.spot_ids must be unique.")
        if tuple(spots) != tuple(sorted(spots)):
            raise ValueError("preprocessing.spot_combination.spot_ids must be canonical order.")
        _a_sha256(combination["source_sha256"], "preprocessing.spot_combination.source_sha256")
    for key in (
        "discovery_execution", "iterative_refit",
        "baseline_review", "assessment_policy",
    ):
        if key in payload and not isinstance(payload[key], Mapping):
            raise ValueError(f"preprocessing.{key} must be an object.")
    if isinstance(payload.get("discovery_execution"), Mapping):
        unknown_execution = set(payload["discovery_execution"]) - {
            "schema", "signal_policy", "normalization",
            "processing_order", "detection_configuration", "primary_records",
        }
        if unknown_execution:
            raise ValueError(
                "preprocessing.discovery_execution has unsupported field: "
                f"{sorted(unknown_execution)[0]}."
            )
        execution = payload["discovery_execution"]
        if execution.get("schema") != "nir-discovery-execution/v2":
            raise ValueError("preprocessing.discovery_execution.schema is unsupported.")
        if execution.get("signal_policy") != "full_range_despike_endpoint_level_then_background/v2":
            raise ValueError("preprocessing.discovery_execution.signal_policy is unsupported.")
        if execution.get("normalization") not in {"none", "minmax", "background_match"}:
            raise ValueError("preprocessing.discovery_execution.normalization is unsupported.")
        execution_order = _closed_sequence(
            execution.get("processing_order"),
            "preprocessing.discovery_execution.processing_order",
        )
        expected_execution_order = (
            "sort_native_full_range", "despike_full_range",
            "endpoint_level_full_range", "optional_normalization_full_range",
            "baseline_correct_context", "first_difference_mad_noise",
            "detect_peaks", "filter_width_and_support",
            "aggregate_candidates", "baseline_challengers",
        )
        if tuple(execution_order) != expected_execution_order:
            raise ValueError("preprocessing.discovery_execution.processing_order is unsupported.")
        detection = execution.get("detection_configuration")
        if not isinstance(detection, Mapping):
            raise ValueError("preprocessing.discovery_execution.detection_configuration must be an object.")
        if set(detection) - {
            "minimum_prominence_noise_ratio",
            "minimum_positive_height_noise_ratio",
            "relative_prominence_basis",
            "minimum_separation_cm1",
            "width",
            "support",
            "aggregation_tolerance_cm1",
            "maximum_candidates",
            "challengers",
        }:
            raise ValueError("preprocessing.discovery_execution.detection_configuration has unsupported fields.")
        for key in (
            "minimum_prominence_noise_ratio",
            "minimum_positive_height_noise_ratio",
            "minimum_separation_cm1",
            "aggregation_tolerance_cm1",
        ):
            _validate_finite_real(
                detection[key],
                f"preprocessing.discovery_execution.detection_configuration.{key}",
            )
        _a_count(
            detection["maximum_candidates"],
            "preprocessing.discovery_execution.detection_configuration.maximum_candidates",
            minimum=1,
        )
        width = _a_closed(
            detection["width"],
            "preprocessing.discovery_execution.detection_configuration.width",
            frozenset({"minimum_cm1", "maximum_cm1"}),
        )
        _validate_finite_real(
            width["minimum_cm1"],
            "preprocessing.discovery_execution.detection_configuration.width.minimum_cm1",
        )
        if width["maximum_cm1"] is not None:
            _validate_finite_real(
                width["maximum_cm1"],
                "preprocessing.discovery_execution.detection_configuration.width.maximum_cm1",
            )
        support = _a_closed(
            detection["support"],
            "preprocessing.discovery_execution.detection_configuration.support",
            frozenset({"minimum_fraction", "minimum_records", "singleton_required_records"}),
        )
        _validate_finite_real(
            support["minimum_fraction"],
            "preprocessing.discovery_execution.detection_configuration.support.minimum_fraction",
        )
        for key in ("minimum_records", "singleton_required_records"):
            _a_count(
                support[key],
                f"preprocessing.discovery_execution.detection_configuration.support.{key}",
                minimum=1,
            )
        if detection["relative_prominence_basis"] != "within_record_strongest_retained_observation":
            raise ValueError("preprocessing.discovery_execution.relative_prominence_basis is unsupported.")
        challengers = _a_closed(
            detection["challengers"],
            "preprocessing.discovery_execution.detection_configuration.challengers",
            frozenset({
                "enabled", "methods", "center_drift_cm1",
                "width_relative_drift", "count_mismatch_is_sensitive",
            }),
        )
        if type(challengers["enabled"]) is not bool or type(challengers["count_mismatch_is_sensitive"]) is not bool:
            raise ValueError("preprocessing.discovery_execution challenger flags must be boolean.")
        methods = _closed_sequence(
            challengers["methods"],
            "preprocessing.discovery_execution.detection_configuration.challengers.methods",
        )
        if any(not isinstance(method, str) or not method for method in methods):
            raise ValueError("preprocessing.discovery_execution challenger methods are invalid.")
        _validate_finite_real(
            challengers["center_drift_cm1"],
            "preprocessing.discovery_execution challenger center_drift_cm1",
        )
        _validate_finite_real(
            challengers["width_relative_drift"],
            "preprocessing.discovery_execution challenger width_relative_drift",
        )
    if isinstance(payload.get("iterative_refit"), Mapping):
        unknown_iterative = set(payload["iterative_refit"]) - {"schema", "policy", "regions"}
        if unknown_iterative:
            raise ValueError(
                "preprocessing.iterative_refit has unsupported field: "
                f"{sorted(unknown_iterative)[0]}."
            )
        iterative = payload["iterative_refit"]
        if iterative.get("schema") != "sers-iterative-refit/v1":
            raise ValueError("preprocessing.iterative_refit.schema is unsupported.")
        if iterative.get("policy") != "same_range_rounds_4_to_6/v1":
            raise ValueError("preprocessing.iterative_refit.policy is unsupported.")
        regions = iterative.get("regions")
        if not isinstance(regions, Mapping):
            raise ValueError("preprocessing.iterative_refit.regions must be an object.")
        for region_id, requests in regions.items():
            _a_text(region_id, "preprocessing.iterative_refit.regions.key")
            request_rows = _closed_sequence(
                requests,
                f"preprocessing.iterative_refit.regions.{region_id}",
            )
            for request_index, request in enumerate(request_rows):
                request_data = _a_closed(
                    request,
                    f"preprocessing.iterative_refit.regions.{region_id}[{request_index}]",
                    frozenset({
                        "bounds_cm1", "candidate_ids", "requested_max_rounds",
                        "requested_from", "attempts",
                    }),
                )
                request_bounds = _closed_sequence(
                    request_data["bounds_cm1"],
                    f"preprocessing.iterative_refit.regions.{region_id}[{request_index}].bounds_cm1",
                )
                if len(request_bounds) != 2:
                    raise ValueError("iterative_refit request bounds are invalid.")
                for bound_index, bound in enumerate(request_bounds):
                    _validate_finite_real(
                        bound,
                        f"iterative_refit request bounds[{bound_index}]",
                    )
                candidate_ids = _closed_sequence(
                    request_data["candidate_ids"],
                    f"preprocessing.iterative_refit.regions.{region_id}[{request_index}].candidate_ids",
                )
                if any(not isinstance(item, str) or not item.strip() for item in candidate_ids):
                    raise ValueError("iterative_refit request candidate IDs are invalid.")
                _a_count(
                    request_data["requested_max_rounds"],
                    f"iterative_refit request requested_max_rounds",
                    minimum=1,
                )
                requested_from = _a_closed(
                    request_data["requested_from"],
                    f"iterative_refit request requested_from",
                    frozenset({"assessment_input_sha256", "rejection_reasons"}),
                )
                _a_sha256(
                    requested_from["assessment_input_sha256"],
                    "iterative_refit request assessment_input_sha256",
                )
                rejection_reasons = requested_from["rejection_reasons"]
                if not isinstance(rejection_reasons, Mapping):
                    raise ValueError("iterative_refit rejection_reasons must be an object.")
                for choice_id, reasons in rejection_reasons.items():
                    _a_text(choice_id, "iterative_refit rejection reason choice ID")
                    reason_rows = _closed_sequence(
                        reasons,
                        f"iterative_refit rejection_reasons.{choice_id}",
                    )
                    if any(not isinstance(reason, str) or not reason.strip() for reason in reason_rows):
                        raise ValueError("iterative_refit rejection reasons are invalid.")
                attempts = _closed_sequence(
                    request_data["attempts"],
                    f"iterative_refit request attempts",
                )
                for attempt_index, attempt in enumerate(attempts):
                    attempt_data = _a_closed(
                        attempt,
                        f"iterative_refit request attempts[{attempt_index}]",
                        frozenset({
                            "attempt", "assessment_input_sha256", "status",
                            "outcome", "alternatives",
                        }),
                    )
                    _a_count(
                        attempt_data["attempt"],
                        "iterative_refit attempt number",
                        minimum=1,
                    )
                    _a_sha256(
                        attempt_data["assessment_input_sha256"],
                        "iterative_refit attempt assessment_input_sha256",
                    )
                    _a_text(attempt_data["status"], "iterative_refit attempt status")
                    _a_text(attempt_data["outcome"], "iterative_refit attempt outcome")
                    alternatives = _closed_sequence(
                        attempt_data["alternatives"],
                        "iterative_refit attempt alternatives",
                    )
                    for alternative_index, alternative in enumerate(alternatives):
                        alternative_data = _a_closed(
                            alternative,
                            f"iterative_refit alternative[{alternative_index}]",
                            frozenset({
                                "choice_id", "fit_status", "eligible",
                                "rejection_reasons", "matrices",
                            }),
                        )
                        _a_text(alternative_data["choice_id"], "iterative_refit alternative choice_id")
                        _a_text(alternative_data["fit_status"], "iterative_refit alternative fit_status")
                        if type(alternative_data["eligible"]) is not bool:
                            raise ValueError("iterative_refit alternative eligible must be boolean.")
                        reasons = _closed_sequence(
                            alternative_data["rejection_reasons"],
                            "iterative_refit alternative rejection_reasons",
                        )
                        if any(not isinstance(reason, str) or not reason.strip() for reason in reasons):
                            raise ValueError("iterative_refit alternative rejection reasons are invalid.")
                        matrices = _closed_sequence(
                            alternative_data["matrices"],
                            "iterative_refit alternative matrices",
                        )
                        for matrix_index, matrix in enumerate(matrices):
                            matrix_data = _a_closed(
                                matrix,
                                f"iterative_refit matrix[{matrix_index}]",
                                frozenset({
                                    "matrix_id", "optimization_rounds",
                                    "optimization_termination", "round_history",
                                }),
                            )
                            _a_sha256(matrix_data["matrix_id"], "iterative_refit matrix_id")
                            if matrix_data["optimization_rounds"] is not None:
                                _a_count(
                                    matrix_data["optimization_rounds"],
                                    "iterative_refit optimization_rounds",
                                    minimum=1,
                                )
                            if matrix_data["optimization_termination"] is not None:
                                _a_text(
                                    matrix_data["optimization_termination"],
                                    "iterative_refit optimization_termination",
                                )
                            if not isinstance(matrix_data["round_history"], list):
                                raise ValueError("iterative_refit round_history must be an array.")
                            _validate_finite_json(
                                matrix_data["round_history"],
                                "iterative_refit round_history",
                            )
    if isinstance(payload.get("baseline_review"), Mapping):
        unknown_baseline = set(payload["baseline_review"]) - {"from", "to", "profile_sha256"}
        if unknown_baseline:
            raise ValueError(
                "preprocessing.baseline_review has unsupported field: "
                f"{sorted(unknown_baseline)[0]}."
            )
        baseline_review = payload["baseline_review"]
        _a_text(baseline_review["from"], "preprocessing.baseline_review.from")
        _a_text(baseline_review["to"], "preprocessing.baseline_review.to")
        _a_sha256(
            baseline_review["profile_sha256"],
            "preprocessing.baseline_review.profile_sha256",
        )
    if "legacy_requested_region" in payload:
        requested_region = _a_closed(
            payload["legacy_requested_region"],
            "preprocessing.legacy_requested_region",
            frozenset({"bounds_cm1", "roi_mode"}),
        )
        bounds = _closed_sequence(
            requested_region["bounds_cm1"],
            "preprocessing.legacy_requested_region.bounds_cm1",
        )
        if len(bounds) != 2:
            raise ValueError("preprocessing.legacy_requested_region.bounds_cm1 is invalid.")
        for index, bound in enumerate(bounds):
            _validate_finite_real(
                bound,
                f"preprocessing.legacy_requested_region.bounds_cm1[{index}]",
            )
        if requested_region["roi_mode"] not in {"fixed", "explicit"}:
            raise ValueError("preprocessing.legacy_requested_region.roi_mode is unsupported.")
    if "legacy_requested_choice" in payload:
        requested_choice = payload["legacy_requested_choice"]
        if requested_choice is not None:
            requested_choice = _a_closed(
                requested_choice,
                "preprocessing.legacy_requested_choice",
                frozenset({"component_count"}),
            )
            _a_count(
                requested_choice["component_count"],
                "preprocessing.legacy_requested_choice.component_count",
                minimum=1,
            )
    if isinstance(payload.get("assessment_policy"), Mapping):
        unknown_assessment = set(payload["assessment_policy"]) - {
            "schema", "strategy", "optimization_max_rounds", "record_ids",
            "record_count", "alternative_count", "alternatives_by_region",
            "assessment_fit_attempts", "final_fit_attempts",
            "assessment_fit_maxfev", "assessment_fit_tolerance",
            "final_fit_maxfev", "final_fit_tolerance",
            "planned_optimizer_calls", "completed_work_units",
        }
        if unknown_assessment:
            raise ValueError(
                "preprocessing.assessment_policy has unsupported field: "
                f"{sorted(unknown_assessment)[0]}."
            )
    if scientific_only:
        scientific = {
            key: payload[key]
            for key in _A_RESULT_PREPROCESSING_FIELDS
            if key in payload
        }
        if "candidate_window" in payload:
            scientific["candidate_window"] = {
                key: payload["candidate_window"][key]
                for key in ("policy", "range_cm1", "source_discovery_range_cm1")
            }
        execution = payload.get("discovery_execution")
        if "discovery_execution" in payload and not isinstance(execution, Mapping):
            raise ValueError("preprocessing.discovery_execution must be an object.")
        if isinstance(execution, Mapping):
            execution_keys = (
                "schema", "signal_policy", "normalization",
                "processing_order", "detection_configuration",
            )
            scientific["discovery_execution"] = {
                key: _a_plain(execution[key], f"preprocessing.discovery_execution.{key}")
                for key in execution_keys
                if key in execution
            }
        iterative = payload.get("iterative_refit")
        if "iterative_refit" in payload and not isinstance(iterative, Mapping):
            raise ValueError("preprocessing.iterative_refit must be an object.")
        if isinstance(iterative, Mapping):
            scientific["iterative_refit"] = {
                key: _a_plain(iterative[key], f"preprocessing.iterative_refit.{key}")
                for key in ("schema", "policy")
                if key in iterative
            }
        baseline_review = payload.get("baseline_review")
        if "baseline_review" in payload and not isinstance(baseline_review, Mapping):
            raise ValueError("preprocessing.baseline_review must be an object.")
        if isinstance(baseline_review, Mapping):
            scientific["baseline_review"] = {
                key: _a_plain(baseline_review[key], f"preprocessing.baseline_review.{key}")
                for key in ("to", "profile_sha256")
                if key in baseline_review
            }
        assessment = payload.get("assessment_policy")
        if "assessment_policy" in payload and not isinstance(assessment, Mapping):
            raise ValueError("preprocessing.assessment_policy must be an object.")
        if isinstance(assessment, Mapping):
            scientific["assessment_policy"] = {
                key: _a_plain(assessment[key], f"preprocessing.assessment_policy.{key}")
                for key in (
                    "schema", "strategy", "optimization_max_rounds",
                    "record_count", "alternative_count",
                    "assessment_fit_attempts", "final_fit_attempts",
                    "assessment_fit_maxfev", "assessment_fit_tolerance",
                    "final_fit_maxfev", "final_fit_tolerance",
                )
                if key in assessment
            }
        return scientific
    return payload


def _a_fit_payload(fit: object, location: str) -> dict[str, object]:
    if not is_dataclass(fit):
        raise TypeError(f"{location} must be a typed fit.")
    components = [_a_plain(item, f"{location}.components[{index}]") for index, item in enumerate(fit.components)]
    metrics = {
        name: _a_scalar(getattr(fit, name), f"{location}.{name}", missing_reason=f"{name}_unavailable")
        for name in (
            "rmse", "r2_like", "reduced_chi2", "neg2_log_likelihood",
            "aic", "aicc", "bic", "background_score",
        )
    }
    model_family = _a_text(fit.model_family, f"{location}.model_family")
    if model_family not in _SUPPORTED_MODEL_FAMILIES:
        raise ValueError(f"{location}.model_family is unsupported.")
    if type(fit.success) is not bool:
        raise TypeError(f"{location}.success must be boolean.")
    if type(fit.is_voltage_applied) is not bool:
        raise TypeError(f"{location}.is_voltage_applied must be boolean.")
    if not isinstance(fit.voltage_label, str):
        raise TypeError(f"{location}.voltage_label must be a string.")
    return {
        "record_id": _a_text(fit.filepath, f"{location}.record_id"),
        "region_id": _a_text(fit.region_id, f"{location}.region_id"),
        "region_bounds_cm1": _a_plain(fit.region_bounds_cm1, f"{location}.region_bounds_cm1"),
        "model_family": model_family,
        "components": components,
        "parameter_order": _a_plain(fit.parameter_order, f"{location}.parameter_order"),
        "success": fit.success,
        "error": None if fit.error is None else _a_text(fit.error, f"{location}.error"),
        "voltage": _a_scalar(fit.voltage, f"{location}.voltage", missing_reason="fit_voltage_unavailable"),
        "voltage_label": fit.voltage_label,
        "is_voltage_applied": fit.is_voltage_applied,
        "fit_strategy": _a_text(fit.fit_strategy, f"{location}.fit_strategy"),
        "global_fit_id": None if fit.global_fit_id is None else _a_text(fit.global_fit_id, f"{location}.global_fit_id"),
        "metrics": metrics,
        "numeric_arrays": {
            name: _a_array(
                getattr(fit, name),
                f"{location}.{name}",
                missing_reason=f"{name}_unavailable",
            )
            for name in (
                "covariance", "x_roi", "y_roi", "fitted_y", "x_corrected",
                "y_corrected", "sigma", "fit_mask", "baseline",
            )
        },
    }


def _a_covariance_payload(value: object | None, location: str) -> dict[str, object] | None:
    if value is None:
        return {
            "values": None,
            "order": [],
            "source": None,
            "interval_type": None,
            "availability": "unavailable",
            "reason": "correlated_covariance_unavailable",
        }
    return {
        "values": _a_array(value.values, f"{location}.values", missing_reason="covariance_unavailable"),
        "order": [_a_plain(item, f"{location}.order[{index}]") for index, item in enumerate(value.order)],
        "source": _a_text(value.source, f"{location}.source"),
        "interval_type": _a_text(value.interval_type, f"{location}.interval_type")
        if hasattr(value, "interval_type") else None,
        "availability": "available",
        "reason": None,
    }


def _a_region_payload(region_result: object, location: str) -> dict[str, object]:
    region = region_result.region
    decision = region_result.final_decision
    choice = decision.choice
    return {
        "region_id": _a_text(region.region_id, f"{location}.region_id"),
        "bounds_cm1": _a_plain(region.bounds_cm1, f"{location}.bounds_cm1"),
        "candidate_ids": _a_plain(region.candidate_ids, f"{location}.candidate_ids"),
        "model": {
            "family": _a_text(choice.family, f"{location}.model.family"),
            "component_count": _a_count(choice.component_count, f"{location}.model.component_count", minimum=1),
            "decision_status": _require_locked_status(
                region_result.recommendation.status,
                f"{location}.model.decision_status",
                (_V2_DECISION_STATUSES if _a_plain(region_result.recommendation.status, location)
                 in _V2_DECISION_STATUSES else _DECISION_STATUSES),
            ),
        },
        "fits": [
            _a_fit_payload(fit, f"{location}.fits[{index}]")
            for index, fit in enumerate(region_result.fits)
        ],
        "spot_slopes": [_a_plain(item, f"{location}.spot_slopes[{index}]") for index, item in enumerate(region_result.spot_slopes)],
        "aggregate_slopes": [_a_plain(item, f"{location}.aggregate_slopes[{index}]") for index, item in enumerate(region_result.aggregate_slopes)],
        "slope_covariance": _a_covariance_payload(region_result.slope_covariance, f"{location}.slope_covariance"),
    }


def _a_context_payload(result: AnalysisResult) -> dict[str, object]:
    payload = _a_plain(result.producer_context, "producer_context")
    if not isinstance(payload, dict):
        raise ValueError("A reference requires producer_context captured at production.")
    _a_validate_context_payload(payload, "producer_context")
    return payload


def _a_input_admission_payload(result: AnalysisResult) -> dict[str, object]:
    ledger = result.input_admission
    if ledger is None:
        raise ValueError("A reference requires a complete input admission ledger.")
    if not isinstance(ledger, AdmissionLedgerSnapshot):
        raise TypeError("A result input_admission must be an AdmissionLedgerSnapshot.")
    admitted = [
        {
            "record_id": item.record_id,
            "binding": _a_binding_payload(
                item.binding,
                f"input_admission.admitted[{index}].binding",
            ),
        }
        for index, item in enumerate(ledger.admitted)
    ]
    excluded = [
        {
            "record_id": item.record_id,
            "reason": item.reason,
        }
        for item in ledger.excluded
    ]
    return {
        "schema_version": ledger.schema_version,
        "discovered_record_ids": list(ledger.discovered_record_ids),
        "admitted": admitted,
        "excluded": excluded,
        "selected_record_ids": list(ledger.selected_record_ids),
    }


def _a_validate_context_payload(value: object, location: str) -> Mapping[str, object]:
    payload = _a_closed(value, location, frozenset({
        "schema", "producer_policy_version", "native_content_schema",
        "source_record_ids", "source_bindings", "profile_sha256",
        "profile_source_kind", "profile_base_id",
    }))
    if payload["schema"] != _A_PRODUCER_CONTEXT_SCHEMA:
        raise ValueError(f"{location}.schema is unsupported.")
    if payload["producer_policy_version"] not in {
        _LEGACY_A_PRODUCER_POLICY_VERSION, SERS_A_PRODUCER_POLICY_VERSION,
    }:
        raise ValueError(f"{location}.producer_policy_version is unsupported.")
    if payload["native_content_schema"] != SPECTRAL_RECORD_CONTENT_SCHEMA:
        raise ValueError(f"{location}.native_content_schema is unsupported.")
    ids = payload["source_record_ids"]
    if not isinstance(ids, list) or any(
        not isinstance(item, str) or not item for item in ids
    ):
        raise ValueError(f"{location}.source_record_ids must be an ordered string array.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{location}.source_record_ids must be unique.")
    bindings = payload["source_bindings"]
    if not isinstance(bindings, list) or len(bindings) != len(ids):
        raise ValueError(f"{location}.source_bindings must match source_record_ids.")
    binding_keys = frozenset({
        "record_id", "raw_bytes_sha256", "raw_byte_length",
        "native_content_schema", "native_content_sha256",
    })
    for index, binding in enumerate(bindings):
        data = _a_closed(binding, f"{location}.source_bindings[{index}]", binding_keys)
        if data["record_id"] != ids[index]:
            raise ValueError(f"{location} source binding order is stale.")
        if data["raw_bytes_sha256"] is not None:
            _a_sha256(
                data["raw_bytes_sha256"],
                f"{location}.source_bindings[{index}].raw_bytes_sha256",
            )
            _a_count(
                data["raw_byte_length"],
                f"{location}.source_bindings[{index}].raw_byte_length",
            )
            _a_text(
                data["native_content_schema"],
                f"{location}.source_bindings[{index}].native_content_schema",
            )
            if data["native_content_schema"] != SPECTRAL_RECORD_CONTENT_SCHEMA:
                raise ValueError(
                    f"{location}.source_bindings[{index}].native_content_schema is unsupported."
                )
            _a_sha256(
                data["native_content_sha256"],
                f"{location}.source_bindings[{index}].native_content_sha256",
            )
        elif any(
            data[key] is not None
            for key in ("raw_byte_length", "native_content_schema", "native_content_sha256")
        ):
            raise ValueError(f"{location} contains a partial source binding.")
    _a_sha256(payload["profile_sha256"], f"{location}.profile_sha256")
    _a_text(payload["profile_source_kind"], f"{location}.profile_source_kind")
    _a_text(payload["profile_base_id"], f"{location}.profile_base_id")
    return payload


def _a_validate_input_admission_payload(
    value: object,
    location: str,
) -> Mapping[str, object]:
    payload = _a_closed(
        value,
        location,
        frozenset({
            "schema_version",
            "discovered_record_ids",
            "admitted",
            "excluded",
            "selected_record_ids",
        }),
    )
    if payload["schema_version"] != "sers-a-admission-ledger/v1":
        raise ValueError(f"{location}.schema_version is unsupported.")
    discovered = _closed_sequence(
        payload["discovered_record_ids"],
        f"{location}.discovered_record_ids",
    )
    if not discovered or any(
        not isinstance(item, str) or not item.strip() for item in discovered
    ):
        raise ValueError(f"{location}.discovered_record_ids is invalid.")
    if len(set(discovered)) != len(discovered):
        raise ValueError(f"{location}.discovered_record_ids must be unique.")
    admitted_rows = _closed_sequence(payload["admitted"], f"{location}.admitted")
    excluded_rows = _closed_sequence(payload["excluded"], f"{location}.excluded")
    selected = _closed_sequence(
        payload["selected_record_ids"],
        f"{location}.selected_record_ids",
    )
    if any(not isinstance(item, str) or not item.strip() for item in selected):
        raise ValueError(f"{location}.selected_record_ids is invalid.")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{location}.selected_record_ids must be unique.")
    admitted_ids: list[str] = []
    admitted_bindings: dict[str, Mapping[str, object]] = {}
    binding_keys = frozenset({
        "record_id",
        "raw_bytes_sha256",
        "raw_byte_length",
        "native_content_schema",
        "native_content_sha256",
    })
    for index, row in enumerate(admitted_rows):
        data = _a_closed(
            row,
            f"{location}.admitted[{index}]",
            frozenset({"record_id", "binding"}),
        )
        record_id = _a_text(data["record_id"], f"{location}.admitted[{index}].record_id")
        if record_id in admitted_bindings:
            raise ValueError(f"{location}.admitted has duplicate record IDs.")
        binding = _a_closed(
            data["binding"],
            f"{location}.admitted[{index}].binding",
            binding_keys,
        )
        if binding["record_id"] != record_id:
            raise ValueError(f"{location}.admitted[{index}] binding ID differs.")
        _a_sha256(
            binding["raw_bytes_sha256"],
            f"{location}.admitted[{index}].binding.raw_bytes_sha256",
        )
        _a_count(
            binding["raw_byte_length"],
            f"{location}.admitted[{index}].binding.raw_byte_length",
        )
        if binding["native_content_schema"] != SPECTRAL_RECORD_CONTENT_SCHEMA:
            raise ValueError(f"{location}.admitted[{index}] native schema is unsupported.")
        _a_sha256(
            binding["native_content_sha256"],
            f"{location}.admitted[{index}].binding.native_content_sha256",
        )
        admitted_ids.append(record_id)
        admitted_bindings[record_id] = binding
    excluded_ids: list[str] = []
    for index, row in enumerate(excluded_rows):
        data = _a_closed(
            row,
            f"{location}.excluded[{index}]",
            frozenset({"record_id", "reason"}),
        )
        record_id = _a_text(data["record_id"], f"{location}.excluded[{index}].record_id")
        _a_text(data["reason"], f"{location}.excluded[{index}].reason")
        if record_id in excluded_ids:
            raise ValueError(f"{location}.excluded has duplicate record IDs.")
        excluded_ids.append(record_id)
        if record_id in admitted_bindings:
            raise ValueError(f"{location} admitted and excluded IDs overlap.")
    if set(admitted_ids) | set(excluded_ids) != set(discovered):
        raise ValueError(f"{location} does not cover every discovered source.")
    order = {record_id: index for index, record_id in enumerate(discovered)}
    if tuple(sorted(admitted_ids, key=order.__getitem__)) != tuple(admitted_ids):
        raise ValueError(f"{location}.admitted order differs from discovery order.")
    if tuple(sorted(excluded_ids, key=order.__getitem__)) != tuple(excluded_ids):
        raise ValueError(f"{location}.excluded order differs from discovery order.")
    if set(selected) - set(admitted_ids):
        raise ValueError(f"{location}.selected_record_ids contains an excluded source.")
    return payload


def _a_validate_context_ledger_equality(
    context: Mapping[str, object],
    ledger: Mapping[str, object],
    location: str,
) -> None:
    selected = tuple(ledger["selected_record_ids"])
    context_ids = tuple(context["source_record_ids"])
    if context_ids != selected:
        raise ValueError(f"{location} context source IDs differ from selected intake IDs.")
    by_id = {
        row["record_id"]: row["binding"]
        for row in ledger["admitted"]
    }
    for index, binding in enumerate(context["source_bindings"]):
        if binding["raw_bytes_sha256"] is None:
            raise ValueError(f"{location} selected source binding is missing.")
        expected = by_id.get(binding["record_id"])
        if expected is None or binding != expected:
            raise ValueError(
                f"{location} selected context binding differs from intake ledger "
                f"at index {index}."
            )


def _a_canonical_equal(left: object, right: object) -> bool:
    return _types_canonical_json_bytes(left) == _types_canonical_json_bytes(right)


def _a_validate_bundle_links(
    result: Mapping[str, object],
    evidence: Mapping[str, object],
) -> None:
    """Cross-check duplicated producer/scientific fields in a portable pair."""
    if result.get("schema") != SERS_A_RESULT_PROJECTION_SCHEMA:
        raise ValueError("A bundle result projection schema is unsupported.")
    if evidence.get("schema") != SERS_A_EVIDENCE_PROJECTION_SCHEMA:
        raise ValueError("A bundle evidence projection schema is unsupported.")
    if not _a_canonical_equal(
        result["producer_context"],
        evidence["producer_context"],
    ):
        raise ValueError("A bundle producer context differs between result and evidence.")
    evidence_ledger = evidence["input_admission"]
    result_selected = tuple(result["selected_record_ids"])
    evidence_selected = tuple(evidence_ledger["selected_record_ids"])
    if result_selected != evidence_selected:
        raise ValueError("A bundle selected IDs differ between result and evidence.")

    result_sources = _closed_sequence(result["source_records"], "A bundle result source_records")
    evidence_sources = _closed_sequence(
        evidence["source_admission"],
        "A bundle evidence source_admission",
    )
    if len(result_sources) != len(evidence_sources):
        raise ValueError("A bundle source admission coverage differs.")
    for index, (result_row, evidence_row) in enumerate(
        zip(result_sources, evidence_sources, strict=True)
    ):
        if result_row["record_id"] != evidence_row["record_id"]:
            raise ValueError(f"A bundle source order differs at index {index}.")
        if not _a_canonical_equal(
            result_row["admission_binding"],
            {
                key: evidence_row[key]
                for key in (
                    "record_id",
                    "raw_bytes_sha256",
                    "raw_byte_length",
                    "native_content_schema",
                    "native_content_sha256",
                )
            },
        ):
            raise ValueError(f"A bundle source binding differs at index {index}.")
        if not _a_canonical_equal(
            result_row["metadata"],
            evidence_row["metadata_projection"],
        ):
            raise ValueError(f"A bundle native metadata differs at index {index}.")

    plan = evidence["plan"]
    if not _a_canonical_equal(result["effective_profile"], plan["acquisition_profile"]):
        raise ValueError("A bundle effective profile differs from evidence plan.")
    evidence_scientific_preprocessing = _a_preprocessing_payload(
        evidence["preprocessing"],
        scientific_only=True,
    )
    if not _a_canonical_equal(
        result["preprocessing"],
        evidence_scientific_preprocessing,
    ):
        raise ValueError("A bundle scientific preprocessing differs.")

    result_regions = _closed_sequence(result["regions"], "A bundle result regions")
    plan_regions = _closed_sequence(
        plan["selected_regions"],
        "A bundle evidence plan selected_regions",
    )
    if len(result_regions) != len(plan_regions):
        raise ValueError("A bundle selected-region coverage differs.")
    decisions = {
        item["region_id"]: item
        for item in _closed_sequence(
            plan["final_decisions"],
            "A bundle evidence plan final_decisions",
        )
    }
    if len(decisions) != len(plan["final_decisions"]):
        raise ValueError("A bundle evidence plan has duplicate final decisions.")
    recommendations = {
        item["region_id"]: item
        for item in _closed_sequence(
            plan["recommendations"], "A bundle evidence plan recommendations",
        )
    }
    if len(recommendations) != len(plan["recommendations"]):
        raise ValueError("A bundle evidence plan has duplicate recommendations.")
    if set(recommendations) != {region["region_id"] for region in plan_regions}:
        raise ValueError("A bundle evidence plan recommendation coverage differs.")
    for index, (result_region, plan_region) in enumerate(
        zip(result_regions, plan_regions, strict=True)
    ):
        if result_region["region_id"] != plan_region["region_id"]:
            raise ValueError(f"A bundle region ID differs at index {index}.")
        if not _a_canonical_equal(
            result_region["bounds_cm1"],
            plan_region["bounds_cm1"],
        ):
            raise ValueError(f"A bundle region bounds differ at index {index}.")
        if tuple(result_region["candidate_ids"]) != tuple(plan_region["candidate_ids"]):
            raise ValueError(f"A bundle candidate IDs differ at index {index}.")
        decision = decisions.get(result_region["region_id"])
        if decision is None:
            raise ValueError(
                f"A bundle evidence plan lacks final decision for {result_region['region_id']}."
            )
        choice = decision["choice"]
        model = result_region["model"]
        if recommendations[result_region["region_id"]]["status"] != model["decision_status"]:
            raise ValueError(
                f"A bundle decision status differs for {result_region['region_id']}."
            )
        if (
            choice["family"] != model["family"]
            or choice["component_count"] != model["component_count"]
        ):
            raise ValueError(
                f"A bundle model decision differs for {result_region['region_id']}."
            )


def _a_validate_diagnostics_payload(
    value: object,
    location: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be an object.")
    unknown = set(value) - _A_DIAGNOSTIC_FIELDS
    if unknown:
        raise ValueError(f"{location} has unsupported field: {sorted(unknown)[0]}.")
    if "final_optimization_audit" in value:
        _a_validate_optimization_audit(
            value["final_optimization_audit"], f"{location}.final_optimization_audit", "final",
        )
    for key in ("record_count", "region_count", "fit_count", "success_count"):
        if key in value:
            _a_count(value[key], f"{location}.{key}")
    for key in ("profile_id", "profile_source_kind", "profile_base_id", "lifecycle", "normalization", "region_suggestion_empty_reason"):
        if key in value and value[key] is not None:
            _a_text(value[key], f"{location}.{key}")
    for key in ("profile_sha256", "plan_content_sha256"):
        if key in value:
            _a_sha256(value[key], f"{location}.{key}")
    for key in ("despike_enabled", "endpoint_leveling_enabled"):
        if key in value and type(value[key]) is not bool:
            raise ValueError(f"{location}.{key} must be boolean.")
    if "endpoint_leveling_fraction" in value:
        _validate_finite_real(
            value["endpoint_leveling_fraction"],
            f"{location}.endpoint_leveling_fraction",
        )
    if "execution_timing_seconds" in value:
        timings = value["execution_timing_seconds"]
        if not isinstance(timings, Mapping):
            raise ValueError(f"{location}.execution_timing_seconds must be an object.")
        for key, timing in timings.items():
            _a_text(key, f"{location}.execution_timing_seconds.key")
            _validate_finite_real(timing, f"{location}.execution_timing_seconds.{key}")
    if "final_optimizer" in value:
        optimizer = _a_closed(
            value["final_optimizer"],
            f"{location}.final_optimizer",
            frozenset({
                "fit_attempts", "fit_maxfev", "fit_tolerance",
                "assessment_digest_reused",
            }),
        )
        _a_count(optimizer["fit_attempts"], f"{location}.final_optimizer.fit_attempts")
        _a_count(optimizer["fit_maxfev"], f"{location}.final_optimizer.fit_maxfev")
        _validate_finite_real(
            optimizer["fit_tolerance"],
            f"{location}.final_optimizer.fit_tolerance",
        )
        if type(optimizer["assessment_digest_reused"]) is not bool:
            raise ValueError(f"{location}.final_optimizer.assessment_digest_reused must be boolean.")
    if "assessment_policy" in value:
        assessment = _a_closed(
            value["assessment_policy"],
            f"{location}.assessment_policy",
            frozenset({
                "schema", "strategy", "optimization_max_rounds",
                "record_ids", "record_count", "alternative_count",
                "alternatives_by_region", "assessment_fit_attempts",
                "final_fit_attempts", "assessment_fit_maxfev",
                "assessment_fit_tolerance", "final_fit_maxfev",
                "final_fit_tolerance", "planned_optimizer_calls",
                "completed_work_units",
            }),
        )
        _a_text(assessment["schema"], f"{location}.assessment_policy.schema")
        _a_text(assessment["strategy"], f"{location}.assessment_policy.strategy")
        for key in (
            "optimization_max_rounds", "record_count",
            "assessment_fit_attempts", "final_fit_attempts",
            "assessment_fit_maxfev", "final_fit_maxfev",
            "planned_optimizer_calls", "completed_work_units",
        ):
            _a_count(assessment[key], f"{location}.assessment_policy.{key}")
        for key in ("assessment_fit_tolerance", "final_fit_tolerance"):
            _validate_finite_real(
                assessment[key],
                f"{location}.assessment_policy.{key}",
            )
        if assessment["alternative_count"] is not None:
            _a_count(assessment["alternative_count"], f"{location}.assessment_policy.alternative_count")
        record_ids = _closed_sequence(
            assessment["record_ids"],
            f"{location}.assessment_policy.record_ids",
        )
        if any(not isinstance(item, str) or not item for item in record_ids):
            raise ValueError(f"{location}.assessment_policy.record_ids is invalid.")
    if "discovery_plot_evidence" in value:
        rows = _closed_sequence(
            value["discovery_plot_evidence"],
            f"{location}.discovery_plot_evidence",
        )
        for index, row in enumerate(rows):
            data = _a_closed(
                row,
                f"{location}.discovery_plot_evidence[{index}]",
                frozenset({"record_id", "x", "corrected"}),
            )
            _a_text(data["record_id"], f"{location}.discovery_plot_evidence[{index}].record_id")
            _a_validate_array(
                {
                    "dtype": "float64",
                    "shape": list(np.asarray(data["x"]).shape),
                    "order": "C",
                    "values": data["x"],
                    "availability": "available",
                    "reason": None,
                },
                f"{location}.discovery_plot_evidence[{index}].x",
            )
            _a_validate_array(
                {
                    "dtype": "float64",
                    "shape": list(np.asarray(data["corrected"]).shape),
                    "order": "C",
                    "values": data["corrected"],
                    "availability": "available",
                    "reason": None,
                },
                f"{location}.discovery_plot_evidence[{index}].corrected",
            )
    return value


def _a_source_records(result: AnalysisResult, context: Mapping[str, object]) -> tuple[SpectralRecord, ...]:
    records = tuple(result.source_records) if result.source_records else tuple(result.raw_records)
    if not records:
        raise ValueError("A reference requires at least one original source record.")
    expected_ids = tuple(context["source_record_ids"])
    actual_ids = tuple(record.filepath for record in records)
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("A reference source records contain duplicate IDs.")
    if actual_ids != expected_ids:
        raise ValueError("Producer context source record order does not match the result.")
    for index, record in enumerate(records):
        binding = record.admission_binding
        if binding is None:
            raise ValueError(f"source_records[{index}] lacks an admission binding.")
        verify_record_admission_binding(record)
        context_binding = context["source_bindings"][index]
        actual_binding = _a_binding_payload(binding, f"source_records[{index}].admission_binding")
        if actual_binding != context_binding:
            raise ValueError("Producer context source binding is stale.")
    return records


def _a_result_projection(result: AnalysisResult) -> dict[str, object]:
    if not isinstance(result, AnalysisResult):
        raise TypeError("A result reference requires an AnalysisResult.")
    if result.plan is None or not result.region_results:
        raise ValueError("A result reference requires a resolved scientific result.")
    context = _a_context_payload(result)
    ledger = _a_input_admission_payload(result)
    _a_validate_input_admission_payload(ledger, "input_admission")
    _a_validate_context_ledger_equality(context, ledger, "producer_context")
    sources = _a_source_records(result, context)
    working = tuple(result.records)
    if not working:
        raise ValueError("A result reference requires retained working records.")
    source_ids = {record.filepath for record in sources}
    working_payload: list[dict[str, object]] = []
    for index, record in enumerate(working):
        if record.admission_binding is not None:
            # Direct working records retain the source binding only when native values
            # are unchanged; preprocessing replacements intentionally do not.
            if record.filepath in source_ids and np.array_equal(
                record.wavenumbers,
                next(source for source in sources if source.filepath == record.filepath).wavenumbers,
            ) and np.array_equal(
                record.intensities,
                next(source for source in sources if source.filepath == record.filepath).intensities,
            ):
                verify_record_admission_binding(record)
        elif not result.source_records:
            raise ValueError(f"working_records[{index}] is unbound and has no source lineage.")
        working_payload.append(_a_record_payload(
            record,
            f"working_records[{index}]",
            require_binding=False,
            include_binding=False,
        ))
    plan = result.plan
    preprocessing_all = _a_preprocessing_payload(plan.preprocessing_provenance)
    preprocessing = _a_preprocessing_payload(
        plan.preprocessing_provenance,
        scientific_only=True,
    )
    _a_validate_profile_context(plan.acquisition_profile, preprocessing_all, context)
    return {
        "schema": SERS_A_RESULT_PROJECTION_SCHEMA,
        "producer_context": context,
        "selected_record_ids": list(ledger["selected_record_ids"]),
        "source_records": [
            _a_record_payload(record, f"source_records[{index}]", require_binding=True)
            for index, record in enumerate(sources)
        ],
        "working_records": working_payload,
        "effective_profile": _a_profile_payload(plan.acquisition_profile),
        "preprocessing": preprocessing,
        "regions": [
            _a_region_payload(region, f"regions[{index}]")
            for index, region in enumerate(result.region_results)
        ],
    }


def _a_audit_payload(audit: Mapping[str, object] | None) -> dict[str, object]:
    if audit is None:
        return {"schema": "sers-a-audit/v1", "entries": []}
    payload = _a_plain(audit, "audit")
    if not isinstance(payload, dict):
        raise ValueError("audit must be an object.")
    _a_closed(payload, "audit", frozenset({"schema", "entries"}))
    if payload["schema"] != "sers-a-audit/v1" or payload["entries"] != []:
        raise ValueError(
            "audit currently accepts only the empty sers-a-audit/v1 registry."
        )
    return payload


def _a_evidence_projection(result: AnalysisResult, result_ref: AReference, audit: Mapping[str, object] | None) -> dict[str, object]:
    context = _a_context_payload(result)
    ledger = _a_input_admission_payload(result)
    _a_validate_input_admission_payload(ledger, "input_admission")
    _a_validate_context_ledger_equality(context, ledger, "producer_context")
    sources = _a_source_records(result, context)
    plan = result.plan
    assert plan is not None
    diagnostics = _a_plain(result.diagnostics, "diagnostics")
    _a_validate_diagnostics_payload(diagnostics, "diagnostics")
    plan_payload = _a_plain(plan, "plan")
    if plan.schema_version == 1:
        for recommendation in plan_payload["recommendations"]:
            recommendation.pop("warning_codes", None)
            recommendation.pop("warning_evidence", None)
            for assessment in recommendation["assessments"]:
                assessment.pop("warning_codes", None)
                assessment.pop("warning_evidence", None)
    return {
        "schema": SERS_A_EVIDENCE_PROJECTION_SCHEMA,
        "result_ref_sha256": result_ref.sha256,
        "producer_context": context,
        "input_admission": ledger,
        "source_admission": [
            {
                **_a_binding_payload(record.admission_binding, f"source_admission[{index}]"),
                "metadata_projection": {
                    key: _a_plain(record.metadata[key], f"source_admission[{index}].metadata_projection.{key}")
                    for key in NATIVE_CONTENT_METADATA_FIELDS
                    if key in record.metadata
                },
            }
            for index, record in enumerate(sources)
        ],
        "plan": plan_payload,
        "preprocessing": _a_preprocessing_payload(plan.preprocessing_provenance),
        "diagnostics": diagnostics,
        "audit": _a_audit_payload(audit),
    }


def build_a_result_reference(result: AnalysisResult) -> AReference:
    projection = _a_result_projection(result)
    return AReference(
        schema_version=SERS_A_RESULT_PROJECTION_SCHEMA,
        sha256=a_reference_sha256(SERS_A_RESULT_PROJECTION_SCHEMA, projection),
        projection=freeze_json_mapping(projection),
    )


def build_a_evidence_reference(
    result: AnalysisResult,
    *,
    audit: Mapping[str, object] | None = None,
    result_ref: AReference | None = None,
) -> AReference:
    scientific = result_ref or build_a_result_reference(result)
    if scientific.schema_version != SERS_A_RESULT_PROJECTION_SCHEMA:
        raise ValueError("result_ref must use the A result projection schema.")
    if result_ref is not None:
        current = build_a_result_reference(result)
        if scientific.sha256 != current.sha256:
            raise ValueError("result_ref does not match the current scientific result.")
    projection = _a_evidence_projection(result, scientific, audit)
    return AReference(
        schema_version=SERS_A_EVIDENCE_PROJECTION_SCHEMA,
        sha256=a_reference_sha256(SERS_A_EVIDENCE_PROJECTION_SCHEMA, projection),
        projection=freeze_json_mapping(projection),
    )


def build_a_references(
    result: AnalysisResult,
    *,
    audit: Mapping[str, object] | None = None,
) -> AReferenceBundle:
    result_ref = build_a_result_reference(result)
    return AReferenceBundle(
        result_ref=result_ref,
        evidence_ref=build_a_evidence_reference(result, audit=audit, result_ref=result_ref),
    )


def _a_projection_mapping(value: AReference | Mapping[str, object], expected: str) -> AReference:
    if isinstance(value, AReference):
        reference = value
    else:
        data = _a_closed(value, "A reference", frozenset({"schema_version", "sha256", "projection"}))
        if not isinstance(data["projection"], Mapping):
            raise ValueError("A reference projection must be an object.")
        reference = AReference(
            schema_version=data["schema_version"],
            sha256=data["sha256"],
            projection=freeze_json_mapping(data["projection"]),
        )
    if reference.schema_version != expected:
        raise ValueError("A reference uses the wrong projection schema.")
    return reference


def _a_validate_array(value: object, location: str) -> None:
    data = _a_closed(value, location, frozenset({
        "dtype", "shape", "order", "values", "availability", "reason",
    }))
    availability = data["availability"]
    if availability == "unavailable":
        if data["values"] is not None or data["dtype"] is not None or data["shape"] is not None or data["order"] is not None:
            raise ValueError(f"{location} has invalid unavailable array evidence.")
        _a_text(data["reason"], f"{location}.reason")
        return
    if availability != "available" or data["reason"] is not None:
        raise ValueError(f"{location} has invalid array availability.")
    if data["dtype"] not in {
        "bool", "bool_", "float16", "float32", "float64",
        "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
    }:
        raise ValueError(f"{location}.dtype is unsupported.")
    shape = data["shape"]
    if not isinstance(shape, list) or any(type(item) is not int or item < 0 for item in shape):
        raise ValueError(f"{location}.shape is invalid.")
    if data["order"] != "C":
        raise ValueError(f"{location}.order must be C.")
    values = _a_plain(data["values"], f"{location}.values")
    raw_array = np.asarray(values)
    expected_dtype = np.dtype(bool if data["dtype"] in {"bool", "bool_"} else data["dtype"])
    if expected_dtype.kind == "b" and raw_array.dtype.kind != "b":
        raise ValueError(f"{location}.values dtype does not match dtype.")
    try:
        array = np.asarray(values, dtype=expected_dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{location}.values dtype does not match dtype.") from exc
    if tuple(array.shape) != tuple(shape):
        raise ValueError(f"{location}.values shape does not match shape.")
    if array.dtype != expected_dtype:
        raise ValueError(f"{location}.values dtype does not match dtype.")
    if expected_dtype.kind != "b" and not np.all(np.isfinite(array)):
        raise ValueError(f"{location}.values contains a non-finite number.")


def _a_serialized_datetime(value: object, location: str) -> datetime | None:
    if value is None:
        return None
    text = _a_text(value, location)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{location} must be an ISO datetime.") from exc
    if parsed.isoformat() != text:
        raise ValueError(
            f"{location} must preserve datetime.isoformat() representation."
        )
    return parsed


def _a_validate_native_source_row(
    row: Mapping[str, object],
    location: str,
) -> None:
    x_data = _a_closed(
        row["wavenumbers"],
        f"{location}.wavenumbers",
        frozenset({
            "dtype", "shape", "order", "values", "availability", "reason",
        }),
    )
    y_data = _a_closed(
        row["intensities"],
        f"{location}.intensities",
        frozenset({
            "dtype", "shape", "order", "values", "availability", "reason",
        }),
    )
    _a_validate_array(x_data, f"{location}.wavenumbers")
    _a_validate_array(y_data, f"{location}.intensities")
    if x_data["availability"] != "available" or y_data["availability"] != "available":
        raise ValueError(f"{location} native arrays must be available.")
    if x_data["shape"] != y_data["shape"]:
        raise ValueError(f"{location} native arrays must have matching shapes.")
    shape = x_data["shape"]
    if not isinstance(shape, list) or len(shape) != 1 or shape[0] < 1:
        raise ValueError(f"{location} native arrays must be non-empty one-dimensional vectors.")
    expected_x_dtype = np.dtype(
        bool if x_data["dtype"] in {"bool", "bool_"} else x_data["dtype"]
    )
    expected_y_dtype = np.dtype(
        bool if y_data["dtype"] in {"bool", "bool_"} else y_data["dtype"]
    )
    x = np.asarray(x_data["values"], dtype=expected_x_dtype)
    y = np.asarray(y_data["values"], dtype=expected_y_dtype)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or not x.size:
        raise ValueError(f"{location} native arrays must be matching non-empty vectors.")
    if not np.issubdtype(x.dtype, np.number) or not np.issubdtype(y.dtype, np.number):
        raise ValueError(f"{location} native arrays must be numeric.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError(f"{location} native arrays must be finite.")
    voltage = _a_closed(
        row["voltage"],
        f"{location}.voltage",
        frozenset({"value", "availability", "reason"}),
    )
    if voltage["availability"] != "available" or voltage["reason"] is not None:
        raise ValueError(f"{location}.voltage must be available for native identity.")
    _validate_finite_real(voltage["value"], f"{location}.voltage.value")
    datetime_value = _a_serialized_datetime(row["datetime"], f"{location}.datetime")
    metadata = row["metadata"]
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{location}.metadata must be an object.")
    record = SpectralRecord(
        filepath=row["record_id"],
        datetime=datetime_value,
        voltage=float(voltage["value"]),
        suffix=row["suffix"],
        spot_folder=row["spot_folder"],
        spot_letter=row["spot_letter"],
        wavenumbers=x,
        intensities=y,
        metadata=dict(metadata),
    )
    binding = _a_closed(
        row["admission_binding"],
        f"{location}.admission_binding",
        frozenset({
            "record_id",
            "raw_bytes_sha256",
            "raw_byte_length",
            "native_content_schema",
            "native_content_sha256",
        }),
    )
    digest = native_record_content_sha256(record)
    if binding["native_content_sha256"] != digest:
        raise ValueError(f"{location} native content digest does not match its arrays.")


def _a_validate_optional_real(
    value: object,
    location: str,
    *,
    nonnegative: bool = False,
) -> None:
    if value is None:
        return
    _validate_finite_real(value, location, nonnegative=nonnegative)


def _a_validate_metadata_projection(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be an object.")
    if set(value) - set(NATIVE_CONTENT_METADATA_FIELDS):
        raise ValueError(f"{location} has an unsupported field.")
    if "instrument_ceiling" in value:
        _validate_finite_real(value["instrument_ceiling"], f"{location}.instrument_ceiling")
    if "is_voltage_applied" in value and type(value["is_voltage_applied"]) is not bool:
        raise ValueError(f"{location}.is_voltage_applied must be boolean.")
    for key in ("metal_group_path", "sam_compound", "voltage_label"):
        if key in value and value[key] is not None and not isinstance(value[key], str):
            raise ValueError(f"{location}.{key} must be a string or null.")


def _a_validate_interval(value: object, location: str) -> None:
    if value is None:
        return
    interval = _closed_sequence(value, location)
    if len(interval) != 2:
        raise ValueError(f"{location} must contain two bounds.")
    _validate_finite_real(interval[0], f"{location}[0]")
    _validate_finite_real(interval[1], f"{location}[1]")
    if interval[0] > interval[1]:
        raise ValueError(f"{location} bounds must be ordered.")


def _a_validate_slope_inference(value: object, location: str) -> None:
    if value is None:
        return
    keys = frozenset(item.name for item in fields(SlopeInference))
    data = _a_closed(value, location, keys)
    choices = {
        "quantity_kind": {"design_projection", "local_derivative"},
        "estimator_kind": {
            "none", "native_weight_gls", "descriptive_ols",
            "fixed_target_projection", "equal_observed_mean",
        },
        "uncertainty_kind": {
            "none", "conditional_fit_covariance", "full_pipeline_bootstrap",
            "profile", "hierarchical",
        },
        "units": {"cm^-1 V^-1"},
        "interval_status": {"available", "unavailable", "unsupported"},
        "linear_trend_adequacy": {"not_assessed", "adequate", "inadequate", "unsupported"},
        "potential_effect_attribution": {"unresolved", "unsupported"},
        "alignment_state": {"unresolved"},
    }
    for key, allowed in choices.items():
        _a_text(data[key], f"{location}.{key}")
        if data[key] not in allowed:
            raise ValueError(f"{location}.{key} is unsupported.")
    _a_text(data["center_definition"], f"{location}.center_definition")
    for key in (
        "target_population", "producer_id", "uncertainty_unavailable_reason",
        "target_id", "estimator_id", "estimate_id",
    ):
        if data[key] is not None:
            _a_text(data[key], f"{location}.{key}")
    _a_validate_interval(data["voltage_range_v"], f"{location}.voltage_range_v")
    if data["conditioning"] is None:
        raise ValueError(f"{location}.conditioning must be an ordered array.")
    conditioning = _closed_sequence(data["conditioning"], f"{location}.conditioning")
    if any(not isinstance(item, str) or not item.strip() for item in conditioning):
        raise ValueError(f"{location}.conditioning contains an invalid assumption.")
    if len(set(conditioning)) != len(conditioning):
        raise ValueError(f"{location}.conditioning must be unique.")
    if type(data["plug_in_covariance"]) is not bool:
        raise ValueError(f"{location}.plug_in_covariance must be boolean.")
    _a_validate_optional_real(data["confidence_level"], f"{location}.confidence_level")
    if data["confidence_level"] is not None and not 0.0 < data["confidence_level"] < 1.0:
        raise ValueError(f"{location}.confidence_level must lie strictly between zero and one.")
    if data["independent_unit_count"] is not None:
        raise ValueError(f"{location}.independent_unit_count is unsupported.")


def _a_validate_component(value: object, location: str, family: str = "pseudo_voigt") -> None:
    shape_key = {"generalized_gaussian": "power", "uniform_lorentzian": "ratio"}.get(family)
    data = _a_closed(
        value,
        location,
        frozenset({
            "component_id", "candidate_id", "height", "center_cm1",
            "sigma_cm1", "eta", "asymmetry", "fwhm_cm1",
            "standard_errors",
        } | ({shape_key} if shape_key else set())),
    )
    _a_text(data["component_id"], f"{location}.component_id")
    if data["candidate_id"] is not None:
        _a_text(data["candidate_id"], f"{location}.candidate_id")
    for key in ("height", "center_cm1", "fwhm_cm1"):
        _validate_finite_real(data[key], f"{location}.{key}")
    if shape_key:
        if any(data[key] is not None for key in ("sigma_cm1", "eta", "asymmetry")):
            raise ValueError(f"{location} cannot carry pseudo-Voigt parameters.")
        _validate_finite_real(data[shape_key], f"{location}.{shape_key}")
        from .models import shape_bounds

        lower, upper = shape_bounds(family)
        if not lower <= data[shape_key] <= upper:
            raise ValueError(f"{location}.{shape_key} is outside the model bounds.")
    else:
        for key in ("sigma_cm1", "eta"):
            _validate_finite_real(data[key], f"{location}.{key}")
    _a_validate_optional_real(data["asymmetry"], f"{location}.asymmetry")
    errors = _closed_sequence(data["standard_errors"], f"{location}.standard_errors")
    for index, error in enumerate(errors):
        error_data = _a_closed(
            error,
            f"{location}.standard_errors[{index}]",
            frozenset({"name", "standard_error"}),
        )
        _a_text(error_data["name"], f"{location}.standard_errors[{index}].name")
        _validate_finite_real(
            error_data["standard_error"],
            f"{location}.standard_errors[{index}].standard_error",
            nonnegative=True,
        )


def _a_validate_spot_slope(value: object, location: str) -> None:
    keys = frozenset({
        "region_id", "matrix_id", "selected_choice_id", "candidate_id",
        "component_id", "spot_id", "status", "method", "voltage_count",
        "slope", "standard_error", "interval_95", "interval_type",
        "uncertainty_unavailable_reason", "inference",
    })
    data = _a_closed(value, location, keys)
    for key in ("region_id", "selected_choice_id", "candidate_id", "component_id", "spot_id", "method"):
        _a_text(data[key], f"{location}.{key}")
    _a_sha256(data["matrix_id"], f"{location}.matrix_id")
    if data["status"] not in {
        "slope_included",
        "slope_ineligible_insufficient_voltage",
        "slope_ineligible_candidate_identity",
        "slope_ci_unavailable",
    }:
        raise ValueError(f"{location}.status is unsupported.")
    _a_count(data["voltage_count"], f"{location}.voltage_count")
    _a_validate_optional_real(data["slope"], f"{location}.slope")
    _a_validate_optional_real(data["standard_error"], f"{location}.standard_error", nonnegative=True)
    _a_validate_interval(data["interval_95"], f"{location}.interval_95")
    if data["interval_type"] is not None:
        _a_text(data["interval_type"], f"{location}.interval_type")
    if data["uncertainty_unavailable_reason"] is not None:
        _a_text(data["uncertainty_unavailable_reason"], f"{location}.uncertainty_unavailable_reason")
    _a_validate_slope_inference(data["inference"], f"{location}.inference")


def _a_validate_aggregate_provenance(value: object, location: str) -> None:
    if value is None:
        return
    keys = frozenset(item.name for item in fields(AggregateProvenance))
    data = _a_closed(value, location, keys)
    _a_text(data["aggregate_kind"], f"{location}.aggregate_kind")
    members = _closed_sequence(data["ordered_member_ids"], f"{location}.ordered_member_ids")
    for index, member in enumerate(members):
        identity = _closed_sequence(member, f"{location}.ordered_member_ids[{index}]")
        if len(identity) != 6 or any(not isinstance(item, str) or not item.strip() for item in identity):
            raise ValueError(f"{location}.ordered_member_ids[{index}] is invalid.")
        _a_sha256(identity[1], f"{location}.ordered_member_ids[{index}].matrix_id")
    weights = _closed_sequence(data["actual_weights"], f"{location}.actual_weights")
    if len(weights) != len(members):
        raise ValueError(f"{location}.actual_weights length differs from members.")
    for index, weight in enumerate(weights):
        _validate_finite_real(weight, f"{location}.actual_weights[{index}]")
    if data["effective_covariance"] is not None:
        covariance = _closed_sequence(data["effective_covariance"], f"{location}.effective_covariance")
        if len(covariance) != len(members):
            raise ValueError(f"{location}.effective_covariance dimensions are invalid.")
        for index, row in enumerate(covariance):
            values = _closed_sequence(row, f"{location}.effective_covariance[{index}]")
            if len(values) != len(members):
                raise ValueError(f"{location}.effective_covariance dimensions are invalid.")
            for column, item in enumerate(values):
                _validate_finite_real(item, f"{location}.effective_covariance[{index}][{column}]")
    for key in ("covariance_source", "source_covariance_id", "fallback_reason", "target_id"):
        if data[key] is not None:
            _a_text(data[key], f"{location}.{key}")
    for key in ("aggregate_target", "regularization"):
        _a_text(data[key], f"{location}.{key}")
    estimates = _closed_sequence(data["ordered_estimate_ids"], f"{location}.ordered_estimate_ids")
    if estimates and len(estimates) != len(members):
        raise ValueError(f"{location}.ordered_estimate_ids length differs from members.")
    for index, estimate in enumerate(estimates):
        _a_sha256(estimate, f"{location}.ordered_estimate_ids[{index}]")


def _a_validate_aggregate_slope(value: object, location: str) -> None:
    keys = frozenset({
        "region_id", "candidate_id", "component_id", "status", "method",
        "valid_spot_count", "total_spot_count", "mean_slope",
        "standard_error", "interval_95", "interval_type",
        "uncertainty_unavailable_reason", "between_spot_sd",
        "inference", "aggregation",
    })
    data = _a_closed(value, location, keys)
    for key in ("region_id", "candidate_id", "component_id", "method"):
        _a_text(data[key], f"{location}.{key}")
    if data["status"] not in {
        "aggregate_slope_available",
        "aggregate_slope_single_spot",
        "aggregate_slope_ci_unavailable",
        "aggregate_slope_unavailable_no_valid_spots",
        "aggregate_slope_unavailable_incompatible_targets",
    }:
        raise ValueError(f"{location}.status is unsupported.")
    _a_count(data["valid_spot_count"], f"{location}.valid_spot_count")
    _a_count(data["total_spot_count"], f"{location}.total_spot_count")
    if data["valid_spot_count"] > data["total_spot_count"]:
        raise ValueError(f"{location} valid_spot_count exceeds total_spot_count.")
    for key in ("mean_slope", "standard_error", "between_spot_sd"):
        _a_validate_optional_real(
            data[key],
            f"{location}.{key}",
            nonnegative=key != "mean_slope",
        )
    _a_validate_interval(data["interval_95"], f"{location}.interval_95")
    if data["interval_type"] is not None:
        _a_text(data["interval_type"], f"{location}.interval_type")
    if data["uncertainty_unavailable_reason"] is not None:
        _a_text(data["uncertainty_unavailable_reason"], f"{location}.uncertainty_unavailable_reason")
    _a_validate_slope_inference(data["inference"], f"{location}.inference")
    _a_validate_aggregate_provenance(data["aggregation"], f"{location}.aggregation")


def _a_validate_result_projection(value: Mapping[str, object]) -> None:
    data = _a_closed(value, "A result projection", frozenset({
        "schema", "producer_context", "selected_record_ids",
        "source_records", "working_records",
        "effective_profile", "preprocessing", "regions",
    }))
    if data["schema"] != SERS_A_RESULT_PROJECTION_SCHEMA:
        raise ValueError("A result projection schema is unsupported.")
    context = data["producer_context"]
    context = _a_validate_context_payload(context, "A result projection.producer_context")
    if any(
        binding["raw_bytes_sha256"] is None
        for binding in context["source_bindings"]
    ):
        raise ValueError("A result projection requires bound source context.")
    selected = _closed_sequence(
        data["selected_record_ids"],
        "A result projection.selected_record_ids",
    )
    if tuple(selected) != tuple(context["source_record_ids"]):
        raise ValueError(
            "A result projection selected IDs differ from producer context."
        )
    for name in ("source_records", "working_records"):
        rows = _closed_sequence(data[name], f"A result projection.{name}")
        seen_record_ids: set[str] = set()
        for index, row in enumerate(rows):
            row_data = _a_closed(row, f"A result projection.{name}[{index}]", frozenset({
                "record_id", "datetime", "voltage", "suffix", "spot_folder",
                "spot_letter", "metadata", "wavenumbers", "intensities",
                "admission_binding",
            }))
            _a_text(row_data["record_id"], f"A result projection.{name}[{index}].record_id")
            if row_data["record_id"] in seen_record_ids:
                raise ValueError(f"A result projection.{name} contains duplicate record IDs.")
            seen_record_ids.add(row_data["record_id"])
            _a_count(row_data["suffix"], f"A result projection.{name}[{index}].suffix")
            _a_text(row_data["spot_folder"], f"A result projection.{name}[{index}].spot_folder")
            if row_data["spot_letter"] is not None:
                _a_text(row_data["spot_letter"], f"A result projection.{name}[{index}].spot_letter")
            if row_data["datetime"] is not None:
                _a_text(row_data["datetime"], f"A result projection.{name}[{index}].datetime")
            voltage = _a_closed(
                row_data["voltage"],
                f"A result projection.{name}[{index}].voltage",
                frozenset({"value", "availability", "reason"}),
            )
            if voltage["availability"] == "available":
                if voltage["reason"] is not None:
                    raise ValueError("A result voltage cannot have an unavailable reason.")
                _validate_finite_real(voltage["value"], f"A result projection.{name}[{index}].voltage.value")
            elif voltage["availability"] == "unavailable":
                if voltage["value"] is not None:
                    raise ValueError("A result unavailable voltage cannot have a value.")
                _a_text(voltage["reason"], f"A result projection.{name}[{index}].voltage.reason")
            else:
                raise ValueError("A result voltage availability is invalid.")
            _a_validate_array(row_data["wavenumbers"], f"A result projection.{name}[{index}].wavenumbers")
            _a_validate_array(row_data["intensities"], f"A result projection.{name}[{index}].intensities")
            if (
                row_data["wavenumbers"]["availability"] != "available"
                or row_data["intensities"]["availability"] != "available"
            ):
                raise ValueError(f"A result projection.{name}[{index}] requires native arrays.")
            if row_data["wavenumbers"]["shape"] != row_data["intensities"]["shape"]:
                raise ValueError(f"A result projection.{name}[{index}] native shapes differ.")
            if not isinstance(row_data["metadata"], Mapping):
                raise ValueError(f"A result projection.{name}[{index}].metadata must be an object.")
            _a_validate_metadata_projection(
                row_data["metadata"],
                f"A result projection.{name}[{index}].metadata",
            )
            if name == "source_records":
                if not isinstance(row_data["admission_binding"], Mapping):
                    raise ValueError("A result projection source record binding is required.")
                binding = _a_closed(
                    row_data["admission_binding"],
                    f"A result projection.{name}[{index}].admission_binding",
                    frozenset({
                        "record_id", "raw_bytes_sha256", "raw_byte_length",
                        "native_content_schema", "native_content_sha256",
                    }),
                )
                if binding["record_id"] != row_data["record_id"]:
                    raise ValueError("A result source binding record_id differs from source record.")
                _a_sha256(binding["raw_bytes_sha256"], "A result source raw_bytes_sha256")
                _a_count(binding["raw_byte_length"], "A result source raw_byte_length")
                if binding["native_content_schema"] != SPECTRAL_RECORD_CONTENT_SCHEMA:
                    raise ValueError("A result source native content schema is unsupported.")
                _a_sha256(binding["native_content_sha256"], "A result source native_content_sha256")
                _a_validate_native_source_row(
                    row_data,
                    f"A result projection.{name}[{index}]",
                )
            elif row_data["admission_binding"] is not None:
                raise ValueError("A result working record cannot carry a source binding.")
        if name == "source_records" and tuple(
            row["record_id"] for row in rows
        ) != tuple(context["source_record_ids"]):
            raise ValueError("A result source_records order differs from producer context.")
        if name == "source_records":
            for index, row in enumerate(rows):
                if row["admission_binding"] != context["source_bindings"][index]:
                    raise ValueError(
                        "A result source binding differs from producer context."
                    )
    source_record_ids = {
        row["record_id"]
        for row in _closed_sequence(data["source_records"], "A result source_records")
    }
    working_record_ids = {
        row["record_id"]
        for row in _closed_sequence(data["working_records"], "A result working_records")
    }
    profile = _a_validate_profile_payload(
        data["effective_profile"],
        "A result projection.effective_profile",
    )
    if (
        not isinstance(data["preprocessing"], Mapping)
        or set(data["preprocessing"]) - set(_A_RESULT_PREPROCESSING_FIELDS)
    ):
        raise ValueError("A result preprocessing contains evidence-only fields.")
    preprocessing = _a_preprocessing_payload(data["preprocessing"], scientific_only=True)
    _a_validate_profile_context(profile, preprocessing, context)
    regions = _closed_sequence(data["regions"], "A result projection.regions")
    if not regions:
        raise ValueError("A result projection requires regions.")
    region_ids: set[str] = set()
    for index, region in enumerate(regions):
        region_data = _a_closed(region, f"A result projection.regions[{index}]", frozenset({
            "region_id", "bounds_cm1", "candidate_ids", "model", "fits",
            "spot_slopes", "aggregate_slopes", "slope_covariance",
        }))
        _a_text(region_data["region_id"], f"A result projection.regions[{index}].region_id")
        if region_data["region_id"] in region_ids:
            raise ValueError("A result projection contains duplicate region IDs.")
        region_ids.add(region_data["region_id"])
        bounds = _closed_sequence(
            region_data["bounds_cm1"],
            f"A result projection.regions[{index}].bounds_cm1",
        )
        if len(bounds) != 2:
            raise ValueError("A result region bounds must contain two values.")
        for bound_index, bound in enumerate(bounds):
            _validate_finite_real(
                bound,
                f"A result projection.regions[{index}].bounds_cm1[{bound_index}]",
            )
        candidate_ids = _closed_sequence(
            region_data["candidate_ids"],
            f"A result projection.regions[{index}].candidate_ids",
        )
        if any(not isinstance(candidate_id, str) or not candidate_id for candidate_id in candidate_ids):
            raise ValueError("A result candidate IDs must be nonblank strings.")
        model = _a_closed(
            region_data["model"],
            f"A result projection.regions[{index}].model",
            frozenset({"family", "component_count", "decision_status"}),
        )
        _a_text(model["family"], f"A result projection.regions[{index}].model.family")
        if model["family"] not in _SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"A result projection.regions[{index}].model.family is unsupported.")
        _a_count(model["component_count"], f"A result projection.regions[{index}].model.component_count", minimum=1)
        _require_locked_status(
            model["decision_status"],
            f"A result projection.regions[{index}].model.decision_status",
            (_V2_DECISION_STATUSES if context["producer_policy_version"] == SERS_A_PRODUCER_POLICY_VERSION
             else _DECISION_STATUSES),
        )
        allowed_candidate_ids = (
            set(candidate_ids)
            if candidate_ids
            else (
                {f"manual-{region_data['region_id']}-0"}
                if (
                    context["producer_policy_version"] == SERS_A_PRODUCER_POLICY_VERSION
                    and model["component_count"] == 1
                )
                else set()
            )
        )
        spot_slopes = _closed_sequence(
            region_data["spot_slopes"],
            f"A result projection.regions[{index}].spot_slopes",
        )
        for slope_index, slope in enumerate(spot_slopes):
            _a_validate_spot_slope(
                slope,
                f"A result projection.regions[{index}].spot_slopes[{slope_index}]",
            )
            if slope["region_id"] != region_data["region_id"]:
                raise ValueError("A result spot slope region_id differs from its region.")
            if slope["candidate_id"] not in allowed_candidate_ids:
                raise ValueError("A result spot slope candidate_id is outside its region.")
        aggregate_slopes = _closed_sequence(
            region_data["aggregate_slopes"],
            f"A result projection.regions[{index}].aggregate_slopes",
        )
        for slope_index, slope in enumerate(aggregate_slopes):
            _a_validate_aggregate_slope(
                slope,
                f"A result projection.regions[{index}].aggregate_slopes[{slope_index}]",
            )
            if slope["region_id"] != region_data["region_id"]:
                raise ValueError("A result aggregate slope region_id differs from its region.")
            if slope["candidate_id"] not in allowed_candidate_ids:
                raise ValueError("A result aggregate slope candidate_id is outside its region.")
        withheld = [
            row for row in aggregate_slopes
            if row["status"] == "aggregate_slope_unavailable_incompatible_targets"
        ]
        if withheld:
            _validate_aggregate_provenance({
                "aggregate_slopes": withheld,
                "spot_slopes": spot_slopes,
                "slope_covariance": None,
            }, f"A result projection.regions[{index}]")
        covariance = _a_closed(
            region_data["slope_covariance"],
            f"A result projection.regions[{index}].slope_covariance",
            frozenset({"values", "order", "source", "interval_type", "availability", "reason"}),
        )
        if covariance["availability"] == "available":
            if covariance["reason"] is not None or not isinstance(covariance["values"], Mapping):
                raise ValueError("A result slope covariance availability is invalid.")
            _a_validate_array(
                covariance["values"],
                f"A result projection.regions[{index}].slope_covariance.values",
            )
            order = _closed_sequence(
                covariance["order"],
                f"A result projection.regions[{index}].slope_covariance.order",
            )
            for order_index, item in enumerate(order):
                order_data = _a_closed(
                    item,
                    f"A result projection.regions[{index}].slope_covariance.order[{order_index}]",
                    frozenset({
                        "region_id", "matrix_id", "selected_choice_id",
                        "candidate_id", "component_id", "spot_id",
                    }),
                )
                _a_text(order_data["region_id"], "slope covariance region_id")
                _a_sha256(order_data["matrix_id"], "slope covariance matrix_id")
                for key in (
                    "selected_choice_id", "candidate_id",
                    "component_id", "spot_id",
                ):
                    _a_text(order_data[key], f"slope covariance {key}")
            _a_text(covariance["source"], "slope covariance source")
            _a_text(covariance["interval_type"], "slope covariance interval_type")
        elif covariance["availability"] == "unavailable":
            if covariance["values"] is not None or covariance["order"] or covariance["source"] is not None or covariance["interval_type"] is not None:
                raise ValueError("A result unavailable slope covariance is invalid.")
            _a_text(covariance["reason"], f"A result projection.regions[{index}].slope_covariance.reason")
        else:
            raise ValueError("A result slope covariance availability is invalid.")
        for fit_index, fit in enumerate(_closed_sequence(region_data["fits"], f"A result projection.regions[{index}].fits")):
            fit_data = _a_closed(fit, f"A result projection.regions[{index}].fits[{fit_index}]", frozenset({
                "record_id", "region_id", "region_bounds_cm1", "model_family",
                "components", "parameter_order", "success", "error", "voltage",
                "voltage_label", "is_voltage_applied", "fit_strategy",
                "global_fit_id", "metrics", "numeric_arrays",
            }))
            if fit_data["region_id"] != region_data["region_id"]:
                raise ValueError("A result fit region_id differs from its region.")
            if fit_data["record_id"] not in working_record_ids | source_record_ids:
                raise ValueError("A result fit record_id is not a retained source.")
            if type(fit_data["success"]) is not bool or type(fit_data["is_voltage_applied"]) is not bool:
                raise ValueError("A result fit status fields must be boolean.")
            _a_text(fit_data["record_id"], f"A result fit {fit_index}.record_id")
            _a_text(fit_data["region_id"], f"A result fit {fit_index}.region_id")
            fit_bounds = _closed_sequence(fit_data["region_bounds_cm1"], f"A result fit {fit_index}.region_bounds_cm1")
            if len(fit_bounds) != 2 or any(
                isinstance(bound, bool) or not isinstance(bound, (int, float)) or not np.isfinite(bound)
                for bound in fit_bounds
            ):
                raise ValueError("A result fit bounds are invalid.")
            if not _a_canonical_equal(fit_bounds, bounds):
                raise ValueError("A result fit bounds differ from its enclosing region.")
            if fit_data["model_family"] not in _SUPPORTED_MODEL_FAMILIES:
                raise ValueError("A result fit model family is unsupported.")
            if fit_data["model_family"] != model["family"]:
                raise ValueError("A result fit model family differs from its region choice.")
            if not isinstance(fit_data["voltage_label"], str):
                raise ValueError("A result fit voltage_label must be a string.")
            if fit_data["error"] is not None:
                _a_text(fit_data["error"], f"A result fit {fit_index}.error")
            fit_voltage = _a_closed(
                fit_data["voltage"],
                f"A result fit {fit_index}.voltage",
                frozenset({"value", "availability", "reason"}),
            )
            if fit_voltage["availability"] == "available":
                if fit_voltage["reason"] is not None:
                    raise ValueError("A result fit voltage has an unavailable reason.")
                _validate_finite_real(
                    fit_voltage["value"],
                    f"A result fit {fit_index}.voltage.value",
                )
            elif fit_voltage["availability"] == "unavailable":
                if fit_voltage["value"] is not None:
                    raise ValueError("A result fit unavailable voltage has a value.")
                _a_text(fit_voltage["reason"], f"A result fit {fit_index}.voltage.reason")
            else:
                raise ValueError("A result fit voltage availability is invalid.")
            _a_text(fit_data["fit_strategy"], f"A result fit {fit_index}.fit_strategy")
            if fit_data["global_fit_id"] is not None:
                _a_text(fit_data["global_fit_id"], f"A result fit {fit_index}.global_fit_id")
            components = _closed_sequence(
                fit_data["components"],
                f"A result fit {fit_index}.components",
            )
            for component_index, component in enumerate(components):
                _a_validate_component(
                    component,
                    f"A result fit {fit_index}.components[{component_index}]",
                    fit_data["model_family"],
                )
                component_data = component
                if (
                    component_data["candidate_id"] is not None
                    and component_data["candidate_id"] not in allowed_candidate_ids
                ):
                    raise ValueError("A result fit component candidate_id is outside its region.")
            if fit_data["success"] and len(components) != model["component_count"]:
                raise ValueError("A successful result fit component count differs from its region choice.")
            parameter_order = _closed_sequence(
                fit_data["parameter_order"],
                f"A result fit {fit_index}.parameter_order",
            )
            if any(not isinstance(item, str) or not item.strip() for item in parameter_order):
                raise ValueError("A result fit parameter_order contains an invalid name.")
            metrics = fit_data["metrics"]
            if not isinstance(metrics, Mapping):
                raise ValueError("A result fit metrics must be an object.")
            if set(metrics) != set(_A_FIT_METRIC_FIELDS):
                raise ValueError("A result fit metrics have an unsupported field.")
            for metric_index, metric in metrics.items():
                metric_data = _a_closed(
                    metric,
                    f"A result fit metric {metric_index}",
                    frozenset({"value", "availability", "reason"}),
                )
                if metric_data["availability"] == "available":
                    if metric_data["value"] is None or metric_data["reason"] is not None:
                        raise ValueError(f"A result fit metric {metric_index} has invalid availability.")
                    _validate_finite_real(
                        metric_data["value"],
                        f"A result fit metric {metric_index}.value",
                    )
                elif metric_data["availability"] == "unavailable":
                    if metric_data["value"] is not None:
                        raise ValueError(f"A result fit metric {metric_index} has invalid unavailable value.")
                    _a_text(metric_data["reason"], f"A result fit metric {metric_index}.reason")
                else:
                    raise ValueError(f"A result fit metric {metric_index} has invalid availability.")
            arrays = fit_data["numeric_arrays"]
            if not isinstance(arrays, Mapping):
                raise ValueError("A result fit numeric_arrays must be an object.")
            if set(arrays) != set(_A_FIT_ARRAY_FIELDS):
                raise ValueError("A result fit numeric_arrays have an unsupported field.")
            for name, array in arrays.items():
                _a_validate_array(array, f"A result fit {name}")


def validate_a_result_reference(value: AReference | Mapping[str, object]) -> AReference:
    reference = _a_projection_mapping(value, SERS_A_RESULT_PROJECTION_SCHEMA)
    projection = reference.to_dict()["projection"]
    if not isinstance(projection, Mapping):
        raise ValueError("A result reference projection is invalid.")
    _a_validate_result_projection(projection)
    return reference


def _a_validate_evidence_projection(projection: Mapping[str, object]) -> None:
    data = _a_closed(projection, "A evidence projection", frozenset({
        "schema", "result_ref_sha256", "producer_context", "source_admission",
        "input_admission", "plan", "preprocessing", "diagnostics", "audit",
    }))
    if data["schema"] != SERS_A_EVIDENCE_PROJECTION_SCHEMA:
        raise ValueError("A evidence projection schema is unsupported.")
    _a_sha256(data["result_ref_sha256"], "A evidence projection.result_ref_sha256")
    evidence_context = _a_validate_context_payload(
        data["producer_context"],
        "A evidence projection.producer_context",
    )
    if any(
        binding["raw_bytes_sha256"] is None
        for binding in evidence_context["source_bindings"]
    ):
        raise ValueError("A evidence projection requires bound source context.")
    evidence_ledger = _a_validate_input_admission_payload(
        data["input_admission"],
        "A evidence projection.input_admission",
    )
    _a_validate_context_ledger_equality(
        evidence_context,
        evidence_ledger,
        "A evidence projection",
    )
    admissions = _closed_sequence(
        data["source_admission"],
        "A evidence projection.source_admission",
    )
    if len(admissions) != len(evidence_context["source_record_ids"]):
        raise ValueError("A evidence source admission coverage differs from producer context.")
    for index, admission in enumerate(admissions):
        row = _a_closed(
            admission,
            f"A evidence projection.source_admission[{index}]",
            frozenset({
                "record_id", "raw_bytes_sha256", "raw_byte_length",
                "native_content_schema", "native_content_sha256",
                "metadata_projection",
            }),
        )
        _a_sha256(row["raw_bytes_sha256"], f"A evidence source[{index}].raw_bytes_sha256")
        _a_count(row["raw_byte_length"], f"A evidence source[{index}].raw_byte_length")
        if row["native_content_schema"] != SPECTRAL_RECORD_CONTENT_SCHEMA:
            raise ValueError(f"A evidence source[{index}] native content schema is unsupported.")
        _a_sha256(row["native_content_sha256"], f"A evidence source[{index}].native_content_sha256")
        context_binding = evidence_context["source_bindings"][index]
        if any(
            row[key] != context_binding[key]
            for key in (
                "record_id",
                "raw_bytes_sha256",
                "raw_byte_length",
                "native_content_schema",
                "native_content_sha256",
            )
        ):
            raise ValueError("A evidence source admission differs from producer context.")
        if not isinstance(row["metadata_projection"], Mapping):
            raise ValueError("A evidence metadata_projection must be an object.")
        _a_validate_metadata_projection(
            row["metadata_projection"],
            f"A evidence projection.source_admission[{index}].metadata_projection",
        )
        if row["record_id"] != evidence_context["source_record_ids"][index]:
            raise ValueError("A evidence source admission order differs from producer context.")
    plan_data = _a_closed(
        data["plan"],
        "A evidence projection.plan",
        frozenset({
            "schema_version", "acquisition_profile", "candidates",
            "selected_regions", "recommendations", "final_decisions",
            "preprocessing_provenance", "content_sha256",
        }),
    )
    _a_count(plan_data["schema_version"], "A evidence projection.plan.schema_version", minimum=1)
    _a_sha256(plan_data["content_sha256"], "A evidence projection.plan.content_sha256")
    profile = _a_validate_profile_payload(
        plan_data["acquisition_profile"],
        "A evidence projection.plan.acquisition_profile",
    )
    plan_preprocessing = _a_preprocessing_payload(
        plan_data["preprocessing_provenance"],
    )
    evidence_preprocessing = _a_preprocessing_payload(data["preprocessing"])
    if not _a_canonical_equal(plan_preprocessing, evidence_preprocessing):
        raise ValueError(
            "A evidence preprocessing differs from the archived plan preprocessing."
        )
    _a_validate_profile_context(profile, plan_preprocessing, evidence_context)
    expected_audit = (
        "sers-a-optimization-audit/v2"
        if evidence_context["producer_policy_version"] == SERS_A_PRODUCER_POLICY_VERSION
        else "sers-a-optimization-audit/v1"
    )
    for audit in (plan_preprocessing.get("optimization_audit"),
                  data["diagnostics"].get("final_optimization_audit")
                  if isinstance(data["diagnostics"], Mapping) else None):
        if audit is not None and audit.get("schema") != expected_audit:
            raise ValueError("A optimization audit differs from producer policy.")
    if plan_data["schema_version"] != (2 if expected_audit.endswith("/v2") else 1):
        raise ValueError("A plan version differs from producer policy.")
    archived_plan_payload = dict(plan_data)
    archived_plan_payload["artifact_type"] = "resolved_analysis_plan"
    archived_plan = archived_analysis_plan_from_dict(archived_plan_payload)
    if not isinstance(archived_plan, ResolvedAnalysisPlan):
        raise ValueError("A evidence plan must be a resolved analysis plan.")
    _a_audit_payload(data["audit"])
    _a_validate_diagnostics_payload(
        data["diagnostics"],
        "A evidence projection.diagnostics",
    )


def validate_a_evidence_reference(value: AReference | Mapping[str, object]) -> AReference:
    reference = _a_projection_mapping(value, SERS_A_EVIDENCE_PROJECTION_SCHEMA)
    projection = reference.to_dict()["projection"]
    if not isinstance(projection, Mapping):
        raise ValueError("A evidence reference projection is invalid.")
    _a_validate_evidence_projection(projection)
    return reference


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
                "recommendation": _report_recommendation_payload(item.recommendation),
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
