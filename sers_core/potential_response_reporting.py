"""Portable, hash-bound reports for the opt-in potential-response analysis.

The report is intentionally a projection of an already-fitted serialized result.
Neither export nor load invokes a fitter or reloads source spectra.  The payload
JSON remains the raw schema emitted by ``PotentialResponseResult.to_payload``;
state labels in the HTML/manifest are display-only and never promote missing
status to success, convergence, detection, or calibration.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from dataclasses import dataclass, field as dataclass_field
import errno
import hashlib
import html
import importlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from types import MappingProxyType
from typing import Any, Callable

import matplotlib
import numpy as np

from ._atomic_publication import _atomic_rename_noreplace
from .display_formatting import format_measurement
from ._reviewed_uncertainty import (
    REASON_NO_USED_SPOTS,
    SPOT_INDEPENDENCE_NOT_ESTABLISHED,
    SPOT_STRATUM_RULE,
    TypedUncertainty,
    typed_uncertainty,
)
from ._reviewed_package_io import (
    ReviewedPackageAsset,
    ReviewedPackageReferences,
    asset_descriptors,
    canonical_equal,
    decode_manifest,
    read_package_file,
    require_canonical,
    require_closed,
    require_int,
    require_list,
    require_literal,
    require_number,
    require_package_root,
    require_sha256,
    require_text,
    verify_csv_header,
    verify_inventory,
)
from .plotting import MATPLOTLIB_LOCK
from .potential_response_plotting import (
    _selected_counterfactual_shapley_records,
    _selected_area_width_records,
    _selected_native_fit_record,
    _selected_voltage_trajectory_records,
    _selected_component_metric_rows,
    build_selected_potential_response_figure,
    _iter_nested,
    _numeric_leaves,
    _number,
    _values,
    build_potential_response_figures,
)
from .potential_response_types import (
    PotentialResponseResult,
    PotentialResponseSettings,
    canonical_role,
)
from .publication_export import FixedPageSpec, export_fixed_page_figure
from .types import (
    _FrozenJsonArray,
    _FrozenJsonObject,
    canonical_json_bytes,
    canonical_sha256,
)

POTENTIAL_RESPONSE_SCHEMA_VERSION = "sers-potential-response/v1"
POTENTIAL_RESPONSE_REPORT_TYPE = "sers-potential-response-report"
REPORT_SCHEMA_VERSION = POTENTIAL_RESPONSE_SCHEMA_VERSION
REPORT_TYPE = POTENTIAL_RESPONSE_REPORT_TYPE
MANIFEST_FILENAME = "manifest.json"
PAYLOAD_FILENAME = "potential_response.json"
_MODEL_ORDER = ("R", "S", "RS", "R_W", "RS_W", "E3")
_STATE_AXES = (
    "completion",
    "noise",
    "optimizer",
    "partial",
    "stale",
    "detection",
    "identity",
    "uncertainty",
    "interpretation",
)
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

_C_RESULT_SCHEMA_VERSION = "sers-reviewed-result/c/v1"
_C_EVIDENCE_SCHEMA_VERSION = "sers-reviewed-evidence/v1"
_C_REFERENCE_KIND = "potential_response_c"
_C_REFERENCE_LEVEL_RESULT = "result"
_C_REFERENCE_LEVEL_EVIDENCE = "evidence"
_C_HASH_DOMAIN_RESULT = b"sers-reviewed-result/c/v1\x00"
_C_HASH_DOMAIN_EVIDENCE = b"sers-reviewed-evidence/v1\x00"

_REVIEWED_DATA_SCHEMA_VERSION = "sers-reviewed-potential-response-data/v2"
_REVIEWED_DATA_SCOPE_VERSION = "sers-reviewed-potential-response-scope/v1"
_REVIEWED_DATA_COLUMNS = (
    "source_id",
    "spot_id",
    "group_id",
    "model_id",
    "observable",
    "unit",
    "status",
    "reason",
    "uncertainty_method",
    "uncertainty_kind",
    "uncertainty_scope",
    "confidence_level",
    "scale_factor",
    "uncertainty_value",
    "lower",
    "upper",
    "uncertainty_status",
    "uncertainty_reason",
    "observable_value",
    "axis_x_cm1",
    "voltage_V",
    "role_id",
    "candidate_id",
    "ratio_numerator",
    "ratio_denominator",
    "feature",
    "binding_kind",
    "scope_binding",
)
_REVIEWED_DATA_SHAPLEY_QUANTITIES = (
    "apex_cm1",
    "centroid_cm1",
    "registration_shift_cm1",
)
_REVIEWED_DATA_SHAPLEY_FEATURES = ("center", "relative_proportion", "width")


class PotentialResponseReportError(ValueError):
    """Raised for malformed, unsafe, or tampered potential-response reports."""


def _check_cancel(cancel_check: Callable[[], object] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise RuntimeError("Potential-response report publication cancelled.")


def _json_constant(value: str) -> object:
    raise PotentialResponseReportError(
        f"Non-finite JSON number {value} is not allowed."
    )


def _pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in items]
    if len(keys) != len(set(keys)):
        raise PotentialResponseReportError("JSON contains duplicate object keys.")
    return dict(items)


def _json_load(data: bytes | str, location: str) -> object:
    try:
        return json.loads(
            data,
            object_pairs_hook=_pairs,
            parse_constant=_json_constant,
        )
    except PotentialResponseReportError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise PotentialResponseReportError(f"Invalid JSON in {location}.") from error


def _validate_json(value: object, location: str = "payload") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise PotentialResponseReportError(f"{location} contains a non-finite number.")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PotentialResponseReportError(
                    f"{location} has a non-string object key."
                )
            _validate_json(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json(item, f"{location}[{index}]")
        return
    if value is not None and not isinstance(value, (str, bool, int, float)):
        raise PotentialResponseReportError(f"{location} contains a non-JSON value.")


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: object) -> Sequence[Any]:
    return (
        value
        if isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        else ()
    )


def _require_hash(
    value: object, location: str, *, nullable: bool = False
) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise PotentialResponseReportError(
            f"{location} must be a lowercase SHA-256 hex digest."
        )
    return value


def _walk_mappings(value: object):
    if isinstance(value, Mapping):
        yield value
        for item in value.values():
            yield from _walk_mappings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_mappings(item)


def _pre_review_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct the source-review object that was content-hashed."""
    result = dict(audit)
    result.pop("input_sha256", None)
    result.pop("n_used", None)
    result.pop("coverage_status", None)
    exclusions = result.get("exclusions")
    if exclusions is not None:
        if not isinstance(exclusions, list):
            raise PotentialResponseReportError("audit.exclusions must be a list.")
        result["exclusions"] = [
            item
            for item in exclusions
            if not (
                isinstance(item, Mapping) and item.get("stage") == "window_admission"
            )
        ]
    return result


def _validate_hash_bindings(payload: Mapping[str, Any]) -> None:
    """Validate the concrete solver settings and top-level provenance seals."""
    settings_payload = payload.get("settings")
    if not isinstance(settings_payload, Mapping):
        raise PotentialResponseReportError(
            "Potential-response payload requires settings."
        )
    try:
        PotentialResponseSettings.from_dict(settings_payload)
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError(
            f"Potential-response settings do not match PotentialResponseSettings schema: {error}"
        ) from error
    settings_hash = payload.get("settings_sha256")
    _require_hash(settings_hash, "payload.settings_sha256")
    if canonical_sha256(settings_payload) != settings_hash:
        raise PotentialResponseReportError(
            "Potential-response settings hash does not match settings."
        )

    code_hashes = payload.get("code_hashes")
    if not isinstance(code_hashes, Mapping) or not code_hashes:
        raise PotentialResponseReportError(
            "Potential-response payload requires top-level code_hashes."
        )
    if any(
        not isinstance(key, str)
        or not isinstance(value, str)
        or _HASH_RE.fullmatch(value) is None
        for key, value in code_hashes.items()
    ):
        raise PotentialResponseReportError(
            "Potential-response code_hashes must contain only lowercase SHA-256 digests."
        )

    input_hash = payload.get("input_sha256")
    _require_hash(input_hash, "payload.input_sha256")
    audit = payload.get("audit")
    if not isinstance(audit, Mapping):
        raise PotentialResponseReportError("Potential-response payload requires audit.")
    if not isinstance(audit.get("records"), list) or not isinstance(
        audit.get("exclusions"), list
    ):
        raise PotentialResponseReportError(
            "Potential-response audit requires records and exclusions lists."
        )
    audit_hash = audit.get("input_sha256")
    _require_hash(audit_hash, "audit.input_sha256")
    if audit_hash != input_hash:
        raise PotentialResponseReportError(
            "Potential-response top-level and audit input hashes disagree."
        )
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise PotentialResponseReportError(
            "Potential-response payload requires provenance."
        )
    if (
        provenance.get("input_sha256") is not None
        and provenance.get("input_sha256") != input_hash
    ):
        raise PotentialResponseReportError(
            "Potential-response provenance input hash disagrees with input_sha256."
        )
    if provenance.get("code_file_sha256") is not None:
        declared = provenance["code_file_sha256"]
        if declared != code_hashes:
            raise PotentialResponseReportError(
                "Potential-response provenance code hashes disagree with code_hashes."
            )

    # ``review_records`` hashes its source-only audit before admission adds
    # coverage counters and window exclusions.  Reconstruct precisely that
    # pre-review object while retaining every other source exclusion.
    if canonical_sha256(_pre_review_audit(audit)) != input_hash:
        raise PotentialResponseReportError(
            "Potential-response input audit hash does not match pre-review audit content."
        )


def _number_array(
    value: object, location: str, *, ndim: int | None = None
) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise PotentialResponseReportError(f"{location} must be numeric.") from error
    if ndim is not None and array.ndim != ndim:
        raise PotentialResponseReportError(f"{location} must be {ndim}-dimensional.")
    if not np.isfinite(array).all():
        raise PotentialResponseReportError(f"{location} contains a non-finite value.")
    return array


def _record_identifier(record: Mapping[str, Any]) -> str | None:
    value = record.get("record_id")
    return value if isinstance(value, str) and value else None


def _components_array(value: object, location: str, n_points: int) -> np.ndarray:
    if isinstance(value, Mapping):
        value = list(value.values())
    array = _number_array(value, location)
    if array is None:
        raise PotentialResponseReportError(f"{location} is required.")
    if array.ndim == 1:
        # A single component is accepted in compact form and reconstructed as
        # one curve; multi-component records must use a two-dimensional array.
        if array.size != n_points:
            raise PotentialResponseReportError(
                f"{location} has the wrong native-point count."
            )
        array = array.reshape(1, n_points)
    if array.ndim != 2 or array.shape[1] != n_points:
        raise PotentialResponseReportError(
            f"{location} must have shape (n_components, n_points)."
        )
    return array


def _parameter_vector(value: object, location: str) -> np.ndarray:
    if isinstance(value, Mapping):
        # Solver payloads may carry names alongside a vector.  Prefer the
        # declared vector/values key and otherwise accept a name -> scalar map.
        for key in ("vector", "values", "value"):
            if key in value:
                return _parameter_vector(value[key], f"{location}.{key}")
        values = list(value.values())
    else:
        values = value
    array = _number_array(values, location)
    if array is None or array.ndim != 1:
        raise PotentialResponseReportError(
            f"{location} must be a finite parameter vector."
        )
    return array


def _source_snapshots(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the retained original source snapshots, once per identity."""
    found: list[Mapping[str, Any]] = []
    # The solver's concrete audit contract stores source snapshots under
    # audit.records.  input_audit is retained as the same raw audit for
    # consumers; it is not a second independent source collection.
    audit = payload.get("audit")
    roots: list[object] = [audit]
    for root in roots:
        if not isinstance(root, Mapping):
            continue
        records = root.get("records")
        if not isinstance(records, list):
            continue
        for item in records:
            if isinstance(item, Mapping):
                found.append(item)
        if found:
            break
    return found


def _source_memory_declared(snapshot: Mapping[str, Any]) -> bool:
    """Whether a snapshot explicitly attests non-file, in-memory raw input."""
    markers: list[object] = [snapshot.get("source_kind")]
    metadata = snapshot.get("metadata")
    if isinstance(metadata, Mapping):
        markers.append(metadata.get("source_kind"))
    return any(
        isinstance(marker, str)
        and marker.strip().casefold() in {"synthetic", "in_memory_raw"}
        for marker in markers
    )


def _source_native_map(
    snapshot: Mapping[str, Any], location: str
) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[float, float]]]:
    source_x = _number_array(snapshot.get("x"), f"{location}.x", ndim=1)
    source_y = _number_array(snapshot.get("y"), f"{location}.y", ndim=1)
    if (
        source_x is None
        or source_y is None
        or source_x.shape != source_y.shape
        or source_x.size < 2
        or np.unique(source_x).size != source_x.size
    ):
        raise PotentialResponseReportError(f"{location} source x/y arrays are invalid.")
    raw_indices = snapshot.get("native_indices")
    if not isinstance(raw_indices, (list, tuple)) or len(raw_indices) != source_x.size:
        raise PotentialResponseReportError(
            f"{location}.native_indices must align with source arrays."
        )
    if any(type(item) is not int or item < 0 for item in raw_indices) or len(
        set(raw_indices)
    ) != len(raw_indices):
        raise PotentialResponseReportError(
            f"{location}.native_indices must be unique nonnegative integers."
        )
    # Source native labels are identifiers, not compact offsets.  In
    # particular, [101, 105, 111] must map to the three source rows even when
    # the displayed fit uses [111, 101] in descending display order.
    native_map = {
        int(native_index): (float(x_value), float(y_value))
        for native_index, x_value, y_value in zip(raw_indices, source_x, source_y)
    }
    return source_x, source_y, native_map


def _validate_source_snapshots(
    payload: Mapping[str, Any], records: list[Mapping[str, Any]]
) -> None:
    snapshots = _source_snapshots(payload)
    if not snapshots:
        raise PotentialResponseReportError(
            "Potential-response input audit must retain original x/y/native observations."
        )
    by_id: dict[str, Mapping[str, Any]] = {}
    native_maps: dict[str, dict[int, tuple[float, float]]] = {}
    for index, snapshot in enumerate(snapshots):
        identifier = _record_identifier(snapshot)
        if identifier is None:
            raise PotentialResponseReportError(
                f"input audit[{index}] requires a record identity."
            )
        if identifier in by_id:
            raise PotentialResponseReportError(
                "Duplicate potential-response input audit identity."
            )
        by_id[identifier] = snapshot
        _, _, native_map = _source_native_map(snapshot, f"input audit[{index}]")
        native_maps[identifier] = native_map
        if not isinstance(snapshot.get("metadata"), Mapping):
            raise PotentialResponseReportError(
                f"input audit[{index}].metadata must be an object."
            )
        if "metadata_evidence" in snapshot and not isinstance(
            snapshot.get("metadata_evidence"), Mapping
        ):
            raise PotentialResponseReportError(
                f"input audit[{index}].metadata_evidence must be an object."
            )
        if "voltage" not in snapshot:
            raise PotentialResponseReportError(
                f"input audit[{index}] requires the canonical voltage field."
            )
        if snapshot["voltage"] is not None:
            try:
                if isinstance(snapshot["voltage"], bool) or not np.isfinite(
                    float(snapshot["voltage"])
                ):
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                raise PotentialResponseReportError(
                    f"input audit[{index}].voltage must be finite or null."
                )
        # A path-backed source has a mandatory raw-byte seal.  Null is allowed
        # only when the source explicitly declares synthetic/in-memory raw data.
        raw_hash = snapshot.get("raw_file_sha256")
        if _source_memory_declared(snapshot):
            if raw_hash is not None:
                _require_hash(raw_hash, f"input audit[{index}].raw_file_sha256")
        else:
            if "raw_file_sha256" not in snapshot:
                raise PotentialResponseReportError(
                    f"input audit[{index}] requires raw_file_sha256 for a file source."
                )
            _require_hash(raw_hash, f"input audit[{index}].raw_file_sha256")
        if snapshot.get("array_sha256") is not None:
            array_binding = {
                "x": snapshot.get("x"),
                "y": snapshot.get("y"),
                "native_indices": snapshot.get("native_indices"),
            }
            if _require_hash(
                snapshot["array_sha256"], f"input audit[{index}].array_sha256"
            ) != canonical_sha256(array_binding):
                raise PotentialResponseReportError(
                    "Potential-response input audit array hash mismatch."
                )
        if snapshot.get("source_sha256") is not None:
            _require_hash(
                snapshot["source_sha256"], f"input audit[{index}].source_sha256"
            )

    for index, record in enumerate(records):
        identifier = _record_identifier(record)
        snapshot = by_id.get(identifier) if identifier is not None else None
        if snapshot is None and len(snapshots) == 1:
            snapshot = snapshots[0]
            identifier = _record_identifier(snapshot)
        if snapshot is None or identifier is None:
            raise PotentialResponseReportError(
                f"Missing potential-response input audit for record {identifier or index}."
            )
        native_map = native_maps[identifier]
        native_indices = record["native_indices"]
        try:
            selected = [native_map[item] for item in native_indices]
        except KeyError as error:
            raise PotentialResponseReportError(
                "Potential-response native_indices do not reference source native labels."
            ) from error
        selected_x = np.asarray([item[0] for item in selected], dtype=float)
        selected_y = np.asarray([item[1] for item in selected], dtype=float)
        if not np.array_equal(
            selected_x, np.asarray(record["x"], dtype=float)
        ) or not np.array_equal(selected_y, np.asarray(record["y"], dtype=float)):
            raise PotentialResponseReportError(
                "Potential-response native_indices do not reconstruct the displayed observations."
            )
        source_voltage = snapshot.get("voltage")
        record_voltage = record["voltage"]
        if source_voltage is not None and record_voltage is not None:
            try:
                voltage_equal = bool(
                    np.isclose(
                        float(source_voltage),
                        float(record_voltage),
                        rtol=0.0,
                        atol=1e-12,
                    )
                )
            except (TypeError, ValueError):
                voltage_equal = False
            if not voltage_equal:
                raise PotentialResponseReportError(
                    "Potential-response record voltage does not match its source audit."
                )


def _validate_record(record: object, location: str) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    required = {
        "record_id",
        "voltage",
        "x",
        "y",
        "native_indices",
        "baseline",
        "components",
        "fitted",
        "residual",
        "whitened_residual",
        "centers_cm1",
        "fwhm_cm1",
        "areas",
    }
    missing = sorted(required - set(record))
    if missing:
        raise PotentialResponseReportError(f"{location} is missing {missing[0]}.")
    x = _number_array(record["x"], f"{location}.x", ndim=1)
    if x is None or x.size < 2:
        raise PotentialResponseReportError(
            f"{location}.x must contain at least two finite points."
        )
    x_delta = np.diff(x)
    if not (np.all(x_delta > 0) or np.all(x_delta < 0)):
        raise PotentialResponseReportError(
            f"{location}.x must be strictly monotonic (ascending or descending)."
        )
    n_points = x.size
    voltage = record["voltage"]
    if isinstance(voltage, bool):
        raise PotentialResponseReportError(f"{location}.voltage must be finite.")
    try:
        if not np.isfinite(float(voltage)):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise PotentialResponseReportError(f"{location}.voltage must be finite.")
    for key in ("y", "baseline", "fitted", "residual"):
        array = _number_array(record[key], f"{location}.{key}", ndim=1)
        if array is None or array.shape != x.shape:
            raise PotentialResponseReportError(f"{location}.{key} does not match x.")
    whitened = record["whitened_residual"]
    if whitened is not None:
        whitened_array = _number_array(
            whitened, f"{location}.whitened_residual", ndim=1
        )
        if whitened_array is None or whitened_array.shape != x.shape:
            raise PotentialResponseReportError(
                f"{location}.whitened_residual does not match x."
            )
    indices = record["native_indices"]
    if (
        not isinstance(indices, (list, tuple))
        or len(indices) != n_points
        or any(type(item) is not int or item < 0 for item in indices)
    ):
        raise PotentialResponseReportError(
            f"{location}.native_indices must contain one nonnegative integer per point."
        )
    increasing = all(right > left for left, right in zip(indices, indices[1:]))
    decreasing = all(right < left for left, right in zip(indices, indices[1:]))
    if not (increasing or decreasing):
        raise PotentialResponseReportError(
            f"{location}.native_indices must be strictly monotonic (ascending or descending)."
        )
    components = _components_array(
        record["components"], f"{location}.components", n_points
    )
    baseline = np.asarray(record["baseline"], dtype=float)
    fitted = np.asarray(record["fitted"], dtype=float)
    residual = np.asarray(record["residual"], dtype=float)
    if not np.allclose(baseline + components.sum(axis=0), fitted, rtol=1e-7, atol=1e-8):
        raise PotentialResponseReportError(
            f"{location}.components and baseline do not reconstruct fitted."
        )
    if not np.allclose(
        np.asarray(record["y"], dtype=float) - fitted, residual, rtol=1e-7, atol=1e-8
    ):
        raise PotentialResponseReportError(
            f"{location}.residual does not equal y minus fitted."
        )
    n_components = components.shape[0]
    for key in ("centers_cm1", "fwhm_cm1", "areas"):
        array = _number_array(record[key], f"{location}.{key}", ndim=1)
        if array is None or array.size != n_components:
            raise PotentialResponseReportError(
                f"{location}.{key} does not match component count."
            )
    if "parameters" in record:
        params = _parameter_vector(record["parameters"], f"{location}.parameters")
        covariance = record.get("covariance")
        if covariance is not None:
            cov = _number_array(covariance, f"{location}.covariance", ndim=2)
            if cov is None or cov.shape != (params.size, params.size):
                raise PotentialResponseReportError(
                    f"{location}.covariance does not match parameter count."
                )
    elif "covariance" in record and record["covariance"] is not None:
        raise PotentialResponseReportError(
            f"{location}.covariance cannot be validated without parameters."
        )
    if "status" in record and (
        not isinstance(record["status"], str) or not record["status"].strip()
    ):
        raise PotentialResponseReportError(f"{location}.status must be explicit.")
    if "flags" in record:
        flags = record["flags"]
        if not isinstance(flags, (list, tuple)) or any(
            not isinstance(flag, str) for flag in flags
        ):
            raise PotentialResponseReportError(f"{location}.flags must be strings.")
    noise = record.get("noise_sigma")
    if noise is not None:
        noise_array = _number_array(noise, f"{location}.noise_sigma", ndim=1)
        if (
            noise_array is None
            or noise_array.shape != x.shape
            or np.any(noise_array <= 0)
        ):
            raise PotentialResponseReportError(
                f"{location}.noise_sigma must be positive and match x."
            )
        # AR(1) whitening includes the declared correlation and native-point
        # gaps, so it is not equivalent to residual / sigma pointwise.  Shape
        # and finiteness are checked above; the solver's noise metadata remains
        # the authoritative transform declaration.
    return record


def _validated_payload(result: Any) -> dict[str, Any]:
    payload = result.to_payload() if hasattr(result, "to_payload") else result
    if not isinstance(payload, Mapping):
        raise PotentialResponseReportError(
            "Potential-response result must provide a mapping payload."
        )
    payload = dict(payload)
    _validate_json(payload)
    if payload.get("schema_version") != POTENTIAL_RESPONSE_SCHEMA_VERSION:
        raise PotentialResponseReportError(
            "Unsupported potential-response schema_version."
        )
    if not isinstance(payload.get("status"), str) or not payload["status"].strip():
        raise PotentialResponseReportError(
            "Potential-response payload requires an explicit status."
        )
    _validate_hash_bindings(payload)
    groups = payload.get("groups")
    if not isinstance(groups, list):
        raise PotentialResponseReportError(
            "Potential-response payload groups must be a list."
        )
    if not isinstance(payload.get("provenance"), Mapping) or not isinstance(
        payload.get("audit"), Mapping
    ):
        raise PotentialResponseReportError(
            "Potential-response payload requires provenance and input audit objects."
        )
    if not isinstance(payload.get("input_audit"), Mapping):
        raise PotentialResponseReportError(
            "Potential-response payload requires input_audit."
        )
    if not isinstance(payload["input_audit"].get("records"), list) or not isinstance(
        payload["input_audit"].get("exclusions"), list
    ):
        raise PotentialResponseReportError(
            "Potential-response input_audit requires records and exclusions lists."
        )
    audit_hash = payload["audit"].get("input_sha256")
    input_audit_hash = payload["input_audit"].get("input_sha256")
    _require_hash(input_audit_hash, "input_audit.input_sha256")
    if input_audit_hash != audit_hash:
        raise PotentialResponseReportError(
            "Potential-response input_audit hash disagrees with audit."
        )
    if canonical_sha256(_pre_review_audit(payload["input_audit"])) != input_audit_hash:
        raise PotentialResponseReportError(
            "Potential-response input_audit hash does not match source-review content."
        )
    try:
        settings_obj = PotentialResponseSettings.from_dict(payload["settings"])
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError(
            f"Potential-response settings do not match PotentialResponseSettings schema: {error}"
        ) from error
    expected_model_ids = set(settings_obj.models)
    exclusions = payload.get("exclusions")
    if not isinstance(exclusions, list):
        raise PotentialResponseReportError(
            "Potential-response payload requires an exclusions list."
        )
    records: list[Mapping[str, Any]] = []
    group_ids: set[str] = set()
    for group_index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise PotentialResponseReportError(
                f"groups[{group_index}] must be an object."
            )
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            raise PotentialResponseReportError(
                f"groups[{group_index}] requires group_id."
            )
        if group_id in group_ids:
            raise PotentialResponseReportError("Duplicate potential-response group_id.")
        group_ids.add(group_id)
        if not isinstance(group.get("identity"), Mapping):
            raise PotentialResponseReportError(
                f"groups[{group_index}].identity must be an object."
            )
        if not isinstance(group.get("status"), str) or not group["status"].strip():
            raise PotentialResponseReportError(
                f"groups[{group_index}] requires an explicit status."
            )
        models = group.get("models")
        if not isinstance(models, Mapping) or set(models) != expected_model_ids:
            expected_text = "/".join(
                model_id for model_id in _MODEL_ORDER if model_id in expected_model_ids
            )
            raise PotentialResponseReportError(
                f"groups[{group_index}].models must be keyed by the selected models ({expected_text})."
            )
        for model_id in _MODEL_ORDER:
            if model_id not in expected_model_ids:
                continue
            model = models[model_id]
            if not isinstance(model, Mapping):
                raise PotentialResponseReportError(
                    f"groups[{group_index}].models.{model_id} must be an object."
                )
            if model.get("model_id", model_id) != model_id:
                raise PotentialResponseReportError(
                    f"groups[{group_index}].models.{model_id}.model_id disagrees with its key."
                )
            for model_field in ("parameters", "covariance", "status", "flags"):
                if model_field not in model:
                    raise PotentialResponseReportError(
                        f"groups[{group_index}].models.{model_id} is missing {model_field}."
                    )
            if not isinstance(model.get("status"), str) or not model["status"].strip():
                raise PotentialResponseReportError(
                    f"groups[{group_index}].models.{model_id} requires status."
                )
            if "vector" in model and model["vector"] is not None:
                parameters = _parameter_vector(
                    model["vector"], f"groups[{group_index}].models.{model_id}.vector"
                )
            else:
                parameters = _parameter_vector(
                    model["parameters"],
                    f"groups[{group_index}].models.{model_id}.parameters",
                )
            covariance = model.get("covariance")
            if covariance is not None:
                covariance_array = _number_array(
                    covariance,
                    f"groups[{group_index}].models.{model_id}.covariance",
                    ndim=2,
                )
                if covariance_array is None or covariance_array.shape != (
                    parameters.size,
                    parameters.size,
                ):
                    raise PotentialResponseReportError(
                        f"groups[{group_index}].models.{model_id}.covariance does not match parameters."
                    )
            flags = model.get("flags", [])
            if not isinstance(flags, (list, tuple)) or any(
                not isinstance(flag, str) for flag in flags
            ):
                raise PotentialResponseReportError(
                    f"groups[{group_index}].models.{model_id}.flags must be strings."
                )
            model_records = model.get("records", [])
            if not isinstance(model_records, list):
                raise PotentialResponseReportError(
                    f"groups[{group_index}].models.{model_id}.records must be a list."
                )
            record_ids: set[str] = set()
            for record_index, record in enumerate(model_records):
                validated = _validate_record(
                    record,
                    f"groups[{group_index}].models.{model_id}.records[{record_index}]",
                )
                identifier = _record_identifier(validated)
                if identifier is not None:
                    if identifier in record_ids:
                        raise PotentialResponseReportError(
                            "Duplicate potential-response record identity."
                        )
                    record_ids.add(identifier)
                records.append(validated)
    _validate_source_snapshots(payload, records)
    return payload


def _state_value(payload: Mapping[str, Any], axis: str) -> object:
    # States are display-only.  Search explicit payload axes, then group/model
    # states, and otherwise report unavailable rather than infer a positive state.
    if axis == "completion" and isinstance(payload.get("status"), str):
        return {"status": payload["status"], "source": "payload.status"}
    if (
        axis == "partial"
        and isinstance(payload.get("status"), str)
        and "partial" in payload["status"].casefold()
    ):
        return {"status": payload["status"], "source": "payload.status"}
    states = payload.get("states")
    if isinstance(states, Mapping) and axis in states:
        return states[axis]
    aliases = {
        "identity": ("identity_status",),
        "stale": ("stale", "stale_status", "currentness"),
        "detection": ("detection", "detection_status", "area_status"),
        "uncertainty": (
            "uncertainty",
            "uncertainty_status",
            "covariance_diagnostics",
            "reference_covariance_status",
        ),
        "interpretation": (
            "interpretation",
            "interpretation_status",
            "causal_status",
            "quantity_scope",
            "mechanism_identification",
        ),
    }
    names = aliases.get(axis, (axis,))
    values: list[object] = []
    roots: list[object] = [payload.get("provenance"), payload.get("audit")]
    for group in _sequence(payload.get("groups")):
        roots.append(group)
    for root in roots:
        for mapping in _walk_mappings(root):
            for name in names:
                if name in mapping:
                    values.append(mapping[name])
                    break
    if values:
        return values[0] if all(item == values[0] for item in values) else values
    return {"status": "unavailable", "reason": "not_recorded"}


def _state_summary(payload: Mapping[str, Any]) -> dict[str, object]:
    return {axis: _state_value(payload, axis) for axis in _STATE_AXES}


def _csv_value(value: object) -> object:
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _plot_csv_rows(payload: Mapping[str, Any]):
    yield (
        "family",
        "group_id",
        "model_id",
        "record_id",
        "voltage_V",
        "x_cm1",
        "series",
        "value",
        "component_index",
    )
    for group in _sequence(payload.get("groups")):
        if not isinstance(group, Mapping):
            continue
        group_id = str(group.get("group_id", ""))
        for model_id, model in _mapping(group.get("models")).items():
            if not isinstance(model, Mapping):
                continue
            for record in _sequence(model.get("records")):
                if not isinstance(record, Mapping):
                    continue
                record_id = _record_identifier(record) or ""
                voltage = record.get("voltage", "")
                x = record.get("x", [])
                series_fields = (
                    ("observed", record.get("y")),
                    ("fitted", record.get("fitted")),
                    ("background", record.get("baseline")),
                    ("residual", record.get("residual")),
                )
                for series, values in series_fields:
                    if isinstance(values, Sequence) and not isinstance(
                        values, (str, bytes)
                    ):
                        for xv, value in zip(x, values):
                            yield tuple(
                                _csv_value(item)
                                for item in (
                                    "native_fit_residual",
                                    group_id,
                                    model_id,
                                    record_id,
                                    voltage,
                                    xv,
                                    series,
                                    value,
                                    "",
                                )
                            )
                components = record.get("components")
                if isinstance(components, Mapping):
                    components = list(components.values())
                if isinstance(components, Sequence) and not isinstance(
                    components, (str, bytes)
                ):
                    for component_index, values in enumerate(components):
                        if isinstance(values, Sequence) and not isinstance(
                            values, (str, bytes)
                        ):
                            for xv, value in zip(x, values):
                                yield tuple(
                                    _csv_value(item)
                                    for item in (
                                        "native_fit_residual",
                                        group_id,
                                        model_id,
                                        record_id,
                                        voltage,
                                        xv,
                                        f"component_{component_index + 1}",
                                        value,
                                        component_index,
                                    )
                                )
                for field, family in (
                    ("centers_cm1", "voltage_trajectories"),
                    ("areas", "area_widths"),
                    ("fwhm_cm1", "area_widths"),
                ):
                    values = record.get(field)
                    if isinstance(values, Sequence) and not isinstance(
                        values, (str, bytes)
                    ):
                        for component_index, value in enumerate(values):
                            yield tuple(
                                _csv_value(item)
                                for item in (
                                    family,
                                    group_id,
                                    model_id,
                                    record_id,
                                    voltage,
                                    "",
                                    field,
                                    value,
                                    component_index,
                                )
                            )
            observables = _mapping(model.get("observables"))
            ratios = _mapping(observables.get("ratios"))
            for ratio_name, ratio in ratios.items():
                for row in _sequence(_mapping(ratio).get("series")):
                    if not isinstance(row, Mapping):
                        continue
                    yield tuple(
                        _csv_value(item)
                        for item in (
                            "area_widths",
                            group_id,
                            model_id,
                            row.get("record_id", ""),
                            row.get("voltage", ""),
                            "",
                            f"ratio:{ratio_name}",
                            row.get("value"),
                            "",
                        )
                    )
            registration = _mapping(observables.get("registration"))
            for row in _sequence(registration.get("series")):
                if not isinstance(row, Mapping):
                    continue
                yield tuple(
                    _csv_value(item)
                    for item in (
                        "envelope_shift",
                        group_id,
                        model_id,
                        row.get("record_id", ""),
                        row.get("voltage", ""),
                        "",
                        "registration_shift_cm1",
                        row.get("shift_cm1"),
                        "",
                    )
                )
            trajectories = _mapping(observables.get("trajectories"))
            trajectory_voltages = _values(trajectories.get("voltage"))
            for source_name, source_values in (
                (
                    "free_center",
                    _mapping(
                        _mapping(trajectories.get("free_trajectories")).get(
                            "centers_cm1"
                        )
                    ),
                ),
                (
                    "imposed_center",
                    _mapping(
                        _mapping(trajectories.get("imposed_linear_predictions")).get(
                            "centers_cm1"
                        )
                    ),
                ),
                (
                    "imposed_quadratic_center",
                    _mapping(
                        _mapping(
                            trajectories.get("imposed_quadratic_predictions")
                        ).get("centers_cm1")
                    ),
                ),
            ):
                for role, values in source_values.items():
                    for voltage_value, value in zip(
                        trajectory_voltages, _values(values)
                    ):
                        yield tuple(
                            _csv_value(item)
                            for item in (
                                "voltage_trajectories",
                                group_id,
                                model_id,
                                "",
                                voltage_value,
                                "",
                                f"{source_name}:{role}",
                                value,
                                "",
                            )
                        )
            for family_name, source_name in (
                ("counterfactual_shapley", "counterfactuals"),
                ("counterfactual_shapley", "shapley"),
                ("injection_recovery", "injection_recovery"),
            ):
                for label, item in _iter_nested(model, (source_name,)):
                    direct = _number(item)
                    if direct is not None:
                        yield tuple(
                            _csv_value(part)
                            for part in (
                                family_name,
                                group_id,
                                model_id,
                                "",
                                "",
                                "",
                                label,
                                direct,
                                "",
                            )
                        )
                    else:
                        for leaf, value in _numeric_leaves(item, label):
                            yield tuple(
                                _csv_value(part)
                                for part in (
                                    family_name,
                                    group_id,
                                    model_id,
                                    "",
                                    "",
                                    "",
                                    leaf,
                                    value,
                                    "",
                                )
                            )
    diagnostics = _mapping(payload.get("diagnostics"))
    summaries = diagnostics.get("spot_summaries")
    if not isinstance(summaries, Mapping):
        summaries = payload.get("spot_summaries")
    summary_values = (
        summaries.values()
        if isinstance(summaries, Mapping)
        else _sequence(summaries)
    )
    for summary in summary_values:
        if (
            not isinstance(summary, Mapping)
            or summary.get("quantity") != "registration_shift_cm1"
            or summary.get("role") != "CC_envelope"
        ):
            continue
        identity = _mapping(summary.get("identity"))
        scope = "|".join(
            str(identity.get(field, "unknown"))
            for field in ("metal", "compound", "cohort", "electrode_id", "batch_id")
        )
        reference_voltage = _number(summary.get("reference_voltage"))
        reference_label = (
            f"{reference_voltage:g}"
            if reference_voltage is not None
            else "unavailable"
        )
        yield tuple(
            _csv_value(item)
            for item in (
                "envelope_shift",
                scope,
                summary.get("model_id", ""),
                "",
                summary.get("voltage", ""),
                "",
                (
                    "registration_shift_cm1:equal_spot_mean:"
                    f"reference_voltage_V={reference_label}"
                ),
                summary.get("arithmetic_mean"),
                "",
            )
        )


def _write_plot_csv(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows(_plot_csv_rows(payload))


def _display_metadata(payload: Mapping[str, Any]) -> tuple[str, str]:
    """Format only explicit metal labels and measured native ranges."""
    metals: list[str] = []
    for group in _sequence(payload.get("groups")):
        if not isinstance(group, Mapping):
            continue
        metal = _mapping(group.get("identity")).get("metal")
        if (
            isinstance(metal, str)
            and metal.strip()
            and metal.strip().casefold() not in {"unknown", "unavailable"}
        ):
            if metal not in metals:
                metals.append(metal)
    ranges: list[tuple[float, float]] = []
    audit = _mapping(payload.get("audit"))
    for snapshot in _sequence(audit.get("records")):
        if not isinstance(snapshot, Mapping):
            continue
        try:
            values = np.asarray(snapshot.get("x"), dtype=float)
        except (TypeError, ValueError):
            continue
        if values.ndim == 1 and values.size >= 2 and np.isfinite(values).all():
            ranges.append((float(np.min(values)), float(np.max(values))))
    metal_text = ", ".join(metals) if metals else "unavailable (not recorded)"
    if not ranges:
        range_text = "full/common native range: unavailable (not recorded)"
    else:
        full = (min(item[0] for item in ranges), max(item[1] for item in ranges))
        common = (max(item[0] for item in ranges), min(item[1] for item in ranges))
        common_text = (
            f"{common[0]:g}–{common[1]:g} cm⁻¹"
            if common[0] <= common[1]
            else "unavailable (no common overlap)"
        )
        range_text = f"full native range: {full[0]:g}–{full[1]:g} cm⁻¹ · common native range: {common_text}"
    return metal_text, range_text


def _html_document(
    payload: Mapping[str, Any],
    inline_figures: Mapping[str, str],
    asset_paths: Sequence[str],
) -> str:
    identity = _mapping(payload.get("provenance"))
    title_identity = identity.get(
        "sample_id", identity.get("dataset_id", "potential response")
    )
    metal_text, range_text = _display_metadata(payload)
    nav = "".join(
        f'<a href="#{html.escape(name)}">{html.escape(name.replace("_", " "))}</a>'
        for name in inline_figures
    )
    sections: list[str] = []
    for name, svg in inline_figures.items():
        local_assets = [path for path in asset_paths if f"/{name}." in f"/{path}"]
        links = " · ".join(
            f'<a download href="{html.escape(path)}">{html.escape(Path(path).suffix.lstrip("."))}</a>'
            for path in local_assets
        )
        sections.append(
            f'<section id="{html.escape(name)}"><h2>{html.escape(name.replace("_", " "))}</h2><figure>{svg}<figcaption>{html.escape(_figure_caption(name))}</figcaption></figure><p>{links}</p></section>'
        )
    data = (
        json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    states = _state_summary(payload)
    status_rows = "".join(
        f"<tr><th>{html.escape(axis)}</th><td><code>{html.escape(json.dumps(value, ensure_ascii=False, allow_nan=False))}</code></td></tr>"
        for axis, value in states.items()
    )
    audit = html.escape(
        json.dumps(
            {
                "settings_sha256": payload.get("settings_sha256"),
                "input_sha256": payload.get("input_sha256"),
                "code_hashes": payload.get("code_hashes"),
                "provenance": payload.get("provenance"),
                "audit": payload.get("audit"),
                "settings": payload.get("settings"),
                "exclusions": payload.get("exclusions", []),
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Potential response report</title>
<style>:root{{color-scheme:light;--ink:#163a37;--muted:#526965;--border:#cbd9d5;--warn:#8a2e2e}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f7f5;color:var(--ink);font:15px/1.5 system-ui,sans-serif}}header{{background:#163a37;color:white;padding:24px 4vw}}header p{{color:#d3e2df}}main{{max-width:1450px;margin:auto;padding:18px}}section{{background:white;border:1px solid var(--border);border-radius:6px;margin:0 0 18px;padding:18px}}nav{{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0 20px}}nav a{{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--border)}}h1{{margin:0;font-size:28px}}h2{{margin-top:0;text-transform:capitalize}}.warning{{border-left:6px solid #d66b48}}.warning strong{{color:var(--warn)}}.muted{{color:var(--muted)}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;border-bottom:1px solid var(--border);padding:6px;vertical-align:top}}figure{{margin:0;overflow:auto}}figure svg{{display:block;max-width:100%;height:auto}}pre{{white-space:pre-wrap;overflow:auto}}code{{font-size:12px}}a{{color:#087f78}}</style></head>
<body><header><h1>Potential response / CC redistribution / 2176 comparison</h1><p>{html.escape(str(title_identity))} · schema {html.escape(POTENTIAL_RESPONSE_SCHEMA_VERSION)}</p><p>Metal labels: {html.escape(metal_text)} · {html.escape(range_text)}</p></header><main>
<section class="warning"><strong>Observed profile is uncalibrated and conditional.</strong> This report cannot assign 2176, infer absent Ag, or turn fitted straight lines into evidence of linearity. Values are raw fitted conditional observations, not mechanism claims. Voltage is shown relative to Uref where recorded; registration summaries are stratified by measured Uref and never pool different or unavailable references. SD0 is the reference state, not an independent calibration. Au/Ag labels and full/common ranges are shown only when explicitly recorded; otherwise they remain unavailable.</section>
<nav aria-label="Figure navigation">{nav}</nav>
<section><h2>Recorded states</h2><p class="muted">Missing states remain unavailable/not recorded; they are never inferred as verified.</p><table><thead><tr><th>State axis</th><th>Recorded value</th></tr></thead><tbody>{status_rows}</tbody></table><p><a href="{PAYLOAD_FILENAME}">Raw payload JSON</a> · <a href="{MANIFEST_FILENAME}">Integrity manifest</a> · <a download href="plots.csv">Plot CSV</a></p></section>
{''.join(sections)}
<section><h2>Input audit and exclusions</h2><pre>{audit}</pre></section>
<script id="potential-response-payload" type="application/json">{data}</script></main></body></html>"""


def _figure_caption(name: str) -> str:
    captions = {
        "component_slopes": "CN and 2176 component slopes plus normalized CC-envelope rigid-shift slopes across recorded models: each SPOT and equal-SPOT mean ± sample SD (cm⁻¹/V); CC slopes are descriptive point estimates, not molecular assignments.",
        "envelope_shift": "Normalized fitted CC-envelope registration, summarized within physical SPOT and measured-Uref stratum before equal-SPOT aggregation; different or unavailable references are never pooled and reference covariance is not propagated.",
        "voltage_trajectories": "Recorded center/registration trajectories are distinct from separately labeled imposed linear and quadratic predictions.",
        "native_fit_residual": "Raw, background, fit, components, residual and ACF on native points.",
        "area_widths": "Guarded 2176/CN and 2176/CC-total whole-axis area ratios and conditional widths, shown by group without pooling metals or sweeps.",
        "counterfactual_shapley": "Recorded counterfactual/Shapley diagnostics only.",
        "injection_recovery": "Optional injection recovery when explicitly recorded.",
    }
    return captions.get(name, "Recorded potential-response diagnostic.")


def _publish_staging(
    stage: Path, output: Path, cancel_check: Callable[[], object] | None
) -> None:
    """Publish the complete staging directory with an atomic no-replace rename."""
    _check_cancel(cancel_check)
    try:
        _atomic_rename_noreplace(stage, output)
    except OSError as error:
        if error.errno == errno.EEXIST:
            raise FileExistsError(
                errno.EEXIST,
                "Potential-response report destination already exists",
                os.fspath(output),
            ) from error
        raise


def _asset_descriptor(path: Path, root: Path, kind: str) -> dict[str, object]:
    relative = path.relative_to(root).as_posix()
    if relative.startswith("/") or ".." in PurePosixPath(relative).parts:
        raise PotentialResponseReportError("Unsafe potential-response asset path.")
    content = path.read_bytes()
    return {
        "kind": kind,
        "path": relative,
        "byte_size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _manifest_assets(
    manifest: Mapping[str, Any], root: Path
) -> list[Mapping[str, Any]]:
    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        raise PotentialResponseReportError(
            "Potential-response manifest requires assets."
        )
    seen_paths: set[str] = set()
    validated: list[Mapping[str, Any]] = []
    for index, asset in enumerate(assets):
        if not isinstance(asset, Mapping):
            raise PotentialResponseReportError(
                f"Manifest asset {index} must be an object."
            )
        path = asset.get("path")
        kind = asset.get("kind")
        if not isinstance(kind, str) or kind not in {
            "payload",
            "plot",
            "figure",
            "report",
        }:
            raise PotentialResponseReportError("Manifest asset kind is invalid.")
        if not isinstance(path, str) or not path or "\\" in path:
            raise PotentialResponseReportError("Manifest asset path is unsafe.")
        posix = PurePosixPath(path)
        if (
            posix.is_absolute()
            or any(part in {"", ".", ".."} for part in posix.parts)
            or path != posix.as_posix()
        ):
            raise PotentialResponseReportError("Manifest asset path is unsafe.")
        if path in seen_paths:
            raise PotentialResponseReportError(
                "Manifest contains duplicate asset paths."
            )
        if path == PAYLOAD_FILENAME and kind != "payload":
            raise PotentialResponseReportError(
                "Manifest payload asset has the wrong kind."
            )
        if path == "plots.csv" and kind != "plot":
            raise PotentialResponseReportError(
                "Manifest plot CSV asset has the wrong kind."
            )
        if path == "index.html" and kind != "report":
            raise PotentialResponseReportError(
                "Manifest HTML asset has the wrong kind."
            )
        if path.startswith("figures/") and kind != "figure":
            raise PotentialResponseReportError(
                "Manifest figure asset has the wrong kind."
            )
        seen_paths.add(path)
        if (
            type(asset.get("byte_size")) is not int
            or asset["byte_size"] < 0
            or not isinstance(asset.get("sha256"), str)
            or _HASH_RE.fullmatch(asset["sha256"]) is None
        ):
            raise PotentialResponseReportError("Manifest asset descriptor is invalid.")
        candidate = root.joinpath(*posix.parts)
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise PotentialResponseReportError(
                "Manifest asset escapes report directory."
            ) from error
        current = root
        for part in posix.parts:
            current = current / part
            if current.is_symlink():
                raise PotentialResponseReportError(
                    "Symlinked potential-response assets are not allowed."
                )
        if not candidate.is_file():
            raise PotentialResponseReportError(
                f"Missing potential-response asset: {path}."
            )
        content = candidate.read_bytes()
        if (
            len(content) != asset["byte_size"]
            or hashlib.sha256(content).hexdigest() != asset["sha256"]
        ):
            raise PotentialResponseReportError(
                f"Potential-response asset hash mismatch: {path}."
            )
        validated.append(asset)
    return validated


def _validate_manifest(manifest: object, root: Path) -> Mapping[str, Any]:
    if not isinstance(manifest, Mapping):
        raise PotentialResponseReportError(
            "Potential-response manifest must be an object."
        )
    required = {"schema_version", "type", "generated_at", "payload", "states", "assets"}
    unknown = set(manifest) - required
    if unknown:
        raise PotentialResponseReportError(
            f"Potential-response manifest has unknown field {sorted(unknown)[0]}."
        )
    missing = required - set(manifest)
    if missing:
        raise PotentialResponseReportError(
            f"Potential-response manifest is missing {sorted(missing)[0]}."
        )
    if (
        manifest["schema_version"] != POTENTIAL_RESPONSE_SCHEMA_VERSION
        or manifest["type"] != POTENTIAL_RESPONSE_REPORT_TYPE
    ):
        raise PotentialResponseReportError(
            "Unsupported potential-response report manifest schema or type."
        )
    if (
        not isinstance(manifest["generated_at"], str)
        or not isinstance(manifest["payload"], str)
        or manifest["payload"] != PAYLOAD_FILENAME
    ):
        raise PotentialResponseReportError(
            "Potential-response manifest generated_at/payload is invalid."
        )
    try:
        datetime.fromisoformat(manifest["generated_at"].replace("Z", "+00:00"))
    except ValueError as error:
        raise PotentialResponseReportError(
            "Potential-response manifest generated_at is not an ISO timestamp."
        ) from error
    states = manifest["states"]
    if not isinstance(states, Mapping) or set(states) != set(_STATE_AXES):
        raise PotentialResponseReportError(
            "Potential-response manifest must expose every state axis."
        )
    _validate_json(manifest)
    assets = _manifest_assets(manifest, root)
    paths = {str(item["path"]) for item in assets}
    if (
        PAYLOAD_FILENAME not in paths
        or "index.html" not in paths
        or "plots.csv" not in paths
    ):
        raise PotentialResponseReportError(
            "Potential-response manifest is missing required report assets."
        )
    # Reject unlisted files and symlinked directories/files.  The manifest is
    # intentionally excluded from its own asset list to avoid a hash cycle.
    expected = paths | {MANIFEST_FILENAME}
    expected_directories = {PurePosixPath(path).parent.as_posix() for path in paths}
    expected_directories.discard(".")
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for dirname in dirnames:
            child = directory_path / dirname
            if child.is_symlink():
                raise PotentialResponseReportError(
                    "Symlinked potential-response directories are not allowed."
                )
            relative_directory = child.relative_to(root).as_posix()
            if not any(
                item == relative_directory or item.startswith(relative_directory + "/")
                for item in expected_directories
            ):
                raise PotentialResponseReportError(
                    f"Unlisted potential-response report directory: {relative_directory}."
                )
        for filename in filenames:
            child = directory_path / filename
            relative = child.relative_to(root).as_posix()
            if relative not in expected:
                raise PotentialResponseReportError(
                    f"Unlisted potential-response report file: {relative}."
                )
    return manifest


def _report_root(path: str | Path) -> Path:
    source = Path(path)
    if source.is_symlink():
        raise PotentialResponseReportError(
            "Potential-response report root must not be a symlink."
        )
    if source.is_dir():
        root = source
    elif source.name in {MANIFEST_FILENAME, "index.html", PAYLOAD_FILENAME}:
        root = source.parent
    else:
        raise PotentialResponseReportError(
            "Load a potential-response report directory, index.html, or manifest.json."
        )
    if root.is_symlink():
        raise PotentialResponseReportError(
            "Potential-response report root must not be a symlink."
        )
    try:
        root = root.resolve(strict=True)
    except OSError as error:
        raise PotentialResponseReportError(
            "Potential-response report root is not readable."
        ) from error
    if root.is_symlink() or not root.is_dir():
        raise PotentialResponseReportError(
            "Potential-response report root must be a real directory."
        )
    return root


def _result_from_payload(payload: Mapping[str, Any]) -> Any:
    try:
        module = importlib.import_module("sers_core.potential_response_types")
        cls = getattr(module, "PotentialResponseResult")
    except (ImportError, AttributeError) as error:
        raise PotentialResponseReportError(
            "PotentialResponseResult type is unavailable."
        ) from error
    for name in ("from_payload", "from_dict", "from_json"):
        constructor = getattr(cls, name, None)
        if callable(constructor):
            try:
                return constructor(payload)
            except TypeError:
                continue
    try:
        return cls(payload)
    except Exception as error:
        raise PotentialResponseReportError(
            "PotentialResponseResult cannot reconstruct the validated payload."
        ) from error


def save_potential_response_report(
    result: Any,
    output_dir: str | Path,
    cancel_check: Callable[[], object] | None = None,
) -> Path:
    """Atomically publish a new immutable potential-response report directory."""
    _check_cancel(cancel_check)
    payload = _validated_payload(result)
    raw_output = Path(output_dir).expanduser()
    if os.path.lexists(str(raw_output)):
        raise FileExistsError(
            f"Potential-response report destination already exists: {raw_output}"
        )
    output = raw_output.resolve(strict=False)
    if os.path.lexists(str(output)):
        raise FileExistsError(
            f"Potential-response report destination already exists: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}.potential-response-", dir=output.parent
        )
    )
    figures: dict[str, Any] = {}
    inline_figures: dict[str, str] = {}
    try:
        _check_cancel(cancel_check)
        payload_path = staging / PAYLOAD_FILENAME
        payload_path.write_text(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        _check_cancel(cancel_check)
        with MATPLOTLIB_LOCK:
            figures = build_potential_response_figures(payload)
            figure_dir = staging / "figures"
            figure_dir.mkdir()
            for name, figure in figures.items():
                _check_cancel(cancel_check)
                for extension, kwargs in (
                    ("png", {"dpi": 600}),
                    ("svg", {}),
                    ("pdf", {}),
                ):
                    path = figure_dir / f"{name}.{extension}"
                    figure.savefig(
                        path,
                        format=extension,
                        bbox_inches="tight",
                        pad_inches=0.08,
                        **kwargs,
                    )
                svg_path = figure_dir / f"{name}.svg"
                inline_figures[name] = svg_path.read_bytes().decode(
                    "utf-8", errors="strict"
                )
                figure.clear()
                figure.set_canvas(None)
            plot_csv = staging / "plots.csv"
            _write_plot_csv(plot_csv, payload)
            html_path = staging / "index.html"
            asset_names = [
                path.relative_to(staging).as_posix()
                for path in sorted(staging.rglob("*"))
                if path.is_file()
            ]
            html_path.write_bytes(
                _html_document(payload, inline_figures, asset_names).encode("utf-8")
            )
        _check_cancel(cancel_check)
        assets = []
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path.name != MANIFEST_FILENAME:
                assets.append(
                    _asset_descriptor(
                        path,
                        staging,
                        (
                            "payload"
                            if path.name == PAYLOAD_FILENAME
                            else (
                                "plot"
                                if path.suffix == ".csv"
                                else (
                                    "figure"
                                    if path.suffix in {".png", ".svg", ".pdf"}
                                    else "report"
                                )
                            )
                        ),
                    )
                )
        manifest = {
            "schema_version": POTENTIAL_RESPONSE_SCHEMA_VERSION,
            "type": POTENTIAL_RESPONSE_REPORT_TYPE,
            "generated_at": datetime.now(timezone.utc)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z"),
            "payload": PAYLOAD_FILENAME,
            "states": _state_summary(payload),
            "assets": assets,
        }
        (staging / MANIFEST_FILENAME).write_text(
            json.dumps(
                manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        _validate_manifest(manifest, staging)
        _check_cancel(cancel_check)
        _publish_staging(staging, output, cancel_check)
        return output / "index.html"
    finally:
        for figure in figures.values():
            try:
                with MATPLOTLIB_LOCK:
                    figure.clear()
                    figure.set_canvas(None)
            except Exception:
                pass
        shutil.rmtree(staging, ignore_errors=True)


def load_potential_response_report(path: str | Path) -> "PotentialResponseResult":
    """Load and validate a portable potential-response report without refitting."""
    root = _report_root(path)
    manifest_path = root / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise PotentialResponseReportError(
            "Potential-response report manifest is missing or symlinked."
        )
    manifest = _json_load(manifest_path.read_bytes(), str(manifest_path))
    _validate_manifest(manifest, root)
    payload_path = root / PAYLOAD_FILENAME
    payload = _json_load(payload_path.read_bytes(), str(payload_path))
    if not isinstance(payload, Mapping):
        raise PotentialResponseReportError(
            "Potential-response payload must be an object."
        )
    validated = _validated_payload(payload)
    if manifest.get("states") != _state_summary(validated):
        raise PotentialResponseReportError(
            "Potential-response manifest states do not match the raw payload."
        )
    return _result_from_payload(validated)


def _c_plain(value: object) -> object:
    """Convert the core frozen JSON tags back to portable JSON values."""
    if isinstance(value, _FrozenJsonObject):
        return {key: _c_plain(item) for key, item in value}
    if isinstance(value, _FrozenJsonArray):
        return [_c_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _c_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_c_plain(item) for item in value]
    return value


def _c_freeze(value: object) -> object:
    """Freeze a JSON value while retaining already-tagged object/array nodes."""
    if isinstance(value, _FrozenJsonObject):
        entries: list[tuple[str, object]] = []
        seen: set[str] = set()
        for entry in value:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise PotentialResponseReportError(
                    "Reviewed reference object entries must be key/value pairs."
                )
            key, item = entry
            if not isinstance(key, str) or key in seen:
                raise PotentialResponseReportError(
                    "Reviewed reference object keys must be unique strings."
                )
            seen.add(key)
            entries.append((key, _c_freeze(item)))
        entries.sort(key=lambda item: item[0])
        return _FrozenJsonObject(tuple(entries))
    if isinstance(value, _FrozenJsonArray):
        return _FrozenJsonArray(tuple(_c_freeze(item) for item in value))
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PotentialResponseReportError("Reviewed reference contains a non-finite number.")
        return value
    if isinstance(value, Mapping):
        entries: list[tuple[str, object]] = []
        seen: set[str] = set()
        for key, item in value.items():
            if not isinstance(key, str):
                raise PotentialResponseReportError("Reviewed reference object keys must be strings.")
            if key in seen:
                raise PotentialResponseReportError(f"Reviewed reference has duplicate key {key!r}.")
            seen.add(key)
            entries.append((key, _c_freeze(item)))
        entries.sort(key=lambda item: item[0])
        return _FrozenJsonObject(tuple(entries))
    if isinstance(value, (list, tuple)):
        return _FrozenJsonArray(tuple(_c_freeze(item) for item in value))
    raise PotentialResponseReportError(
        f"Reviewed reference contains unsupported value {type(value).__name__}."
    )


def _c_digest(domain: bytes, value: object) -> str:
    try:
        encoded = canonical_json_bytes(_c_plain(value))
    except (TypeError, ValueError, OverflowError) as error:
        raise PotentialResponseReportError(
            "Reviewed reference cannot be canonically encoded."
        ) from error
    return hashlib.sha256(domain + encoded).hexdigest()


def _c_exact(mapping: Mapping[str, Any], expected: set[str], location: str) -> None:
    unknown = set(mapping) - expected
    missing = expected - set(mapping)
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unknown fields: {sorted(unknown)}."
        )
    if missing:
        raise PotentialResponseReportError(
            f"{location} is missing fields: {sorted(missing)}."
        )


def _c_str(value: object, location: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise PotentialResponseReportError(f"{location} must be a non-empty string.")
    return value


def _c_hash(value: object, location: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise PotentialResponseReportError(
            f"{location} must be a lowercase SHA-256 digest."
        )
    return value


def _c_int(value: object, location: str, *, nonnegative: bool = False) -> int:
    if type(value) is not int or (nonnegative and value < 0):
        raise PotentialResponseReportError(f"{location} must be an integer.")
    return value


def _c_number(value: object, location: str, *, nullable: bool = False) -> object:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PotentialResponseReportError(f"{location} must be a finite number or null.")
    if not math.isfinite(float(value)):
        raise PotentialResponseReportError(f"{location} must be finite.")
    return value


def _c_bool(value: object, location: str) -> bool:
    if type(value) is not bool:
        raise PotentialResponseReportError(f"{location} must be a boolean.")
    return value


def _c_string_list(value: object, location: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise PotentialResponseReportError(f"{location} must be an array of strings.")
    return list(value)


def _c_int_list(value: object, location: str, *, nonnegative: bool = False) -> list[int]:
    if not isinstance(value, list):
        raise PotentialResponseReportError(f"{location} must be an array of integers.")
    return [_c_int(item, f"{location}[{index}]", nonnegative=nonnegative) for index, item in enumerate(value)]


def _c_array(value: object, location: str, *, ndim: int | None = None) -> object:
    """Validate finite JSON arrays and retain their producer representation."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise PotentialResponseReportError(f"{location} must be a JSON array or null.")

    def walk(item: object, path: str, depth: int) -> object:
        if isinstance(item, list):
            return [walk(child, f"{path}[{index}]", depth + 1) for index, child in enumerate(item)]
        _c_number(item, path)
        return item

    result = walk(value, location, 0)
    if ndim is not None:
        shape = _c_shape(result, location)
        if len(shape) != ndim:
            raise PotentialResponseReportError(f"{location} must be {ndim}-dimensional.")
    return result


def _c_shape(value: object, location: str) -> list[int]:
    if not isinstance(value, list):
        raise PotentialResponseReportError(f"{location} must be an array.")
    if not value:
        return [0]
    if not isinstance(value[0], list):
        return [len(value)]
    child_shapes = [_c_shape(item, location) for item in value]
    if any(shape != child_shapes[0] for shape in child_shapes[1:]):
        raise PotentialResponseReportError(f"{location} must be rectangular.")
    return [len(value), *child_shapes[0]]


def _c_json_tree(value: object, location: str) -> object:
    """Copy a finite JSON tree without invoking any scientific or I/O code."""
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PotentialResponseReportError(f"{location} has a non-string key.")
            result[key] = _c_json_tree(item, f"{location}.{key}")
        return result
    if isinstance(value, list):
        return [_c_json_tree(item, f"{location}[{index}]") for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PotentialResponseReportError(f"{location} contains a non-finite number.")
        return value
    raise PotentialResponseReportError(f"{location} contains an unsupported JSON value.")


def _c_scalar_tree(
    value: object,
    location: str,
    *,
    exclude: frozenset[str] = frozenset(),
) -> object:
    """Retain typed scalar/array diagnostics while excluding audit curves."""
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PotentialResponseReportError(f"{location} has a non-string key.")
            if key in exclude:
                continue
            result[key] = _c_scalar_tree(item, f"{location}.{key}", exclude=exclude)
        return result
    if isinstance(value, list):
        return [_c_scalar_tree(item, f"{location}[{index}]", exclude=exclude) for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PotentialResponseReportError(f"{location} contains a non-finite number.")
        return value
    raise PotentialResponseReportError(f"{location} contains an unsupported diagnostic value.")


_C_REFERENCE_KEYS = {"schema_version", "sha256", "projection"}
_C_RESULT_KEYS = {
    "schema_version",
    "kind",
    "level",
    "source_schema_version",
    "input_sha256",
    "settings_sha256",
    "settings",
    "effective_settings",
    "scientific_code_hashes",
    "status",
    "execution_status",
    "currentness",
    "interpretation_scope",
    "calibration_status",
    "observations",
    "groups",
    "selection",
    "derived",
    "diagnostics",
    "uncertainty",
}
_C_EVIDENCE_KEYS = {
    "schema_version",
    "kind",
    "level",
    "result_ref",
    "source_schema_version",
    "producer_payload_sha256",
    "payload_sha256",
    "producer_payload",
    "audit",
    "input_audit",
    "failures",
    "exclusions",
    "code_hashes",
    "provenance",
    "ancillary_bindings",
    "derivative_evidence",
    "uncertainty_evidence",
}


@dataclass(frozen=True, slots=True)
class CReference:
    """One immutable domain-separated C result or evidence reference."""

    schema_version: str
    sha256: str
    projection: object

    def __post_init__(self) -> None:
        schema = _c_str(self.schema_version, "reference.schema_version")
        if schema not in {_C_RESULT_SCHEMA_VERSION, _C_EVIDENCE_SCHEMA_VERSION}:
            raise PotentialResponseReportError(
                f"Unsupported reviewed reference schema_version: {schema!r}."
            )
        digest = _c_hash(self.sha256, "reference.sha256")
        frozen = _c_freeze(self.projection)
        if not isinstance(frozen, _FrozenJsonObject):
            raise PotentialResponseReportError("reference.projection must be an object.")
        plain = _c_plain(frozen)
        _c_validate_reference_projection(schema, plain)
        expected = _c_digest(
            _C_HASH_DOMAIN_RESULT if schema == _C_RESULT_SCHEMA_VERSION else _C_HASH_DOMAIN_EVIDENCE,
            plain,
        )
        if digest != expected:
            raise PotentialResponseReportError(
                "reference.sha256 does not match the canonical projection."
            )
        object.__setattr__(self, "schema_version", schema)
        object.__setattr__(self, "sha256", digest)
        object.__setattr__(self, "projection", frozen)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "sha256": self.sha256,
            "projection": _c_plain(self.projection),
        }


@dataclass(frozen=True, slots=True)
class CReferenceBundle:
    """Immutable result/evidence pair with an explicit cross-reference link."""

    result_ref: CReference
    evidence_ref: CReference

    def __post_init__(self) -> None:
        result = validate_c_result_reference(self.result_ref)
        evidence = validate_c_evidence_reference(self.evidence_ref, result_ref=result)
        evidence_projection = _c_plain(evidence.projection)
        if isinstance(evidence_projection, Mapping):
            producer_payload = evidence_projection.get("producer_payload")
            if isinstance(producer_payload, Mapping):
                expected_projection = _c_result_projection(producer_payload)
                if (
                    canonical_json_bytes(expected_projection)
                    != canonical_json_bytes(_c_plain(result.projection))
                ):
                    raise PotentialResponseReportError(
                        "C result/evidence scientific projections disagree."
                    )
        object.__setattr__(self, "result_ref", result)
        object.__setattr__(self, "evidence_ref", evidence)

    def to_dict(self) -> dict[str, object]:
        return {
            "result_ref": self.result_ref.to_dict(),
            "evidence_ref": self.evidence_ref.to_dict(),
        }


_REVIEWED_LAYOUT_REVISION = "native-fit-residual/v1"
_REVIEWED_RENDERER_POLICY = "matplotlib-publication-fixed-page/v1"
_REVIEWED_RENDERER_ENVIRONMENT = "publication_rc_context+FixedPageSpec"
_REVIEWED_NOMINAL_DPI = 600
_REVIEWED_PNG_DENSITY_PPM = 23623
# Reviewed page and type floors shared by PotentialFigureSpec and the
# reviewed package reader, which must not construct that spec.
_REVIEWED_MIN_PAGE_WIDTH_MM = 50.0
_REVIEWED_MIN_PAGE_HEIGHT_MM = 55.0
_REVIEWED_MIN_FONT_SIZE_PT = 7.0
_REVIEWED_MIN_LINE_WIDTH_PT = 0.8
_REVIEWED_FAMILY_POLICIES = {
    "native_fit_residual": {
        "layout_revision": _REVIEWED_LAYOUT_REVISION,
        "renderer_policy": _REVIEWED_RENDERER_POLICY,
        "renderer_environment": _REVIEWED_RENDERER_ENVIRONMENT,
        "style_policy": "PublicationStyle/v1",
    },
    "counterfactual_shapley": {
        "layout_revision": "counterfactual-shapley/v1",
        "renderer_policy": (
            "matplotlib-publication-fixed-page/counterfactual-shapley/v1"
        ),
        "renderer_environment": _REVIEWED_RENDERER_ENVIRONMENT,
        "style_policy": "PublicationStyle/v1",
    },
    "area_widths": {
        "layout_revision": "area-widths/v1",
        "renderer_policy": "matplotlib-publication-fixed-page/area-widths/v1",
        "renderer_environment": _REVIEWED_RENDERER_ENVIRONMENT,
        "style_policy": "PublicationStyle/v1",
    },
    "voltage_trajectories": {
        "layout_revision": "voltage-trajectories/v1",
        "renderer_policy": (
            "matplotlib-publication-fixed-page/voltage-trajectories/v1"
        ),
        "renderer_environment": _REVIEWED_RENDERER_ENVIRONMENT,
        "style_policy": "PublicationStyle/v1",
    },
}
_REVIEWED_FIGURE_IDS = frozenset(_REVIEWED_FAMILY_POLICIES)


@dataclass(frozen=True, slots=True)
class PotentialFigureSelection:
    """One fully-qualified reviewed figure selection.

    The ordinary report remains multi-family and iteration-order compatible.
    This closed value is used only by the reviewed preparation path.  The
    single-record families require one explicit record_id; the voltage
    trajectory family requires an ordered record_ids tuple and a settings-bound
    role/candidate pair.
    """

    figure_id: str
    group_id: str
    model_id: str
    record_id: str | None = None
    component_role: str | None = None
    component_candidate_id: str | None = None
    ratio_numerator: str | None = None
    ratio_denominator: str | None = None
    record_ids: tuple[str, ...] = ()
    trajectory_content: str | None = None

    def __post_init__(self) -> None:
        if self.trajectory_content is not None and (
            self.figure_id != "voltage_trajectories"
            or self.trajectory_content != "component_metrics"
        ):
            raise PotentialResponseReportError(
                "Reviewed trajectory content is unsupported for this selection."
            )
        for name in ("figure_id", "group_id", "model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise PotentialResponseReportError(
                    f"Reviewed figure selection {name} must be a non-empty string."
                )
            if value != value.strip():
                raise PotentialResponseReportError(
                    f"Reviewed figure selection {name} must not have surrounding whitespace."
                )
        if self.record_id is not None:
            if not isinstance(self.record_id, str) or not self.record_id.strip():
                raise PotentialResponseReportError(
                    "Reviewed figure selection record_id must be a non-empty string "
                    "or None."
                )
            if self.record_id != self.record_id.strip():
                raise PotentialResponseReportError(
                    "Reviewed figure selection record_id must not have surrounding "
                    "whitespace."
                )
        if not isinstance(self.record_ids, tuple):
            raise PotentialResponseReportError(
                "Reviewed figure selection record_ids must be an immutable tuple."
            )
        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.record_ids
        ):
            raise PotentialResponseReportError(
                "Reviewed figure selection record_ids must contain only non-empty "
                "strings."
            )
        if any(value != value.strip() for value in self.record_ids):
            raise PotentialResponseReportError(
                "Reviewed figure selection record_ids must not contain surrounding "
                "whitespace."
            )
        if len(self.record_ids) != len(set(self.record_ids)):
            raise PotentialResponseReportError(
                "Reviewed figure selection record_ids must be unique."
            )
        if self.figure_id not in _REVIEWED_FIGURE_IDS:
            raise PotentialResponseReportError(
                f"Unsupported reviewed figure ID: {self.figure_id!r}."
            )
        optional = (
            "component_role",
            "component_candidate_id",
            "ratio_numerator",
            "ratio_denominator",
        )
        for name in optional:
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise PotentialResponseReportError(
                        f"Reviewed figure selection {name} must be non-empty text."
                    )
                if value != value.strip():
                    raise PotentialResponseReportError(
                        f"Reviewed figure selection {name} must not have "
                        "surrounding whitespace."
                    )
        if self.figure_id == "voltage_trajectories":
            if self.record_id is not None:
                raise PotentialResponseReportError(
                    "Reviewed voltage_trajectories selection requires record_id "
                    "to be None."
                )
            if not self.record_ids:
                raise PotentialResponseReportError(
                    "Reviewed voltage_trajectories selection requires non-empty "
                    "record_ids."
                )
            if self.component_role is None or self.component_candidate_id is None:
                raise PotentialResponseReportError(
                    "Reviewed voltage_trajectories selection requires both "
                    "component_role and component_candidate_id."
                )
            if self.ratio_numerator is not None or self.ratio_denominator is not None:
                raise PotentialResponseReportError(
                    "Reviewed voltage_trajectories selection does not accept ratio "
                    "fields."
                )
            return
        if self.record_ids:
            raise PotentialResponseReportError(
                f"Reviewed figure selection {self.figure_id!r} does not accept "
                "record_ids."
            )
        if self.record_id is None:
            raise PotentialResponseReportError(
                f"Reviewed figure selection {self.figure_id!r} requires record_id."
            )
        if self.figure_id != "area_widths":
            if any(getattr(self, name) is not None for name in optional):
                raise PotentialResponseReportError(
                    f"Reviewed figure selection {self.figure_id!r} does not accept "
                    "area-width component or ratio fields."
                )
            return
        component_mode = self.component_role is not None
        ratio_mode = (
            self.ratio_numerator is not None or self.ratio_denominator is not None
        )
        if component_mode and ratio_mode:
            raise PotentialResponseReportError(
                "Unsupported reviewed figure selection for 'area_widths': "
                "component and ratio fields are mutually exclusive."
            )
        if not component_mode and not ratio_mode:
            raise PotentialResponseReportError(
                "Unsupported reviewed figure selection for 'area_widths': "
                "a component_role or ordered ratio_numerator/ratio_denominator "
                "is required."
            )
        if component_mode:
            if self.ratio_numerator is not None or self.ratio_denominator is not None:
                raise PotentialResponseReportError(
                    "Reviewed area_widths component selection cannot include ratio fields."
                )
            if self.component_candidate_id is None:
                raise PotentialResponseReportError(
                    "Reviewed area_widths component selection requires both "
                    "component_role and component_candidate_id."
                )
            return
        if (
            self.ratio_numerator is None
            or self.ratio_denominator is None
            or not self.ratio_numerator
            or not self.ratio_denominator
        ):
            raise PotentialResponseReportError(
                "Reviewed area_widths ratio selection requires ordered "
                "ratio_numerator and ratio_denominator fields."
            )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PotentialFigureSelection":
        if not isinstance(value, Mapping):
            raise TypeError("Reviewed figure selection requires an object.")
        expected = {
            "figure_id",
            "group_id",
            "model_id",
            "record_id",
            "component_role",
            "component_candidate_id",
            "ratio_numerator",
            "ratio_denominator",
            "record_ids",
            "trajectory_content",
        }
        unknown = set(value) - expected
        figure_id = value.get("figure_id")
        if figure_id == "voltage_trajectories":
            required = {
                "figure_id",
                "group_id",
                "model_id",
                "record_id",
                "record_ids",
                "component_role",
                "component_candidate_id",
            }
        else:
            required = {"figure_id", "group_id", "model_id", "record_id"}
        missing = required - set(value)
        optional_keys = {
            "component_role",
            "component_candidate_id",
            "ratio_numerator",
            "ratio_denominator",
            "record_ids",
            "trajectory_content",
        }
        if figure_id == "voltage_trajectories":
            irrelevant = {"ratio_numerator", "ratio_denominator"}.intersection(value)
            if irrelevant:
                raise PotentialResponseReportError(
                    f"Reviewed figure selection {figure_id!r} does not accept "
                    f"ratio fields: {sorted(irrelevant)}."
                )
        elif figure_id != "area_widths":
            irrelevant = optional_keys.intersection(value)
            if irrelevant:
                raise PotentialResponseReportError(
                    f"Reviewed figure selection {figure_id!r} does not accept "
                    f"area-width fields: {sorted(irrelevant)}."
                )
        else:
            if "record_ids" in value:
                raise PotentialResponseReportError(
                    "Reviewed area_widths selection does not accept record_ids."
                )
        if unknown:
            raise PotentialResponseReportError(
                f"Reviewed figure selection has unsupported fields: {sorted(unknown)}."
            )
        if missing:
            raise PotentialResponseReportError(
                f"Reviewed figure selection is missing fields: {sorted(missing)}."
            )
        raw_record_ids = value.get("record_ids", ())
        record_ids = (
            tuple(raw_record_ids)
            if isinstance(raw_record_ids, (list, tuple))
            else raw_record_ids
        )
        return cls(
            figure_id=value["figure_id"],
            group_id=value["group_id"],
            model_id=value["model_id"],
            record_id=value.get("record_id"),
            component_role=value.get("component_role"),
            component_candidate_id=value.get("component_candidate_id"),
            ratio_numerator=value.get("ratio_numerator"),
            ratio_denominator=value.get("ratio_denominator"),
            record_ids=record_ids,
            trajectory_content=value.get("trajectory_content"),
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "figure_id": self.figure_id,
            "group_id": self.group_id,
            "model_id": self.model_id,
        }
        if self.figure_id == "voltage_trajectories":
            result["record_id"] = self.record_id
            result["record_ids"] = list(self.record_ids)
            result["component_role"] = self.component_role
            result["component_candidate_id"] = self.component_candidate_id
            if self.trajectory_content is not None:
                result["trajectory_content"] = self.trajectory_content
        else:
            result["record_id"] = self.record_id
        if self.figure_id == "area_widths":
            if self.component_role is not None:
                result["component_role"] = self.component_role
                if self.component_candidate_id is not None:
                    result["component_candidate_id"] = self.component_candidate_id
            else:
                result["ratio_numerator"] = self.ratio_numerator
                result["ratio_denominator"] = self.ratio_denominator
        return result

    def __hash__(self) -> int:
        # Keep the historical hash for native/Shapley selections exactly the
        # four identity fields; area-width selections add their closed mode
        # identity and voltage trajectories add their ordered closed scope.
        identity = (self.figure_id, self.group_id, self.model_id, self.record_id)
        if self.figure_id == "area_widths":
            identity += (
                self.component_role,
                self.component_candidate_id,
                self.ratio_numerator,
                self.ratio_denominator,
            )
        elif self.figure_id == "voltage_trajectories":
            identity += (
                self.component_role,
                self.component_candidate_id,
                self.record_ids,
            )
            if self.trajectory_content is not None:
                identity += (self.trajectory_content,)
        return hash(identity)


@dataclass(frozen=True, slots=True)
class PotentialFigureSpec:
    """Closed final-size and renderer policy for reviewed preparation."""

    page: FixedPageSpec
    layout_revision: str = _REVIEWED_LAYOUT_REVISION
    renderer_policy: str = _REVIEWED_RENDERER_POLICY
    renderer_environment: str = _REVIEWED_RENDERER_ENVIRONMENT
    style_policy: str = "PublicationStyle/v1"
    matplotlib_version: str = dataclass_field(default_factory=lambda: str(matplotlib.__version__))
    font_size_pt: float = 8.0
    minimum_font_size_pt: float = 7.0
    line_width_pt: float = 0.8
    pixel_rounding_policy: str = "half_up"
    png_density_policy: str = "upward_pixels_per_metre"
    layout_tolerance_mm: float = 0.25

    @classmethod
    def for_figure(
        cls,
        figure_id: str,
        *,
        page: FixedPageSpec,
    ) -> "PotentialFigureSpec":
        """Construct the closed renderer policy for one reviewed family.

        The final physical page remains caller-supplied; no family receives a
        default page or an implicit export destination.
        """

        policy = _REVIEWED_FAMILY_POLICIES.get(figure_id)
        if policy is None:
            raise PotentialResponseReportError(
                f"Unsupported reviewed figure ID: {figure_id!r}."
            )
        return cls(page=page, **policy)

    def __post_init__(self) -> None:
        if not isinstance(self.page, FixedPageSpec):
            raise TypeError("Reviewed figure spec page must be a FixedPageSpec.")
        if self.page.dpi != _REVIEWED_NOMINAL_DPI:
            raise ValueError(
                "Reviewed figure page dpi must be exactly the nominal 600 dpi."
            )
        if self.page.png_density_ppm != _REVIEWED_PNG_DENSITY_PPM:
            raise ValueError(
                "Reviewed figure PNG density must be exactly 23623 pixels per metre."
            )
        if (
            len(self.page.formats) != len(set(self.page.formats))
            or not {"pdf", "png"} <= set(self.page.formats)
            or set(self.page.formats) - {"pdf", "png", "svg"}
        ):
            raise ValueError(
                "Reviewed figure formats must include unique PDF and PNG, "
                "with SVG optional."
            )
        for name in (
            "layout_revision",
            "renderer_policy",
            "renderer_environment",
            "style_policy",
            "matplotlib_version",
            "pixel_rounding_policy",
            "png_density_policy",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Reviewed figure spec {name} must be non-empty text.")
        if self.matplotlib_version != str(matplotlib.__version__):
            raise ValueError(
                "Reviewed figure spec must bind the actual Matplotlib version."
            )
        for name in ("font_size_pt", "minimum_font_size_pt", "line_width_pt", "layout_tolerance_mm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Reviewed figure spec {name} must be finite.")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"Reviewed figure spec {name} must be positive and finite.")
        if self.minimum_font_size_pt < _REVIEWED_MIN_FONT_SIZE_PT:
            raise ValueError("Reviewed figure minimum font size must be at least 7 pt.")
        if self.font_size_pt < self.minimum_font_size_pt:
            raise ValueError("Reviewed figure font size cannot be below its minimum.")
        if self.line_width_pt < _REVIEWED_MIN_LINE_WIDTH_PT:
            raise ValueError("Reviewed figure line width must be at least 0.8 pt.")
        if self.pixel_rounding_policy != "half_up":
            raise ValueError("Reviewed figure pixel rounding policy must be half_up.")
        if self.png_density_policy != "upward_pixels_per_metre":
            raise ValueError(
                "Reviewed figure PNG density policy must be upward_pixels_per_metre."
            )
        # Two stacked panels plus an explicit caption cannot be represented
        # legibly on an arbitrarily small physical page.  Reject it here
        # rather than allowing the exporter/layout engine to silently clip or
        # shrink the artists.
        if (
            self.page.width_mm < _REVIEWED_MIN_PAGE_WIDTH_MM
            or self.page.height_mm < _REVIEWED_MIN_PAGE_HEIGHT_MM
        ):
            raise ValueError(
                "Reviewed native-fit page is too small for the fixed two-panel layout."
            )
        object.__setattr__(self, "font_size_pt", float(self.font_size_pt))
        object.__setattr__(self, "minimum_font_size_pt", float(self.minimum_font_size_pt))
        object.__setattr__(self, "line_width_pt", float(self.line_width_pt))
        object.__setattr__(self, "layout_tolerance_mm", float(self.layout_tolerance_mm))

    def to_dict(self) -> dict[str, object]:
        return {
            "page": {
                "width_mm": self.page.width_mm,
                "height_mm": self.page.height_mm,
                "formats": list(self.page.formats),
                "dpi": self.page.dpi,
                "nominal_dpi": self.page.dpi,
                "pixel_size": list(self.page.pixel_size),
                "pixel_width": self.page.pixel_width,
                "pixel_height": self.page.pixel_height,
                "rounding_policy": self.pixel_rounding_policy,
                "pixel_rounding_policy": self.pixel_rounding_policy,
                "density_policy": self.png_density_policy,
                "png_density_policy": self.png_density_policy,
                "png_density_ppm": self.page.png_density_ppm,
                "density_ppm": self.page.png_density_ppm,
                "layout_tolerance_mm": self.layout_tolerance_mm,
            },
            "layout_revision": self.layout_revision,
            "renderer_policy": self.renderer_policy,
            "renderer_environment": self.renderer_environment,
            "style_policy": self.style_policy,
            "matplotlib_version": self.matplotlib_version,
            "renderer_version": self.matplotlib_version,
            "font_size_pt": self.font_size_pt,
            "minimum_font_size_pt": self.minimum_font_size_pt,
            "line_width_pt": self.line_width_pt,
        }

    @property
    def fixed_page_spec(self) -> FixedPageSpec:
        return self.page

    @property
    def renderer_version(self) -> str:
        return self.matplotlib_version


@dataclass(frozen=True, slots=True)
class PreparedFigureAsset:
    """Owned immutable bytes for one fixed-page companion."""

    format: str
    data: bytes
    sha256: str = dataclass_field(init=False)
    byte_length: int = dataclass_field(init=False)

    def __post_init__(self) -> None:
        if self.format not in {"pdf", "png", "svg"}:
            raise ValueError(f"Unsupported prepared figure format: {self.format!r}.")
        if not isinstance(self.data, bytes):
            raise TypeError("Prepared figure asset data must be immutable bytes.")
        digest = hashlib.sha256(self.data).hexdigest()
        object.__setattr__(self, "sha256", digest)
        object.__setattr__(self, "byte_length", len(self.data))

    @property
    def bytes(self) -> bytes:
        return self.data

    def to_dict(self) -> dict[str, object]:
        return {
            "format": self.format,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
        }


@dataclass(frozen=True, slots=True)
class PreparedPotentialFigure:
    """Immutable reviewed bytes; it grants no approval or save authority."""

    selection: PotentialFigureSelection
    spec: PotentialFigureSpec
    result_ref: CReference
    evidence_ref: CReference
    assets: tuple[PreparedFigureAsset, ...]
    prepared_sha256: str = dataclass_field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.selection, PotentialFigureSelection):
            raise TypeError("Prepared figure selection has an invalid type.")
        if not isinstance(self.spec, PotentialFigureSpec):
            raise TypeError("Prepared figure spec has an invalid type.")
        _validate_reviewed_family_spec(self.selection, self.spec)
        result = validate_c_result_reference(self.result_ref)
        evidence = validate_c_evidence_reference(
            self.evidence_ref, result_ref=result
        )
        assets = tuple(self.assets)
        if not assets:
            raise ValueError("Prepared reviewed figure requires at least one asset.")
        if any(not isinstance(asset, PreparedFigureAsset) for asset in assets):
            raise TypeError("Prepared reviewed figure assets have an invalid type.")
        formats = [asset.format for asset in assets]
        if len(formats) != len(set(formats)):
            raise ValueError("Prepared reviewed figure assets must have unique formats.")
        if not {"pdf", "png"} <= set(formats):
            raise ValueError("Prepared reviewed figure requires PDF and PNG assets.")
        if set(formats) != set(self.spec.page.formats):
            raise ValueError("Prepared assets do not match the fixed-page formats.")
        object.__setattr__(self, "result_ref", result)
        object.__setattr__(self, "evidence_ref", evidence)
        object.__setattr__(self, "assets", assets)
        metadata = {
            "selection": self.selection.to_dict(),
            "spec": self.spec.to_dict(),
            "result_sha256": result.sha256,
            "evidence_sha256": evidence.sha256,
            "assets": [asset.to_dict() for asset in assets],
        }
        object.__setattr__(self, "prepared_sha256", canonical_sha256(metadata))

    def asset(self, format: str) -> bytes:
        for asset in self.assets:
            if asset.format == format:
                return asset.data
        raise KeyError(format)

    @property
    def result_sha256(self) -> str:
        return self.result_ref.sha256

    @property
    def evidence_sha256(self) -> str:
        return self.evidence_ref.sha256

    @property
    def asset_bytes(self) -> Mapping[str, bytes]:
        return {asset.format: asset.data for asset in self.assets}

    @property
    def metadata(self) -> dict[str, object]:
        return self.to_dict()

    def to_dict(self) -> dict[str, object]:
        return {
            "selection": self.selection.to_dict(),
            "spec": self.spec.to_dict(),
            "result_sha256": self.result_ref.sha256,
            "evidence_sha256": self.evidence_ref.sha256,
            "assets": [asset.to_dict() for asset in self.assets],
            "prepared_sha256": self.prepared_sha256,
        }


def _coerce_potential_figure_selection(
    selection: PotentialFigureSelection | Mapping[str, Any],
) -> PotentialFigureSelection:
    if isinstance(selection, PotentialFigureSelection):
        return selection
    if isinstance(selection, Mapping):
        return PotentialFigureSelection.from_dict(selection)
    raise TypeError("Reviewed figure preparation requires PotentialFigureSelection.")


def _validate_reviewed_family_spec(
    selection: PotentialFigureSelection,
    spec: PotentialFigureSpec,
) -> None:
    policy = _REVIEWED_FAMILY_POLICIES.get(selection.figure_id)
    if policy is None:
        raise PotentialResponseReportError(
            f"Unsupported reviewed figure ID: {selection.figure_id!r}."
        )
    mismatches = [
        name
        for name in (
            "layout_revision",
            "renderer_policy",
            "renderer_environment",
            "style_policy",
        )
        if getattr(spec, name) != policy[name]
    ]
    if mismatches:
        raise PotentialResponseReportError(
            f"Reviewed figure selection/spec family mismatch for "
            f"{selection.figure_id!r}: {', '.join(mismatches)}."
        )


def prepare_potential_response_figure(
    references: CReferenceBundle,
    selection: PotentialFigureSelection | Mapping[str, Any],
    spec: PotentialFigureSpec,
    *,
    cancel_check: Callable[[], object] | None = None,
) -> PreparedPotentialFigure:
    """Prepare immutable fixed-page bytes from a sealed C evidence payload.

    No producer result is filtered or resealed.  The complete producer payload
    retained by ``references.evidence_ref`` is projected only for rendering,
    and all output bytes are collected before the private staging directory is
    removed.
    """

    _check_cancel(cancel_check)
    if not isinstance(references, CReferenceBundle):
        raise TypeError("Reviewed figure preparation requires a CReferenceBundle.")
    selection_value = _coerce_potential_figure_selection(selection)
    if not isinstance(spec, PotentialFigureSpec):
        raise TypeError("Reviewed figure preparation requires PotentialFigureSpec.")
    _validate_reviewed_family_spec(selection_value, spec)
    # Re-run the existing closed-schema/link checks, but do not build refs or
    # invoke any producer/scientific validation path.
    references = CReferenceBundle(references.result_ref, references.evidence_ref)
    evidence = _c_plain(references.evidence_ref.projection)
    producer_payload = (
        evidence.get("producer_payload")
        if isinstance(evidence, Mapping)
        else None
    )
    if not isinstance(producer_payload, Mapping):
        raise PotentialResponseReportError(
            "Reviewed evidence does not contain a complete producer payload."
        )
    _check_cancel(cancel_check)
    figure = None
    staging: Path | None = None
    assets: list[PreparedFigureAsset] = []
    primary_error: BaseException | None = None
    try:
        with MATPLOTLIB_LOCK:
            try:
                if selection_value.figure_id == "native_fit_residual":
                    _selected_native_fit_record(
                        producer_payload,
                        group_id=selection_value.group_id,
                        model_id=selection_value.model_id,
                        record_id=selection_value.record_id,
                    )
                elif selection_value.figure_id == "counterfactual_shapley":
                    _selected_counterfactual_shapley_records(
                        producer_payload,
                        group_id=selection_value.group_id,
                        model_id=selection_value.model_id,
                        record_id=selection_value.record_id,
                    )
                elif selection_value.figure_id == "area_widths":
                    _selected_area_width_records(
                        producer_payload,
                        group_id=selection_value.group_id,
                        model_id=selection_value.model_id,
                        record_id=selection_value.record_id,
                        component_role=selection_value.component_role,
                        component_candidate_id=selection_value.component_candidate_id,
                        ratio_numerator=selection_value.ratio_numerator,
                        ratio_denominator=selection_value.ratio_denominator,
                    )
                elif selection_value.figure_id == "voltage_trajectories":
                    _selected_voltage_trajectory_records(
                        producer_payload,
                        group_id=selection_value.group_id,
                        model_id=selection_value.model_id,
                        record_ids=selection_value.record_ids,
                        component_role=selection_value.component_role,
                        component_candidate_id=selection_value.component_candidate_id,
                    )
                else:
                    raise PotentialResponseReportError(
                        f"Unsupported reviewed figure ID: "
                        f"{selection_value.figure_id!r}."
                    )
                renderer_kwargs = {
                    "group_id": selection_value.group_id,
                    "model_id": selection_value.model_id,
                    "record_id": selection_value.record_id,
                    "figsize": spec.page.figsize,
                    "font_size_pt": spec.font_size_pt,
                    "line_width_pt": spec.line_width_pt,
                }
                if selection_value.figure_id == "counterfactual_shapley":
                    renderer_kwargs["figure_id"] = selection_value.figure_id
                elif selection_value.figure_id == "area_widths":
                    renderer_kwargs.update(
                        {
                            "figure_id": selection_value.figure_id,
                            "component_role": selection_value.component_role,
                            "component_candidate_id": (
                                selection_value.component_candidate_id
                            ),
                            "ratio_numerator": selection_value.ratio_numerator,
                            "ratio_denominator": selection_value.ratio_denominator,
                        }
                    )
                elif selection_value.figure_id == "voltage_trajectories":
                    renderer_kwargs.update(
                        {
                            "figure_id": selection_value.figure_id,
                            "record_ids": selection_value.record_ids,
                            "component_role": selection_value.component_role,
                            "component_candidate_id": (
                                selection_value.component_candidate_id
                            ),
                        }
                    )
                    if selection_value.trajectory_content is not None:
                        renderer_kwargs["trajectory_content"] = selection_value.trajectory_content
                figure = build_selected_potential_response_figure(
                    producer_payload,
                    **renderer_kwargs,
                )
            except ValueError as error:
                raise PotentialResponseReportError(str(error)) from error
            actual_size = tuple(float(value) for value in figure.get_size_inches())
            if not np.allclose(actual_size, spec.page.figsize, rtol=0.0, atol=1e-12):
                raise PotentialResponseReportError(
                    "Reviewed renderer did not construct the approved final page size."
                )
            for artist in figure.findobj():
                get_fontsize = getattr(artist, "get_fontsize", None)
                if callable(get_fontsize):
                    fontsize = float(get_fontsize())
                    if fontsize < spec.minimum_font_size_pt:
                        raise PotentialResponseReportError(
                            "Reviewed renderer produced text below the minimum font size."
                        )
                get_linewidth = getattr(artist, "get_linewidth", None)
                if callable(get_linewidth):
                    linewidth = float(get_linewidth())
                    if 0.0 < linewidth < spec.line_width_pt:
                        raise PotentialResponseReportError(
                            "Reviewed renderer produced a line below the width policy."
                        )
            _check_cancel(cancel_check)
            staging = Path(
                tempfile.mkdtemp(prefix=".potential-reviewed-figure-")
            )
            paths = export_fixed_page_figure(
                figure, staging / selection_value.figure_id, spec.page
            )
            _check_cancel(cancel_check)
            for extension in spec.page.formats:
                path = paths[extension]
                data = path.read_bytes()
                assets.append(PreparedFigureAsset(extension, data))
            _check_cancel(cancel_check)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        if figure is not None:
            try:
                with MATPLOTLIB_LOCK:
                    figure.clear()
                    figure.set_canvas(None)
            except Exception:
                pass
        if staging is not None:
            try:
                shutil.rmtree(staging)
            except Exception as cleanup_error:
                if primary_error is None:
                    raise PotentialResponseReportError(
                        "Reviewed figure private staging cleanup failed for "
                        f"{staging}."
                    ) from cleanup_error
                primary_error.add_note(
                    "Reviewed figure private staging cleanup failed for "
                    f"{staging}: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
    return PreparedPotentialFigure(
        selection=selection_value,
        spec=spec,
        result_ref=references.result_ref,
        evidence_ref=references.evidence_ref,
        assets=tuple(assets),
    )


def _reviewed_data_scope_json(value: object, location: str) -> str:
    try:
        return canonical_json_bytes(value).decode("utf-8")
    except (TypeError, ValueError, OverflowError) as error:
        raise PotentialResponseReportError(
            f"{location} cannot be represented as finite canonical JSON."
        ) from error


def _reviewed_data_source_context(
    source: Mapping[str, Any],
    source_id: str,
) -> dict[str, object]:
    identity = source.get("identity")
    physical = identity.get("physical_spot") if isinstance(identity, Mapping) else None
    if not isinstance(identity, Mapping) or not isinstance(physical, Mapping):
        raise PotentialResponseReportError(
            f"Reviewed source {source_id!r} has no validated identity projection."
        )
    return {
        "source_id": source_id,
        "record_id": source_id,
        "voltage_V": source.get("voltage"),
        "timestamp": source.get("timestamp"),
        "identity": dict(identity),
        "source_spot_id": identity.get("source_spot_id"),
        "physical_spot": dict(physical),
    }


def _reviewed_data_spot_id(source: Mapping[str, Any]) -> str | None:
    identity = source.get("identity")
    physical = identity.get("physical_spot") if isinstance(identity, Mapping) else None
    if not isinstance(physical, Mapping):
        raise PotentialResponseReportError(
            "Reviewed source identity has no physical_spot projection."
        )
    if physical.get("status") != "declared_metadata":
        return None
    value = physical.get("id")
    if not isinstance(value, str) or not value:
        raise PotentialResponseReportError(
            "Declared physical_spot identity must contain a non-empty id."
        )
    return value


def _reviewed_data_model_context(
    derived_model: Mapping[str, Any],
    *,
    model_context: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    # The complete result-projected derivative is retained.  This is an
    # inline, typed binding rather than a registry reference and prevents a
    # companion row from silently dropping model status or scope fields.
    return {
        "schema_version": _REVIEWED_DATA_SCOPE_VERSION,
        "group_id": derived_model.get("group_id"),
        "model_id": derived_model.get("model_id"),
        "model_context": dict(
            derived_model if model_context is None else model_context
        ),
    }


def _reviewed_data_uncertainty_columns(
    uncertainty: TypedUncertainty,
) -> dict[str, object]:
    # Every uncertainty column is a copy of one registry-typed value; the
    # registry already enforces that SE/SD carry no level or endpoints.
    return {
        "uncertainty_method": uncertainty.method,
        "uncertainty_kind": uncertainty.kind,
        "uncertainty_scope": uncertainty.scope,
        "confidence_level": uncertainty.confidence_level,
        "scale_factor": uncertainty.scale_factor,
        "uncertainty_value": uncertainty.value,
        "lower": uncertainty.lower,
        "upper": uncertainty.upper,
        "uncertainty_status": uncertainty.status,
        "uncertainty_reason": uncertainty.reason,
    }


def _reviewed_data_row(
    *,
    source_id: str | None,
    spot_id: str | None,
    group_id: str | None,
    model_id: str,
    observable: str,
    unit: str,
    status: str,
    reason: str | None,
    observable_value: object,
    axis_x_cm1: object = None,
    voltage_v: object = None,
    role_id: str | None = None,
    candidate_id: str | None = None,
    ratio_numerator: str | None = None,
    ratio_denominator: str | None = None,
    feature: str | None = None,
    binding_kind: str,
    scope_binding: str,
    uncertainty: TypedUncertainty | None = None,
) -> dict[str, object]:
    # Only SPOT-summary rows span groups (producer identity strata), so only
    # they may omit the group identity.
    if group_id is None and binding_kind != "spot_summary":
        raise PotentialResponseReportError(
            "Reviewed data family rows require a group_id."
        )
    if uncertainty is None:
        # Reviewed family observables have no stored uncertainty.
        uncertainty = typed_uncertainty("c.family_observable")
    row = {
        "source_id": source_id,
        "spot_id": spot_id,
        "group_id": group_id,
        "model_id": model_id,
        "observable": observable,
        "unit": unit,
        "status": status,
        "reason": reason,
        **_reviewed_data_uncertainty_columns(uncertainty),
        "observable_value": observable_value,
        "axis_x_cm1": axis_x_cm1,
        "voltage_V": voltage_v,
        "role_id": role_id,
        "candidate_id": candidate_id,
        "ratio_numerator": ratio_numerator,
        "ratio_denominator": ratio_denominator,
        "feature": feature,
        "binding_kind": binding_kind,
        "scope_binding": scope_binding,
    }
    if tuple(row) != _REVIEWED_DATA_COLUMNS:
        raise AssertionError("Reviewed data row columns drifted from the closed schema.")
    return row


def _reviewed_data_find_derived_model(
    result_projection: Mapping[str, Any],
    selection: PotentialFigureSelection,
) -> Mapping[str, Any]:
    derived = result_projection.get("derived")
    if not isinstance(derived, list):
        raise PotentialResponseReportError("Reviewed result has no derivative projection.")
    matches = [
        item
        for item in derived
        if isinstance(item, Mapping)
        and item.get("group_id") == selection.group_id
        and item.get("model_id") == selection.model_id
    ]
    if len(matches) != 1:
        raise PotentialResponseReportError(
            "Reviewed CSV selection does not resolve one sealed group/model derivative."
        )
    return matches[0]


def _reviewed_data_find_full_model(
    result_projection: Mapping[str, Any],
    selection: PotentialFigureSelection,
) -> Mapping[str, Any]:
    groups = result_projection.get("groups")
    if not isinstance(groups, list):
        raise PotentialResponseReportError(
            "Reviewed result has no complete group projection."
        )
    group_matches = [
        group
        for group in groups
        if isinstance(group, Mapping)
        and group.get("group_id") == selection.group_id
    ]
    if len(group_matches) != 1:
        raise PotentialResponseReportError(
            "Reviewed CSV selection does not resolve one complete group."
        )
    models = group_matches[0].get("models")
    if not isinstance(models, list):
        raise PotentialResponseReportError(
            "Reviewed complete group has no model projection."
        )
    model_matches = [
        model
        for model in models
        if isinstance(model, Mapping)
        and model.get("model_id") == selection.model_id
    ]
    if len(model_matches) != 1:
        raise PotentialResponseReportError(
            "Reviewed CSV selection does not resolve one complete model."
        )
    model = model_matches[0]
    records = model.get("records")
    if not isinstance(records, list):
        raise PotentialResponseReportError(
            "Reviewed complete model has no admitted record order."
        )
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise PotentialResponseReportError(
                f"Reviewed complete model record {index} is malformed."
            )
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            raise PotentialResponseReportError(
                f"Reviewed complete model record {index} has no record_id."
            )
        if record_id in seen:
            raise PotentialResponseReportError(
                "Reviewed complete model record order contains a duplicate."
            )
        seen.add(record_id)
    return model


def _reviewed_data_source_map(
    result_projection: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    observations = result_projection.get("observations")
    if not isinstance(observations, list):
        raise PotentialResponseReportError(
            "Reviewed result has no admitted source observations."
        )
    result: dict[str, Mapping[str, Any]] = {}
    for item in observations:
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(
                "Reviewed result source observations are malformed."
            )
        record_id = item.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            raise PotentialResponseReportError(
                "Reviewed result source observation has no admitted record_id."
            )
        if record_id in result:
            raise PotentialResponseReportError(
                "Reviewed result source observations contain a duplicate record_id."
            )
        result[record_id] = item
    return result


def _reviewed_data_require_same_voltage(
    location: str,
    *values: object,
) -> object:
    present = [value for value in values if value is not None]
    if not present:
        return None
    first = present[0]
    if any(value != first for value in present[1:]):
        raise PotentialResponseReportError(
            f"{location} has inconsistent stored voltage bindings."
        )
    return first


def _reviewed_data_find_record(
    derived_model: Mapping[str, Any],
    record_id: str,
) -> Mapping[str, Any]:
    records = derived_model.get("records")
    if not isinstance(records, list):
        raise PotentialResponseReportError(
            "Reviewed derivative has no admitted model record projection."
        )
    matches = [
        item
        for item in records
        if isinstance(item, Mapping) and item.get("record_id") == record_id
    ]
    if len(matches) != 1:
        raise PotentialResponseReportError(
            f"Reviewed CSV selection does not resolve record_id {record_id!r}."
        )
    return matches[0]


def _reviewed_data_declared_candidates(
    result_projection: Mapping[str, Any],
) -> dict[str, str]:
    settings = result_projection.get("settings")
    bands = settings.get("bands") if isinstance(settings, Mapping) else None
    if not isinstance(bands, list) or not bands:
        raise PotentialResponseReportError(
            "Reviewed result has no settings-bound candidate bands."
        )
    result: dict[str, str] = {}
    for index, band in enumerate(bands):
        if not isinstance(band, Mapping):
            raise PotentialResponseReportError(
                f"Reviewed settings band {index} is malformed."
            )
        raw_role = band.get("role")
        candidate = band.get("candidate_id")
        if not isinstance(raw_role, str) or not raw_role.strip():
            raise PotentialResponseReportError(
                f"Reviewed settings band {index} has no role."
            )
        if not isinstance(candidate, str) or not candidate.strip():
            raise PotentialResponseReportError(
                f"Reviewed settings band {index} has no candidate."
            )
        role = canonical_role(raw_role)
        if role in result:
            raise PotentialResponseReportError(
                f"Reviewed settings role {role!r} is duplicated."
            )
        result[role] = candidate
    return result


def _reviewed_data_component_rows(
    *,
    selection: PotentialFigureSelection,
    result_projection: Mapping[str, Any],
    derived_model: Mapping[str, Any],
    source_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, object]]:
    role = selection.component_role
    candidate = selection.component_candidate_id
    if role is None or candidate is None:
        raise PotentialResponseReportError(
            "Reviewed component CSV selection requires role and candidate."
        )
    declared = _reviewed_data_declared_candidates(result_projection)
    if declared.get(role) != candidate:
        raise PotentialResponseReportError(
            "Reviewed component CSV selection does not match sealed settings."
        )
    selected_record = _reviewed_data_find_record(derived_model, selection.record_id or "")
    source_id = selection.record_id or ""
    source = source_by_id.get(source_id)
    if source is None:
        raise PotentialResponseReportError(
            f"Reviewed component source {source_id!r} is not admitted."
        )
    source_context = _reviewed_data_source_context(source, source_id)
    spot_id = _reviewed_data_spot_id(source)
    record_status = selected_record.get("status")
    record_reason = selected_record.get("reason")
    if not isinstance(record_status, str):
        raise PotentialResponseReportError("Reviewed component record status is malformed.")
    if record_reason is not None and not isinstance(record_reason, str):
        raise PotentialResponseReportError("Reviewed component record reason is malformed.")
    component = selected_record.get("components", {}).get(role) if isinstance(
        selected_record.get("components"), Mapping
    ) else None
    if component is not None and not isinstance(component, Mapping):
        raise PotentialResponseReportError("Reviewed component projection is malformed.")
    if record_status == "available" and component is None:
        raise PotentialResponseReportError(
            "Reviewed available component record has no selected component."
        )
    _reviewed_data_require_same_voltage(
        "Reviewed component",
        selected_record.get("voltage"),
        source.get("voltage"),
    )
    if isinstance(component, Mapping):
        if component.get("role") != role or component.get("candidate_id") != candidate:
            raise PotentialResponseReportError(
                "Reviewed component role/candidate projection is inconsistent."
            )
    detection = (
        component.get("detection_evidence")
        if isinstance(component, Mapping)
        else None
    )
    detection_reason = (
        detection.get("reason") if isinstance(detection, Mapping) else None
    )
    area_value = component.get("full_axis_area") if isinstance(component, Mapping) else None
    area_status = (
        component.get("area_status") if isinstance(component, Mapping) else record_status
    )
    width_value = (
        component.get("observed_fwhm_cm1") if isinstance(component, Mapping) else None
    )
    width_status = (
        component.get("observed_fwhm_status")
        if isinstance(component, Mapping)
        else record_status
    )
    if not isinstance(area_status, str) or not isinstance(width_status, str):
        raise PotentialResponseReportError(
            "Reviewed component status fields are malformed."
        )
    area_reason = detection_reason if isinstance(detection_reason, str) else None
    if area_value is None and area_reason is None:
        area_reason = record_reason
    width_reason = record_reason if width_value is None else None
    if width_value is None and isinstance(component, Mapping):
        continuous = component.get("continuous_envelope")
        continuous_reason = (
            continuous.get("reason")
            if isinstance(continuous, Mapping)
            else None
        )
        if isinstance(continuous_reason, str):
            width_reason = continuous_reason
    scope = {
        **_reviewed_data_model_context(derived_model),
        "binding_kind": "selected_single_source",
        "family": "area_widths",
        "variant": "component",
        "source": source_context,
        "record": {
            "record_id": source_id,
            "status": record_status,
            "reason": record_reason,
            "voltage_V": selected_record.get(
                "voltage",
                source.get("voltage"),
            ),
        },
        "component": {
            "role_id": role,
            "candidate_id": candidate,
            "area_status": area_status,
            "detection_evidence": detection,
            "separation_status": (
                component.get("separation_status")
                if isinstance(component, Mapping)
                else None
            ),
            "observed_fwhm_status": width_status,
        },
        "units": {
            "full_axis_area": "counts*cm^-1",
            "observed_fwhm_cm1": "cm^-1",
        },
    }
    scope_binding = _reviewed_data_scope_json(scope, "component scope binding")
    voltage = selected_record.get("voltage", source.get("voltage"))
    return [
        _reviewed_data_row(
            source_id=source_id,
            spot_id=spot_id,
            group_id=selection.group_id,
            model_id=selection.model_id,
            observable="full_axis_area",
            unit="counts*cm^-1",
            status=area_status,
            reason=area_reason,
            observable_value=area_value,
            voltage_v=voltage,
            role_id=role,
            candidate_id=candidate,
            binding_kind="selected_single_source",
            scope_binding=scope_binding,
        ),
        _reviewed_data_row(
            source_id=source_id,
            spot_id=spot_id,
            group_id=selection.group_id,
            model_id=selection.model_id,
            observable="observed_fwhm_cm1",
            unit="cm^-1",
            status=width_status,
            reason=width_reason,
            observable_value=width_value,
            voltage_v=voltage,
            role_id=role,
            candidate_id=candidate,
            binding_kind="selected_single_source",
            scope_binding=scope_binding,
        ),
    ]


def _reviewed_data_ratio_rows(
    *,
    selection: PotentialFigureSelection,
    result_projection: Mapping[str, Any],
    derived_model: Mapping[str, Any],
    source_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, object]]:
    numerator = selection.ratio_numerator
    denominator = selection.ratio_denominator
    if numerator is None or denominator is None or numerator == denominator:
        raise PotentialResponseReportError(
            "Reviewed ratio CSV selection requires an ordered pair of distinct components."
        )
    declared = _reviewed_data_declared_candidates(result_projection)
    if numerator not in set(declared) | {"CC_total"} or denominator not in set(
        declared
    ) | {"CC_total"}:
        raise PotentialResponseReportError(
            "Reviewed ratio CSV selection does not match sealed settings."
        )
    selected_record = _reviewed_data_find_record(derived_model, selection.record_id or "")
    source_id = selection.record_id or ""
    source = source_by_id.get(source_id)
    if source is None:
        raise PotentialResponseReportError(
            f"Reviewed ratio source {source_id!r} is not admitted."
        )
    source_context = _reviewed_data_source_context(source, source_id)
    spot_id = _reviewed_data_spot_id(source)
    record_status = selected_record.get("status")
    record_reason = selected_record.get("reason")
    if not isinstance(record_status, str):
        raise PotentialResponseReportError("Reviewed ratio record status is malformed.")
    _reviewed_data_require_same_voltage(
        "Reviewed ratio",
        selected_record.get("voltage"),
        source.get("voltage"),
    )
    ratios = derived_model.get("ratios")
    ratio_id = f"{numerator}/{denominator}"
    ratio: Mapping[str, Any] | None = None
    ratio_row: Mapping[str, Any] | None = None
    if record_status == "available":
        if not isinstance(ratios, Mapping):
            raise PotentialResponseReportError("Reviewed ratio projection is missing.")
        raw_ratio = ratios.get(ratio_id)
        if not isinstance(raw_ratio, Mapping):
            raise PotentialResponseReportError(
                f"Reviewed stored area ratio {ratio_id!r} is missing."
            )
        ratio = raw_ratio
        series = ratio.get("series")
        if not isinstance(series, list):
            raise PotentialResponseReportError("Reviewed ratio series is malformed.")
        matches = [
            item
            for item in series
            if isinstance(item, Mapping) and item.get("record_id") == source_id
        ]
        if len(matches) != 1:
            raise PotentialResponseReportError(
                f"Reviewed ratio {ratio_id!r} does not resolve one selected source."
            )
        ratio_row = matches[0]
        _reviewed_data_require_same_voltage(
            "Reviewed ratio",
            selected_record.get("voltage"),
            source.get("voltage"),
            ratio_row.get("voltage"),
        )
    ratio_status = (
        ratio_row.get("status")
        if isinstance(ratio_row, Mapping)
        else record_status
    )
    log_status = (
        ratio_row.get("log_status")
        if isinstance(ratio_row, Mapping)
        else record_status
    )
    value = ratio_row.get("value") if isinstance(ratio_row, Mapping) else None
    log_ratio = ratio_row.get("log_ratio") if isinstance(ratio_row, Mapping) else None
    if not isinstance(ratio_status, str) or not isinstance(log_status, str):
        raise PotentialResponseReportError("Reviewed ratio status fields are malformed.")
    if value is None and ratio_status == "available":
        raise PotentialResponseReportError(
            "Reviewed available ratio has no stored value."
        )
    if log_ratio is None and log_status == "available":
        raise PotentialResponseReportError(
            "Reviewed available log ratio has no stored value."
        )
    value_reason = (
        None
        if ratio_status == "available"
        else (ratio_status or record_reason)
    )
    log_reason = (
        None
        if log_status == "available"
        else (log_status or record_reason)
    )
    scope = {
        **_reviewed_data_model_context(derived_model),
        "binding_kind": "selected_single_source",
        "family": "area_widths",
        "variant": "ordered_ratio",
        "source": source_context,
        "record": {
            "record_id": source_id,
            "status": record_status,
            "reason": record_reason,
            "voltage_V": selected_record.get(
                "voltage",
                source.get("voltage"),
            ),
        },
        "ratio": {
            "ratio_numerator": numerator,
            "ratio_denominator": denominator,
            "epsilon": ratio.get("epsilon") if ratio is not None else None,
            "status": ratio_status,
            "log_status": log_status,
        },
        "units": {"value": "1", "log_ratio": "1"},
    }
    scope_binding = _reviewed_data_scope_json(scope, "ratio scope binding")
    voltage = selected_record.get("voltage", source.get("voltage"))
    return [
        _reviewed_data_row(
            source_id=source_id,
            spot_id=spot_id,
            group_id=selection.group_id,
            model_id=selection.model_id,
            observable="value",
            unit="1",
            status=ratio_status,
            reason=value_reason,
            observable_value=value,
            voltage_v=voltage,
            ratio_numerator=numerator,
            ratio_denominator=denominator,
            binding_kind="selected_single_source",
            scope_binding=scope_binding,
        ),
        _reviewed_data_row(
            source_id=source_id,
            spot_id=spot_id,
            group_id=selection.group_id,
            model_id=selection.model_id,
            observable="log_ratio",
            unit="1",
            status=log_status,
            reason=log_reason,
            observable_value=log_ratio,
            voltage_v=voltage,
            ratio_numerator=numerator,
            ratio_denominator=denominator,
            binding_kind="selected_single_source",
            scope_binding=scope_binding,
        ),
    ]


def _reviewed_data_shapley_rows(
    *,
    selection: PotentialFigureSelection,
    result_projection: Mapping[str, Any],
    derived_model: Mapping[str, Any],
    source_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, object]]:
    target_id = selection.record_id
    if target_id is None:
        raise PotentialResponseReportError(
            "Reviewed Shapley CSV selection requires a target record."
        )
    full_model = _reviewed_data_find_full_model(result_projection, selection)
    target_record = _reviewed_data_find_record(full_model, target_id)
    counterfactuals = derived_model.get("counterfactuals")
    if not isinstance(counterfactuals, Mapping):
        raise PotentialResponseReportError(
            "Reviewed Shapley derivative has no counterfactual projection."
        )
    if counterfactuals.get("status") != "available":
        reason = counterfactuals.get("reason")
        raise PotentialResponseReportError(
            "Reviewed Shapley CSV requires available counterfactual evidence"
            + (f": {reason}" if isinstance(reason, str) else ".")
        )
    reference_id = counterfactuals.get("reference_record_id")
    if not isinstance(reference_id, str) or not reference_id:
        raise PotentialResponseReportError(
            "Reviewed Shapley counterfactual has no reference record."
        )
    target_source = source_by_id.get(target_id)
    reference_source = source_by_id.get(reference_id)
    if target_source is None or reference_source is None:
        raise PotentialResponseReportError(
            "Reviewed Shapley target/reference is not an admitted source."
        )
    model_records = full_model.get("records")
    admitted_model_ids = {
        item.get("record_id")
        for item in model_records
        if isinstance(item, Mapping)
    } if isinstance(model_records, list) else set()
    if target_id not in admitted_model_ids or reference_id not in admitted_model_ids:
        raise PotentialResponseReportError(
            "Reviewed Shapley target/reference is outside model scope."
        )
    raw_records = counterfactuals.get("records")
    if not isinstance(raw_records, list):
        raise PotentialResponseReportError(
            "Reviewed Shapley counterfactual records are malformed."
        )
    target_rows: list[Mapping[str, Any]] = []
    seen_counterfactual_ids: set[str] = set()
    for index, item in enumerate(raw_records):
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(
                f"Reviewed Shapley counterfactual record {index} is malformed."
            )
        row_id = item.get("record_id")
        if not isinstance(row_id, str) or not row_id:
            raise PotentialResponseReportError(
                f"Reviewed Shapley counterfactual record {index} has no record_id."
            )
        if row_id in seen_counterfactual_ids:
            raise PotentialResponseReportError(
                "Reviewed Shapley counterfactual records contain a duplicate."
            )
        seen_counterfactual_ids.add(row_id)
        if row_id not in admitted_model_ids:
            raise PotentialResponseReportError(
                "Reviewed Shapley counterfactual record is outside model scope."
            )
        if row_id == target_id:
            target_rows.append(item)
    if len(target_rows) != 1:
        raise PotentialResponseReportError(
            "Reviewed Shapley target does not resolve one stored record."
        )
    target_row = target_rows[0]
    target_voltage = target_row.get("voltage")
    _reviewed_data_require_same_voltage(
        "Reviewed Shapley target",
        target_record.get("voltage"),
        target_source.get("voltage"),
        target_voltage,
    )
    reference_record = _reviewed_data_find_record(full_model, reference_id)
    _reviewed_data_require_same_voltage(
        "Reviewed Shapley reference",
        reference_record.get("voltage"),
        reference_source.get("voltage"),
        counterfactuals.get("reference_voltage"),
    )
    target_source_context = _reviewed_data_source_context(target_source, target_id)
    reference_source_context = _reviewed_data_source_context(
        reference_source,
        reference_id,
    )
    quantities: dict[str, object] = {}
    raw_shapley = target_row.get("shapley")
    target_status = target_row.get("status")
    target_reason = target_row.get("reason")
    if not isinstance(target_status, str):
        raise PotentialResponseReportError("Reviewed Shapley target status is malformed.")
    for quantity in _REVIEWED_DATA_SHAPLEY_QUANTITIES:
        quantity_value = raw_shapley.get(quantity) if isinstance(raw_shapley, Mapping) else None
        if not isinstance(quantity_value, Mapping):
            if target_status == "unavailable":
                quantities[quantity] = {
                    "status": target_status,
                    "reason": target_reason,
                }
                continue
            raise PotentialResponseReportError(
                f"Reviewed Shapley quantity {quantity!r} is missing."
            )
        status = quantity_value.get("status")
        if not isinstance(status, str):
            raise PotentialResponseReportError(
                f"Reviewed Shapley quantity {quantity!r} has no status."
            )
        if status == "unavailable":
            quantities[quantity] = {
                "status": status,
                "reason": quantity_value.get("reason"),
            }
            continue
        if status != "available":
            raise PotentialResponseReportError(
                f"Reviewed Shapley quantity {quantity!r} has unsupported status."
            )
        values = quantity_value.get("values")
        if not isinstance(values, Mapping) or set(values) != set(
            _REVIEWED_DATA_SHAPLEY_FEATURES
        ):
            raise PotentialResponseReportError(
                f"Reviewed Shapley quantity {quantity!r} has incomplete features."
            )
        quantities[quantity] = {
            "status": status,
            "reason": None,
            "values": dict(values),
            "base_value": quantity_value.get("base_value"),
            "full_value": quantity_value.get("full_value"),
            "sum_of_effects": quantity_value.get("sum_of_effects"),
            "conservation_residual": quantity_value.get("conservation_residual"),
            "conservation": quantity_value.get("conservation"),
            "permutations": quantity_value.get("permutations"),
        }
    scope_base = {
        **_reviewed_data_model_context(
            derived_model,
            model_context=full_model,
        ),
        "binding_kind": "target_reference_contrast",
        "family": "counterfactual_shapley",
        "feature_convention": counterfactuals.get("feature_convention"),
        "sign": counterfactuals.get("sign"),
        "reference_voltage": counterfactuals.get("reference_voltage"),
        "reference_record_id": reference_id,
        "target_record_id": target_id,
        "target": target_source_context,
        "reference": reference_source_context,
        "quantities": quantities,
        "causal_label": counterfactuals.get("causal_label"),
        "normalization": counterfactuals.get("normalization"),
        "reference_cc_integral": counterfactuals.get("reference_cc_integral"),
        "features": counterfactuals.get("features"),
        "model_record_order": [
            item["record_id"]
            for item in model_records
            if isinstance(item, Mapping)
        ],
    }
    rows: list[dict[str, object]] = []
    for quantity in _REVIEWED_DATA_SHAPLEY_QUANTITIES:
        quantity_value = quantities[quantity]
        if not isinstance(quantity_value, Mapping):
            raise AssertionError("Reviewed Shapley quantity context is malformed.")
        status = quantity_value["status"]
        reason = quantity_value.get("reason")
        values = quantity_value.get("values")
        available = (
            target_status == "available"
            and status == "available"
            and quantity_value.get("conservation") is True
        )
        if status == "available" and not available:
            status = "unavailable"
            reason = (
                target_reason or "target_unavailable"
                if target_status != "available"
                else "conservation_false"
            )
        for feature in _REVIEWED_DATA_SHAPLEY_FEATURES:
            scope = {
                **scope_base,
                "quantity": quantity,
                "feature": feature,
            }
            rows.append(
                _reviewed_data_row(
                    source_id=None,
                    spot_id=None,
                    group_id=selection.group_id,
                    model_id=selection.model_id,
                    observable=quantity,
                    unit="cm^-1",
                    status=status,
                    reason=reason if isinstance(reason, str) else None,
                    observable_value=(
                        values.get(feature)
                        if available and isinstance(values, Mapping)
                        else None
                    ),
                    voltage_v=target_voltage,
                    feature=feature,
                    binding_kind="target_reference_contrast",
                    scope_binding=_reviewed_data_scope_json(
                        scope,
                        "Shapley scope binding",
                    ),
                )
            )
    return rows


def _reviewed_data_family_rows(
    prepared: PreparedPotentialFigure,
) -> tuple[list[dict[str, object]], CReferenceBundle]:
    if not isinstance(prepared, PreparedPotentialFigure):
        raise TypeError(
            "Reviewed CSV companion preparation requires PreparedPotentialFigure."
        )
    # Reapply the existing immutable cross-reference and producer-payload
    # checks.  The companion is a projection of the sealed refs, never a raw
    # payload entrypoint or a ref rebuild.
    references = CReferenceBundle(prepared.result_ref, prepared.evidence_ref)
    result_projection = _c_plain(references.result_ref.projection)
    evidence_projection = _c_plain(references.evidence_ref.projection)
    _producer_payload = (
        evidence_projection.get("producer_payload")
        if isinstance(evidence_projection, Mapping)
        else None
    )
    if not isinstance(_producer_payload, Mapping):
        raise PotentialResponseReportError(
            "Reviewed evidence does not contain a complete producer payload."
        )
    selection = prepared.selection
    if selection.figure_id == "native_fit_residual":
        _group, model, record = _selected_native_fit_record(
            _producer_payload,
            group_id=selection.group_id,
            model_id=selection.model_id,
            record_id=selection.record_id,
        )
        source_by_id = _reviewed_data_source_map(result_projection)
        source = source_by_id.get(selection.record_id)
        if source is None:
            raise PotentialResponseReportError(
                "Reviewed native selection has no admitted source observation."
            )
        scope = _reviewed_data_scope_json(
            {
                "schema_version": _REVIEWED_DATA_SCOPE_VERSION,
                "binding_kind": "selected_single_source",
                "source": _reviewed_data_source_context(source, selection.record_id),
                "selection": selection.to_dict(),
                "model_status": model.get("status"),
                "model_flags": model.get("flags"),
                "status_scope": "record" if "status" in record else "model",
                "result_sha256": references.result_ref.sha256,
                "evidence_sha256": references.evidence_ref.sha256,
            },
            "native.scope_binding",
        )
        series = [
            ("observed_intensity", record["y"], "counts", None),
            ("fitted_intensity", record["fitted"], "counts", None),
            ("background_intensity", record.get("baseline"), "counts", None),
            ("residual", record["residual"], "counts", None),
            ("whitened_residual", record.get("whitened_residual"), "1", None),
        ]
        series.extend(
            ("component_intensity", values, "counts", f"component_{index + 1}")
            for index, values in enumerate(record.get("components", ()))
        )
        rows = []
        for observable, values, unit, feature in series:
            if values is None:
                continue
            if len(values) != len(record["x"]):
                raise PotentialResponseReportError(
                    "Reviewed native series does not match its native axis."
                )
            for axis, value in zip(record["x"], values):
                rows.append(_reviewed_data_row(
                    source_id=selection.record_id,
                    spot_id=_reviewed_data_spot_id(source),
                    group_id=selection.group_id,
                    model_id=selection.model_id,
                    observable=observable,
                    unit=unit,
                    status=record["status"] if "status" in record else model["status"],
                    reason=record.get("reason"),
                    observable_value=value,
                    axis_x_cm1=axis,
                    voltage_v=record.get("voltage"),
                    feature=feature,
                    binding_kind="selected_single_source",
                    scope_binding=scope,
                ))
        return rows, references
    if selection.figure_id == "voltage_trajectories":
        selected = _selected_voltage_trajectory_records(
            _producer_payload,
            group_id=selection.group_id,
            model_id=selection.model_id,
            record_ids=selection.record_ids,
            component_role=selection.component_role,
            component_candidate_id=selection.component_candidate_id,
        )
        if selection.trajectory_content == "component_metrics":
            points = _selected_component_metric_rows(selected)
        else:
            points = []
            for record, index in zip(
                selected["selected_records"], selected["selected_indices"], strict=True,
            ):
                for observable, key in (
                    ("fitted_center_cm1", "fitted_centers"),
                    ("free_center_cm1", "free_centers"),
                    ("imposed_linear_center_cm1", "imposed_linear"),
                    ("imposed_quadratic_center_cm1", "imposed_quadratic"),
                ):
                    values = selected[key]
                    if values is None and key != "fitted_centers":
                        continue
                    value = values[index] if values is not None else None
                    points.append({
                        "record_id": record["record_id"],
                        "voltage": record.get("voltage"),
                        "observable": observable,
                        "unit": "cm^-1",
                        "value": value,
                        "status": selected["trajectory_status"] if value is not None else "unavailable",
                        "reason": None if value is not None else selected["trajectories"].get("reason", "stored_value_unavailable"),
                    })
            registration_by_id = {
                row["record_id"]: row for row in selected["selected_registration"]
            }
            for record in selected["selected_records"]:
                registration = registration_by_id.get(record["record_id"], {})
                points.append({
                    "record_id": record["record_id"],
                    "voltage": record.get("voltage"),
                    "observable": "registration_shift_cm1",
                    "unit": "cm^-1",
                    "value": registration.get("shift_cm1"),
                    "status": registration.get("status", selected["registration_status"]),
                    "reason": registration.get("reason", selected["registration"].get("reason")),
                })
        source_by_id = _reviewed_data_source_map(result_projection)
        rows = []
        for point in points:
            source = source_by_id.get(point["record_id"])
            if source is None:
                raise PotentialResponseReportError("Reviewed trajectory source is not admitted.")
            _reviewed_data_require_same_voltage(
                "Reviewed trajectory", point["voltage"], source.get("voltage"),
            )
            scope = _reviewed_data_scope_json({
                "schema_version": _REVIEWED_DATA_SCOPE_VERSION,
                "binding_kind": "selected_ordered_sources",
                "source": _reviewed_data_source_context(source, point["record_id"]),
                "selection": selection.to_dict(),
                "model_status": selected["model"].get("status"),
                "model_flags": selected["model"].get("flags"),
                "u0": selected["trajectories"].get("u0"),
                "reference_record_id": selected["trajectories"].get("u_ref_record_id"),
                "result_sha256": references.result_ref.sha256,
                "evidence_sha256": references.evidence_ref.sha256,
            }, "trajectory.scope_binding")
            rows.append(_reviewed_data_row(
                source_id=point["record_id"],
                spot_id=_reviewed_data_spot_id(source),
                group_id=selection.group_id,
                model_id=selection.model_id,
                observable=point["observable"],
                unit=point["unit"],
                status=point["status"],
                reason=point["reason"],
                observable_value=point["value"],
                voltage_v=point["voltage"],
                role_id=selection.component_role,
                candidate_id=selection.component_candidate_id,
                binding_kind="selected_ordered_sources",
                scope_binding=scope,
            ))
        return rows, references
    if selection.figure_id not in {"area_widths", "counterfactual_shapley"}:
        raise PotentialResponseReportError(
            "Reviewed CSV companion family is unsupported for "
            f"{selection.figure_id!r}."
        )
    derived_model = _reviewed_data_find_derived_model(result_projection, selection)
    source_by_id = _reviewed_data_source_map(result_projection)
    if selection.figure_id == "area_widths":
        if selection.component_role is not None:
            rows = _reviewed_data_component_rows(
                selection=selection,
                result_projection=result_projection,
                derived_model=derived_model,
                source_by_id=source_by_id,
            )
        else:
            rows = _reviewed_data_ratio_rows(
                selection=selection,
                result_projection=result_projection,
                derived_model=derived_model,
                source_by_id=source_by_id,
            )
    else:
        rows = _reviewed_data_shapley_rows(
            selection=selection,
            result_projection=result_projection,
            derived_model=derived_model,
            source_by_id=source_by_id,
        )
    if not rows:
        raise PotentialResponseReportError(
            "Reviewed CSV companion projection produced no rows."
        )
    return rows, references


_REVIEWED_DATA_SPOT_STRATUM_FIELDS = (
    "metal",
    "compound",
    "cohort",
    "electrode_id",
    "batch_id",
)


def _reviewed_data_producer_stratum(
    producer_payload: Mapping[str, Any],
    group_id: str,
) -> dict[str, str]:
    # SPOT summaries carry no group_id: the producer keys them by this exact
    # identity-stratum rule over its groups (missing field -> "unknown"; see
    # potential_response_observables.spot_summaries).  The same rule is applied
    # to the hash-bound producer payload so that only summaries of the selected
    # group's stratum attach to the figure.
    groups = producer_payload.get("groups")
    matches = (
        [
            group
            for group in groups
            if isinstance(group, Mapping) and group.get("group_id") == group_id
        ]
        if isinstance(groups, list)
        else []
    )
    if len(matches) != 1:
        raise PotentialResponseReportError(
            "Reviewed SPOT-summary binding does not resolve one producer group."
        )
    identity = matches[0].get("identity", {})
    if not isinstance(identity, Mapping):
        raise PotentialResponseReportError(
            "Reviewed SPOT-summary producer group identity is malformed."
        )
    return {
        name: str(identity.get(name, "unknown"))
        for name in _REVIEWED_DATA_SPOT_STRATUM_FIELDS
    }


def _reviewed_data_spot_summary_uncertainties(
    summary: Mapping[str, Any],
    index: int,
) -> tuple[TypedUncertainty, TypedUncertainty, TypedUncertainty]:
    single_spot_status = summary.get("single_spot_status")
    n_used = summary.get("n_used")

    def missing_reason(name: str) -> str:
        # The stored single-SPOT status explains a null SD/SEM for one used
        # SPOT; with no used SPOT the producer records no status.
        if single_spot_status is not None:
            return str(single_spot_status)
        if n_used == 0:
            return REASON_NO_USED_SPOTS
        raise PotentialResponseReportError(
            f"Reviewed SPOT summary {index} has no stored {name} and no recorded reason."
        )

    t_ci = summary.get("t_ci")
    if not isinstance(t_ci, Mapping):
        raise PotentialResponseReportError(
            f"Reviewed SPOT summary {index} has no stored interval projection."
        )
    available = t_ci.get("status") == "available"
    sd = summary.get("sd_ddof1")
    sem = summary.get("sem")
    try:
        return (
            typed_uncertainty(
                "c.spot_summary.sd_ddof1",
                value=sd,
                reason=None if sd is not None else missing_reason("sd_ddof1"),
            ),
            typed_uncertainty(
                "c.spot_summary.sem",
                value=sem,
                reason=None if sem is not None else missing_reason("sem"),
            ),
            typed_uncertainty(
                "c.spot_summary.t_ci",
                lower=t_ci.get("lower"),
                upper=t_ci.get("upper"),
                # The level is copied only from a stored available interval.
                confidence_level=t_ci.get("confidence_level") if available else None,
                reason=None if available else str(t_ci.get("status")),
            ),
        )
    except ValueError as error:
        raise PotentialResponseReportError(
            f"Reviewed SPOT summary {index} uncertainty is inconsistent: {error}"
        ) from error


def _reviewed_data_spot_summary_rows(
    *,
    selection: PotentialFigureSelection,
    result_projection: Mapping[str, Any],
    producer_payload: Mapping[str, Any],
    references: CReferenceBundle,
) -> list[dict[str, object]]:
    """Project stored SPOT-summary SD, SEM and t-interval rows (D-1).

    A summary attaches when its model matches the selection, its identity
    stratum equals the selected group's producer stratum, and, for a
    role-bound selection, its role matches.  Every value is a copy of the
    sealed result projection; nothing is estimated here.
    """

    diagnostics = result_projection.get("diagnostics")
    summaries = (
        diagnostics.get("spot_summaries") if isinstance(diagnostics, Mapping) else None
    )
    if not isinstance(summaries, list):
        raise PotentialResponseReportError(
            "Reviewed result has no SPOT-summary projection."
        )
    if not summaries:
        return []
    stratum = _reviewed_data_producer_stratum(producer_payload, selection.group_id)
    rows: list[dict[str, object]] = []
    model_seen = False
    stratum_seen = False
    for index, summary in enumerate(summaries):
        if not isinstance(summary, Mapping):
            raise PotentialResponseReportError(
                f"Reviewed SPOT summary {index} is malformed."
            )
        if summary.get("model_id") != selection.model_id:
            continue
        model_seen = True
        identity = summary.get("identity")
        # The producer always records all five stratum fields; a summary of
        # the selected model without them cannot be bound to any stratum.
        if not isinstance(identity, Mapping) or any(
            name not in identity for name in _REVIEWED_DATA_SPOT_STRATUM_FIELDS
        ):
            raise PotentialResponseReportError(
                f"Reviewed SPOT summary {index} lacks its identity stratum fields."
            )
        if any(identity.get(name) != value for name, value in stratum.items()):
            continue
        stratum_seen = True
        if (
            selection.component_role is not None
            and summary.get("role") != selection.component_role
        ):
            continue
        quantity = summary.get("quantity")
        unit = summary.get("units")
        status = summary.get("status")
        if not isinstance(quantity, str) or not quantity:
            raise PotentialResponseReportError(
                f"Reviewed SPOT summary {index} has no stored quantity."
            )
        if not isinstance(unit, str) or not unit:
            raise PotentialResponseReportError(
                f"Reviewed SPOT summary {index} has no stored unit."
            )
        if not isinstance(status, str):
            raise PotentialResponseReportError(
                f"Reviewed SPOT summary {index} has no stored status."
            )
        uncertainties = _reviewed_data_spot_summary_uncertainties(summary, index)
        t_ci = summary["t_ci"]
        interval_available = t_ci.get("status") == "available"
        scope_binding = _reviewed_data_scope_json(
            {
                "schema_version": _REVIEWED_DATA_SCOPE_VERSION,
                "binding_kind": "spot_summary",
                "selection": selection.to_dict(),
                "summary_index": index,
                "stratum": dict(stratum),
                "stratum_rule": SPOT_STRATUM_RULE,
                "summary_scope": summary.get("scope"),
                "scope_fields": summary.get("scope_fields"),
                "n_used": summary.get("n_used"),
                "n_expected": summary.get("n_expected"),
                "n_expected_known": summary.get("n_expected_known"),
                "n_unidentified_rows": summary.get("n_unidentified_rows"),
                "denominator_status": summary.get("denominator_status"),
                "equal_spot_weights": summary.get("equal_spot_weights"),
                "single_spot_status": summary.get("single_spot_status"),
                "approved_band_only": summary.get("approved_band_only"),
                "calibrated_coverage": summary.get("calibrated_coverage"),
                "replication_caveat": summary.get("replication_caveat"),
                "spot_independence": SPOT_INDEPENDENCE_NOT_ESTABLISHED,
                "quantity_scope": summary.get("quantity_scope"),
                "reference_voltage": summary.get("reference_voltage"),
                "reference_covariance_status": summary.get(
                    "reference_covariance_status"
                ),
                "t_ci_status": t_ci.get("status"),
                "df": t_ci.get("df"),
                "requested_confidence_level": (
                    None if interval_available else t_ci.get("confidence_level")
                ),
                "result_sha256": references.result_ref.sha256,
                "evidence_sha256": references.evidence_ref.sha256,
            },
            "SPOT-summary scope binding",
        )
        for uncertainty in uncertainties:
            rows.append(
                _reviewed_data_row(
                    source_id=None,
                    spot_id=None,
                    group_id=None,
                    model_id=selection.model_id,
                    observable=quantity,
                    unit=unit,
                    status=status,
                    reason=None,
                    observable_value=summary.get("mean"),
                    voltage_v=summary.get("voltage"),
                    role_id=summary.get("role"),
                    binding_kind="spot_summary",
                    scope_binding=scope_binding,
                    uncertainty=uncertainty,
                )
            )
    if model_seen and not stratum_seen:
        # The producer emits summaries for every stratum of every group and
        # model, so the selected group's stratum is always present; a miss
        # means the stratum rule and the sealed summaries disagree.
        raise PotentialResponseReportError(
            "Reviewed SPOT summaries exist for the selected model but none "
            "match the selected group's identity stratum."
        )
    return rows


def _reviewed_data_rows(
    prepared: PreparedPotentialFigure,
) -> tuple[list[dict[str, object]], CReferenceBundle]:
    rows, references = _reviewed_data_family_rows(prepared)
    result_projection = _c_plain(references.result_ref.projection)
    evidence_projection = _c_plain(references.evidence_ref.projection)
    producer_payload = evidence_projection.get("producer_payload")
    if not isinstance(producer_payload, Mapping):
        raise PotentialResponseReportError(
            "Reviewed evidence does not contain a complete producer payload."
        )
    rows.extend(
        _reviewed_data_spot_summary_rows(
            selection=prepared.selection,
            result_projection=result_projection,
            producer_payload=producer_payload,
            references=references,
        )
    )
    return rows, references


def _reviewed_data_csv_bytes(
    rows: Sequence[Mapping[str, object]],
) -> bytes:
    import io

    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(_REVIEWED_DATA_COLUMNS)
    for index, row in enumerate(rows):
        if tuple(row) != _REVIEWED_DATA_COLUMNS:
            raise PotentialResponseReportError(
                f"Reviewed CSV row {index} does not match the closed schema."
            )
        writer.writerow([row[name] for name in _REVIEWED_DATA_COLUMNS])
    return stream.getvalue().encode("utf-8")


@dataclass(frozen=True, slots=True)
class PreparedPotentialFigureData:
    """Immutable reviewed CSV bytes bound to one prepared figure."""

    prepared: PreparedPotentialFigure
    _csv_bytes: bytes = dataclass_field(init=False, repr=False)
    csv_sha256: str = dataclass_field(init=False)
    byte_length: int = dataclass_field(init=False)
    _descriptor_bytes: bytes = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.prepared, PreparedPotentialFigure):
            raise TypeError(
                "PreparedPotentialFigureData requires PreparedPotentialFigure."
            )
        rows, references = _reviewed_data_rows(self.prepared)
        data = _reviewed_data_csv_bytes(rows)
        digest = hashlib.sha256(data).hexdigest()
        descriptor = {
            "schema_version": _REVIEWED_DATA_SCHEMA_VERSION,
            "columns": list(_REVIEWED_DATA_COLUMNS),
            "row_count": len(rows),
            "byte_length": len(data),
            "sha256": digest,
            "result_sha256": references.result_ref.sha256,
            "evidence_sha256": references.evidence_ref.sha256,
            "prepared_sha256": self.prepared.prepared_sha256,
            "selection": self.prepared.selection.to_dict(),
        }
        object.__setattr__(self, "_csv_bytes", data)
        object.__setattr__(self, "csv_sha256", digest)
        object.__setattr__(self, "byte_length", len(data))
        object.__setattr__(
            self, "_descriptor_bytes", canonical_json_bytes(descriptor),
        )

    @property
    def csv_bytes(self) -> bytes:
        return self._csv_bytes

    @property
    def result_sha256(self) -> str:
        return self.prepared.result_sha256

    @property
    def evidence_sha256(self) -> str:
        return self.prepared.evidence_sha256

    @property
    def prepared_sha256(self) -> str:
        return self.prepared.prepared_sha256

    @property
    def selection(self) -> PotentialFigureSelection:
        return self.prepared.selection

    @property
    def columns(self) -> tuple[str, ...]:
        return _REVIEWED_DATA_COLUMNS

    @property
    def descriptor(self) -> dict[str, object]:
        return json.loads(self._descriptor_bytes)

    def to_dict(self) -> dict[str, object]:
        return self.descriptor

    def __hash__(self) -> int:
        return hash((self.prepared_sha256, self.csv_sha256))


def prepare_potential_response_figure_data(
    prepared: PreparedPotentialFigure,
) -> PreparedPotentialFigureData:
    """Prepare a reviewed UTF-8 CSV companion from sealed figure data only."""

    return PreparedPotentialFigureData(prepared)


_C_SUMMARY_COLUMNS = (
    "원본 ID", "SPOT ID", "그룹 ID", "모델 ID", "관측 항목", "세부 항목",
    "역할 ID", "전위 (V)", "파수 (cm^-1)", "값 (표시 단위)",
    "단위", "불확도 (표시 단위)", "하한 (표시 단위)", "상한 (표시 단위)",
)
_C_SUMMARY_OBSERVABLES = {
    "observed_intensity": "관측 강도",
    "fitted_intensity": "피팅 강도",
    "background_intensity": "배경 강도",
    "residual": "잔차",
    "whitened_residual": "표준화 잔차",
    "component_intensity": "성분 강도",
    "full_axis_area": "전체 면적",
    "observed_fwhm_cm1": "관측 반치폭",
    "fitted_center_cm1": "피팅 중심",
    "free_center_cm1": "자유 중심",
    "imposed_linear_center_cm1": "선형 예측 중심",
    "imposed_quadratic_center_cm1": "이차 예측 중심",
    "registration_shift_cm1": "정렬 이동",
    "apex_cm1": "꼭짓점 위치",
    "centroid_cm1": "무게중심 위치",
    "value": "관측값",
    "log_ratio": "로그 비율",
}


def _c_summary_number(value: str, unit: str) -> str:
    if not value:
        return "값 없음"
    number = float(value)
    if unit == "cm^-1":
        return f"{number:z.2f}"
    if unit == "V":
        return f"{number:z.3f}"
    if unit in ("counts*cm^-1", "counts cm^-1"):
        return f"{number:z.1f}"
    return f"{number:z.3g}"


def _c_summary_csv_bytes(data: PreparedPotentialFigureData) -> bytes:
    """Render the already sealed machine rows without changing their bytes or uncertainty."""
    source = csv.DictReader(io.StringIO(data.csv_bytes.decode("utf-8"), newline=""))
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(_C_SUMMARY_COLUMNS)
    for row in source:
        unit = row["unit"]
        uncertainty = row["uncertainty_value"]
        error = float(uncertainty) if uncertainty else None
        value_text, error_text = format_measurement(
            float(row["observable_value"]) if row["observable_value"] else None, error,
        )
        available = error_text != "unavailable"
        writer.writerow(tuple(_csv_value(item) for item in (
            row["source_id"], row["spot_id"], row["group_id"], row["model_id"],
            _C_SUMMARY_OBSERVABLES.get(row["observable"], row["observable"].replace("_", " ")),
            row["feature"].replace("_", " "), row["role_id"],
            _c_summary_number(row["voltage_V"], "V"),
            _c_summary_number(row["axis_x_cm1"], "cm^-1"),
            value_text if available else _c_summary_number(row["observable_value"], unit), unit,
            error_text if available else "불확도 없음",
            (
                format_measurement(float(row["lower"]), error)[0] if available
                else _c_summary_number(row["lower"], unit)
            ) if row["lower"] else "불확도 없음",
            (
                format_measurement(float(row["upper"]), error)[0] if available
                else _c_summary_number(row["upper"], unit)
            ) if row["upper"] else "불확도 없음",
        )))
    return output.getvalue().encode("utf-8-sig")


def save_reviewed_potential_response_package(
    prepared: PreparedPotentialFigure,
    data: PreparedPotentialFigureData,
    receipt: Mapping[str, object],
    output_dir: str | Path,
    *,
    cancel_check: Callable[[], object] | None = None,
    before_commit: Callable[[], None] | None = None,
) -> Path:
    """Publish exact reviewed bytes without rendering or numerical work."""
    _check_cancel(cancel_check)
    if not isinstance(prepared, PreparedPotentialFigure):
        raise TypeError("Reviewed publication requires a prepared C figure.")
    if not isinstance(data, PreparedPotentialFigureData):
        raise TypeError("Reviewed publication requires prepared C figure data.")
    if data.prepared_sha256 != prepared.prepared_sha256:
        raise PotentialResponseReportError("Reviewed figure and data bindings differ.")
    required = {
        "schema_version", "domain", "result_sha256", "evidence_sha256",
        "result_review_sha256", "prepared_sha256", "data_sha256",
        "destination", "reviewer", "reviewed_at",
    }
    if not isinstance(receipt, Mapping) or set(receipt) != required:
        raise PotentialResponseReportError("Reviewed figure receipt has an invalid schema.")
    receipt_value = dict(receipt)
    if (
        receipt_value["schema_version"] != "sers-reviewed-figure-approval/v1"
        or receipt_value["domain"] != "C"
    ):
        raise PotentialResponseReportError("Reviewed figure receipt has the wrong domain.")
    for key in (
        "result_sha256", "evidence_sha256", "result_review_sha256",
        "prepared_sha256", "data_sha256",
    ):
        value = receipt_value[key]
        if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
            raise PotentialResponseReportError(f"Reviewed receipt {key} is not a SHA-256.")
    for key, expected in {
        "result_sha256": prepared.result_sha256,
        "evidence_sha256": prepared.evidence_sha256,
        "prepared_sha256": prepared.prepared_sha256,
        "data_sha256": data.csv_sha256,
    }.items():
        if receipt_value[key] != expected:
            raise PotentialResponseReportError(f"Reviewed receipt {key} is stale.")
    for key in ("reviewer", "reviewed_at"):
        value = receipt_value[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise PotentialResponseReportError(f"Reviewed receipt {key} is invalid.")
    raw_output = Path(output_dir).expanduser()
    if os.path.lexists(raw_output):
        raise FileExistsError(f"Reviewed destination already exists: {raw_output}")
    output = raw_output.resolve(strict=False)
    if os.path.lexists(output):
        raise FileExistsError(f"Reviewed destination already exists: {output}")
    if receipt_value["destination"] != str(output):
        raise PotentialResponseReportError("Reviewed receipt destination is stale.")
    files = {f"figure.{asset.format}": asset.data for asset in prepared.assets}
    files["plotted-data.csv"] = data.csv_bytes
    files["summary_ko.csv"] = _c_summary_csv_bytes(data)
    assets = [
        {
            "path": name,
            "sha256": hashlib.sha256(content).hexdigest(),
            "byte_length": len(content),
        }
        for name, content in sorted(files.items())
    ]
    manifest = {
        "schema_version": "sers-reviewed-potential-response-package/v2",
        "references": {
            "result": prepared.result_ref.to_dict(),
            "evidence": prepared.evidence_ref.to_dict(),
        },
        "prepared": prepared.to_dict(),
        "data": data.descriptor,
        "receipt": receipt_value,
        "assets": assets,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output.name}.reviewed-potential-", dir=output.parent,
    ))
    try:
        for name, content in files.items():
            _check_cancel(cancel_check)
            (staging / name).write_bytes(content)
        (staging / MANIFEST_FILENAME).write_bytes(canonical_json_bytes(manifest))
        _check_cancel(cancel_check)
        if before_commit is not None:
            before_commit()
        for asset in assets:
            content = (staging / asset["path"]).read_bytes()
            if (
                len(content) != asset["byte_length"]
                or hashlib.sha256(content).hexdigest() != asset["sha256"]
            ):
                raise PotentialResponseReportError("Reviewed staging asset changed.")
        if (staging / MANIFEST_FILENAME).read_bytes() != canonical_json_bytes(manifest):
            raise PotentialResponseReportError("Reviewed staging manifest changed.")
        _publish_staging(staging, output, cancel_check)
        return output / MANIFEST_FILENAME
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _c_identity(value: object, location: str) -> dict[str, object]:
    """Project producer identity without inferring a physical SPOT."""
    raw = value if isinstance(value, Mapping) else {}
    allowed = {
        "metal",
        "compound",
        "cohort",
        "source_spot_id",
        "spot_label",
        "electrode_id",
        "batch_id",
        "sweep_id",
        "physical_spot_id",
        "physical_spot_id_provenance",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported identity fields: {sorted(unknown)}."
        )
    values: dict[str, object] = {}
    for name in (
        "metal",
        "compound",
        "cohort",
        "source_spot_id",
        "spot_label",
        "electrode_id",
        "batch_id",
        "sweep_id",
    ):
        item = raw.get(name)
        if item is not None and not isinstance(item, str):
            raise PotentialResponseReportError(f"{location}.{name} must be text or null.")
        values[name] = item
    physical = raw.get("physical_spot_id")
    if physical is not None and not isinstance(physical, str):
        raise PotentialResponseReportError(
            f"{location}.physical_spot_id must be text or null."
        )
    physical_status = "declared_metadata" if physical not in (None, "", "unknown") else "unavailable"
    values["physical_spot"] = {
        "id": physical if physical_status == "declared_metadata" else None,
        "status": physical_status,
        "reason": (
            None
            if physical_status == "declared_metadata"
            else "not_declared_in_source_metadata"
        ),
    }
    values["status"] = (
        "available"
        if any(item not in (None, "", "unknown") for item in values.values() if isinstance(item, str))
        or physical_status == "declared_metadata"
        else "unavailable"
    )
    values["reason"] = None if values["status"] == "available" else "not_recorded"
    return values


def _c_source_observations(payload: Mapping[str, Any]) -> list[dict[str, object]]:
    audit = payload.get("audit")
    if not isinstance(audit, Mapping) or not isinstance(audit.get("records"), list):
        raise PotentialResponseReportError("C result requires an audit.records array.")
    result: list[dict[str, object]] = []
    seen: set[str] = set()
    for index, raw in enumerate(audit["records"]):
        if not isinstance(raw, Mapping):
            raise PotentialResponseReportError(f"audit.records[{index}] must be an object.")
        record_id = _c_str(raw.get("record_id"), f"audit.records[{index}].record_id")
        if record_id in seen:
            raise PotentialResponseReportError("C result source record IDs must be unique.")
        seen.add(record_id)
        x = raw.get("x")
        y = raw.get("y")
        native = raw.get("native_indices")
        if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
            raise PotentialResponseReportError(
                f"audit.records[{index}] x/y arrays must have equal length."
            )
        _c_array(x, f"audit.records[{index}].x", ndim=1)
        _c_array(y, f"audit.records[{index}].y", ndim=1)
        native_indices = _c_int_list(
            native, f"audit.records[{index}].native_indices", nonnegative=True
        )
        if len(native_indices) != len(x) or len(set(native_indices)) != len(native_indices):
            raise PotentialResponseReportError(
                f"audit.records[{index}].native_indices must align with source arrays."
            )
        declared_array_sha = raw.get("array_sha256")
        computed_array_sha = canonical_sha256(
            {"x": x, "y": y, "native_indices": native_indices}
        )
        if declared_array_sha is not None:
            _c_hash(declared_array_sha, f"audit.records[{index}].array_sha256")
            if declared_array_sha != computed_array_sha:
                raise PotentialResponseReportError(
                    "C result source array digest does not match its content."
                )
        voltage = raw.get("voltage")
        _c_number(voltage, f"audit.records[{index}].voltage", nullable=True)
        raw_hash = raw.get("raw_file_sha256")
        _c_hash(raw_hash, f"audit.records[{index}].raw_file_sha256", nullable=True)
        source_kind = raw.get("source_kind")
        metadata = raw.get("metadata")
        if source_kind is None and isinstance(metadata, Mapping):
            source_kind = metadata.get("source_kind")
        if source_kind is None:
            source_kind = "file" if raw_hash else "in_memory_raw"
        _c_str(source_kind, f"audit.records[{index}].source_kind")
        timestamp = raw.get("timestamp")
        if timestamp is not None:
            _c_str(timestamp, f"audit.records[{index}].timestamp")
        identity = raw.get("identity")
        result.append(
            {
                "record_id": record_id,
                "raw_file_sha256": raw_hash,
                "raw_hash_status": (
                    "verified" if raw_hash is not None else "unavailable_in_memory"
                ),
                "source_kind": source_kind,
                "voltage": voltage,
                "voltage_kind": raw.get("voltage_kind"),
                "timestamp": timestamp,
                "acquisition_order": raw.get("acquisition_order"),
                "array": {
                    "shape": [len(x)],
                    "dtype": "float64",
                    "order": "C",
                    "native_indices": native_indices,
                    "array_sha256": computed_array_sha,
                },
                "identity": _c_identity(identity, f"audit.records[{index}].identity"),
            }
        )
    return result


def _c_record_binding(
    raw: Mapping[str, Any],
    location: str,
    source_by_id: Mapping[str, Mapping[str, object]],
    *,
    model_status: str,
) -> dict[str, object]:
    record_id = _c_str(raw.get("record_id"), f"{location}.record_id")
    source = source_by_id.get(record_id)
    if source is None:
        raise PotentialResponseReportError(
            f"{location}.record_id does not reference an admitted source."
        )
    voltage = raw.get("voltage")
    _c_number(voltage, f"{location}.voltage")
    timestamp = raw.get("timestamp")
    if timestamp is not None:
        _c_str(timestamp, f"{location}.timestamp")
    x = raw.get("x")
    y = raw.get("y")
    native = raw.get("native_indices")
    if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
        raise PotentialResponseReportError(f"{location} x/y arrays must align.")
    _c_array(x, f"{location}.x", ndim=1)
    _c_array(y, f"{location}.y", ndim=1)
    native_indices = _c_int_list(native, f"{location}.native_indices", nonnegative=True)
    if len(native_indices) != len(x) or len(set(native_indices)) != len(native_indices):
        raise PotentialResponseReportError(
            f"{location}.native_indices must be unique and align with x/y."
        )
    source_array = source["array"]
    if not isinstance(source_array, Mapping):
        raise PotentialResponseReportError("C source array binding is malformed.")
    source_native = source_array.get("native_indices")
    if not isinstance(source_native, list) or set(native_indices) - set(source_native):
        raise PotentialResponseReportError(
            f"{location}.native_indices do not reference the source native grid."
        )
    array_sha = canonical_sha256({"x": x, "y": y, "native_indices": native_indices})
    scalar: dict[str, object] = {
        "record_id": record_id,
        "voltage": voltage,
        "timestamp": timestamp,
        "status": raw.get("status", model_status),
        "reason": raw.get("reason"),
        "n_points": len(x),
        "array": {
            "shape": [len(x)],
            "dtype": "float64",
            "order": "C",
            "native_indices": native_indices,
            "array_sha256": array_sha,
        },
        "fitted_values": {},
    }
    status = scalar["status"]
    _c_str(status, f"{location}.status")
    if status != model_status:
        raise PotentialResponseReportError(
            f"{location}.status disagrees with enclosing model status."
        )
    if scalar["reason"] is not None:
        _c_str(scalar["reason"], f"{location}.reason")
    for name in ("centers_cm1", "fwhm_cm1", "areas", "eta", "asymmetry"):
        item = raw.get(name)
        if item is None:
            scalar["fitted_values"][name] = None
            scalar["fitted_values"][f"{name}_status"] = "unavailable"
            scalar["fitted_values"][f"{name}_reason"] = "not_recorded"
        else:
            values = _c_array(item, f"{location}.{name}", ndim=1)
            scalar["fitted_values"][name] = values
            scalar["fitted_values"][f"{name}_status"] = "available"
            scalar["fitted_values"][f"{name}_reason"] = None
    for name in ("signal_range_cm1", "native_points", "input_observations", "mechanism_identification"):
        if name not in raw:
            continue
        value = raw[name]
        scalar[name] = _c_scalar_tree(value, f"{location}.{name}")
    return scalar


_C_SCORE_FIELDS = (
    "wrss",
    "penalty",
    "objective",
    "logdet",
    "neg2_log_likelihood",
    "aicc",
    "bic",
)
def _c_score_projection(model: Mapping[str, Any], location: str) -> dict[str, object]:
    values: dict[str, object] = {}
    statuses: dict[str, str] = {}
    reasons: dict[str, str | None] = {}
    for name in _C_SCORE_FIELDS:
        value = model.get(name)
        if value is None:
            values[name] = None
            statuses[name] = "unavailable"
            reasons[name] = (
                "insufficient_points_or_not_recorded"
                if name == "aicc"
                else "not_recorded"
            )
        else:
            values[name] = _c_number(value, f"{location}.{name}")
            statuses[name] = "available"
            reasons[name] = None
    return {"values": values, "status": statuses, "reason": reasons}


def _c_noise_projection(value: object, location: str) -> dict[str, object]:
    if value is None:
        return {
            "status": "unavailable",
            "reason": "not_recorded",
            "failure": None,
            "model": None,
            "rho": None,
            "sigma": None,
            "converged": None,
            "stationary_first_variance": None,
        }
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object or null.")
    allowed = {
        "status",
        "reason",
        "failure",
        "model",
        "rho",
        "sigma",
        "converged",
        "stationary_first_variance",
        "history",
        "final_profile",
    }
    unknown = set(value) - allowed
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    status = value.get("status", "unavailable")
    _c_str(status, f"{location}.status")
    model = value.get("model")
    if model is not None:
        _c_str(model, f"{location}.model")
    converged = value.get("converged")
    if converged is not None:
        _c_bool(converged, f"{location}.converged")
    failure = value.get("failure")
    if failure is not None:
        _c_str(failure, f"{location}.failure")
    if status != "failed" and failure is not None:
        raise PotentialResponseReportError(
            f"{location}.failure is only valid for failed noise state."
        )
    return {
        "status": status,
        "reason": value.get("reason"),
        "failure": failure,
        "model": model,
        "rho": _c_number(value.get("rho"), f"{location}.rho", nullable=True),
        "sigma": _c_number(value.get("sigma"), f"{location}.sigma", nullable=True),
        "converged": converged,
        "stationary_first_variance": _c_number(
            value.get("stationary_first_variance"),
            f"{location}.stationary_first_variance",
            nullable=True,
        ),
    }


def _c_optimizer_projection(value: object, location: str) -> dict[str, object]:
    if value is None:
        return {
            "status": "unavailable",
            "reason": "not_recorded",
            "converged": None,
            "starts_requested": None,
            "starts_evaluated": None,
            "final_noise_starts": None,
            "continuations": None,
            "total_nfev": None,
        }
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object or null.")
    status = value.get("status", "unavailable")
    _c_str(status, f"{location}.status")
    converged = value.get("converged")
    if converged is not None:
        _c_bool(converged, f"{location}.converged")
    result: dict[str, object] = {
        "status": status,
        "reason": value.get("reason"),
        "converged": converged,
    }
    for name in (
        "starts_requested",
        "starts_evaluated",
        "final_noise_starts",
        "continuations",
        "total_nfev",
    ):
        item = value.get(name)
        result[name] = (
            None
            if item is None
            else _c_int(item, f"{location}.{name}", nonnegative=True)
        )
    return result


def _c_covariance_projection(value: object, location: str) -> object:
    if value is None:
        return None
    return _c_array(value, location, ndim=2)


def _c_covariance_diagnostics_projection(
    value: object,
    location: str,
) -> dict[str, object]:
    if value is None:
        value = {"status": "unavailable", "reason": "not_recorded"}
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    allowed = {
        "status",
        "reason",
        "rank",
        "columns",
        "condition",
        "scope",
        "calibrated",
        "method",
        "noise_uncertainty_included",
        "fixed_parameter_indices",
    }
    unknown = set(value) - allowed
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    status = _c_str(value.get("status"), f"{location}.status")
    if status not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    reason = value.get("reason")
    if reason is not None:
        _c_str(reason, f"{location}.reason")
    rank = value.get("rank")
    columns = value.get("columns")
    if rank is not None:
        _c_int(rank, f"{location}.rank", nonnegative=True)
    if columns is not None:
        _c_int(columns, f"{location}.columns", nonnegative=True)
    condition = _c_number(value.get("condition"), f"{location}.condition", nullable=True)
    scope = value.get("scope")
    method = value.get("method")
    if scope is not None:
        _c_str(scope, f"{location}.scope")
    if method is not None:
        _c_str(method, f"{location}.method")
    calibrated = value.get("calibrated")
    if calibrated is not None:
        _c_bool(calibrated, f"{location}.calibrated")
    noise_uncertainty_included = value.get("noise_uncertainty_included")
    if noise_uncertainty_included is not None:
        _c_bool(
            noise_uncertainty_included,
            f"{location}.noise_uncertainty_included",
        )
    fixed = value.get("fixed_parameter_indices")
    if fixed is not None:
        fixed = _c_int_list(
            fixed,
            f"{location}.fixed_parameter_indices",
            nonnegative=True,
        )
    if status == "available":
        for name, item in (
            ("rank", rank),
            ("condition", condition),
            ("scope", scope),
            ("calibrated", calibrated),
            ("method", method),
            ("noise_uncertainty_included", noise_uncertainty_included),
            ("fixed_parameter_indices", fixed),
        ):
            if item is None:
                raise PotentialResponseReportError(
                    f"{location}.available covariance diagnostics require {name}."
                )
        if reason is not None:
            raise PotentialResponseReportError(
                f"{location}.available covariance diagnostics cannot have reason."
            )
    else:
        if reason is None:
            raise PotentialResponseReportError(
                f"{location}.unavailable covariance diagnostics require reason."
            )
        if any(
            item is not None
            for item in (
                scope,
                calibrated,
                method,
                noise_uncertainty_included,
                fixed,
            )
        ):
            raise PotentialResponseReportError(
                f"{location}.unavailable covariance diagnostics contain scientific fields."
            )
    return {
        "status": status,
        "reason": reason,
        "rank": rank,
        "columns": columns,
        "condition": condition,
        "scope": scope,
        "calibrated": calibrated,
        "method": method,
        "noise_uncertainty_included": noise_uncertainty_included,
        "fixed_parameter_indices": fixed,
    }


def _c_model_projection(
    model_id: str,
    model: object,
    location: str,
    source_by_id: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    if not isinstance(model, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    if model.get("model_id", model_id) != model_id:
        raise PotentialResponseReportError(f"{location}.model_id disagrees with its key.")
    status = _c_str(model.get("status"), f"{location}.status")
    if status not in {"converged", "qualified", "failed", "not_attempted"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported: {status!r}.")
    flags = _c_string_list(model.get("flags", []), f"{location}.flags")
    parameters = model.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise PotentialResponseReportError(f"{location}.parameters must be an object.")
    parameter_map: dict[str, object] = {}
    for key, value in parameters.items():
        _c_str(key, f"{location}.parameters key")
        parameter_map[key] = _c_number(value, f"{location}.parameters.{key}")
    names = model.get("parameter_names", list(parameter_map))
    names = _c_string_list(names, f"{location}.parameter_names")
    vector = model.get("vector")
    if vector is not None:
        vector = _c_array(vector, f"{location}.vector", ndim=1)
    covariance = _c_covariance_projection(model.get("covariance"), f"{location}.covariance")
    covariance_diagnostics = _c_covariance_diagnostics_projection(
        model.get("covariance_diagnostics"),
        f"{location}.covariance_diagnostics",
    )
    records_raw = model.get("records", [])
    if not isinstance(records_raw, list):
        raise PotentialResponseReportError(f"{location}.records must be an array.")
    records: list[dict[str, object]] = []
    record_ids: set[str] = set()
    for index, raw_record in enumerate(records_raw):
        if not isinstance(raw_record, Mapping):
            raise PotentialResponseReportError(f"{location}.records[{index}] must be an object.")
        projected = _c_record_binding(
            raw_record,
            f"{location}.records[{index}]",
            source_by_id,
            model_status=status,
        )
        if projected["record_id"] in record_ids:
            raise PotentialResponseReportError(f"{location} contains duplicate record IDs.")
        record_ids.add(str(projected["record_id"]))
        records.append(projected)
    parameter_map_raw = model.get("parameter_map", {})
    if not isinstance(parameter_map_raw, Mapping):
        raise PotentialResponseReportError(f"{location}.parameter_map must be an object.")
    parameter_map_detail = _c_scalar_tree(parameter_map_raw, f"{location}.parameter_map")
    bounds_raw = model.get("bounds", {})
    if not isinstance(bounds_raw, Mapping):
        raise PotentialResponseReportError(f"{location}.bounds must be an object.")
    bounds: dict[str, object] = {}
    for key, value in bounds_raw.items():
        _c_str(key, f"{location}.bounds key")
        bounds[key] = _c_array(value, f"{location}.bounds.{key}", ndim=1)
    width_comparison = model.get("width_freedom_comparison")
    if width_comparison is not None:
        width_comparison = _c_scalar_tree(
            width_comparison, f"{location}.width_freedom_comparison"
        )
    result: dict[str, object] = {
        "model_id": model_id,
        "status": status,
        "flags": flags,
        "found_solution": model.get("found_solution"),
        "error": model.get("error"),
        "parameters": parameter_map,
        "parameter_names": names,
        "vector": vector,
        "covariance": covariance,
        "covariance_diagnostics": covariance_diagnostics,
        "parameter_map": parameter_map_detail,
        "bounds": bounds,
        "scores": _c_score_projection(model, location),
        "noise": _c_noise_projection(model.get("noise"), f"{location}.noise"),
        "optimizer": _c_optimizer_projection(model.get("optimizer"), f"{location}.optimizer"),
        "background": (
            _c_scalar_tree(
                {
                    key: model["background"][key]
                    for key in ("method", "curvature_penalty")
                    if key in model["background"]
                },
                f"{location}.background",
            )
            if isinstance(model.get("background"), Mapping)
            else {"status": "unavailable", "reason": "not_recorded"}
        ),
        "execution_status": model.get("execution_status"),
        "interpretation_scope": model.get("interpretation_scope"),
        "identity_status": model.get("identity_status"),
        "information_criterion_scope": model.get("information_criterion_scope"),
        "profile_id": model.get("profile_id"),
        "n_points": (
            None
            if model.get("n_points") is None
            else _c_int(model["n_points"], f"{location}.n_points", nonnegative=True)
        ),
        "n_parameters": (
            None
            if model.get("n_parameters") is None
            else _c_int(model["n_parameters"], f"{location}.n_parameters", nonnegative=True)
        ),
        "records": records,
        "selection": {
            "status": "unavailable",
            "reason": "model_selection_not_recorded",
        },
        "uncertainty": {
            "status": (
                "available"
                if covariance is not None and covariance_diagnostics["status"] == "available"
                else "unavailable"
            ),
            "reason": (
                None
                if covariance is not None and covariance_diagnostics["status"] == "available"
                else "covariance_unavailable"
            ),
        },
        "width_freedom_comparison": width_comparison,
    }
    for name in ("found_solution",):
        if result[name] is not None:
            _c_bool(result[name], f"{location}.{name}")
    for name in ("execution_status", "interpretation_scope", "identity_status", "information_criterion_scope", "profile_id", "error"):
        if result[name] is not None:
            _c_str(result[name], f"{location}.{name}")
    return result


def _c_group_projection(
    group: object,
    location: str,
    settings: PotentialResponseSettings,
    source_by_id: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    if not isinstance(group, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    group_id = _c_str(group.get("group_id"), f"{location}.group_id")
    status = _c_str(group.get("status"), f"{location}.status")
    if status not in {"complete", "partial", "failed"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported: {status!r}.")
    identity = _c_identity(group.get("identity"), f"{location}.identity")
    models_raw = group.get("models")
    if not isinstance(models_raw, Mapping) or set(models_raw) != set(settings.models):
        raise PotentialResponseReportError(
            f"{location}.models must contain exactly the selected settings models."
        )
    projected_models = [
        _c_model_projection(
            model_id,
            models_raw[model_id],
            f"{location}.models.{model_id}",
            source_by_id,
        )
        for model_id in settings.models
    ]
    record_source: list[Mapping[str, Any]] = []
    if isinstance(group.get("records"), list):
        record_source = [
            item for item in group["records"] if isinstance(item, Mapping)
        ]
    if not record_source:
        for model in projected_models:
            if model["records"]:
                record_source = [
                    item
                    for item in models_raw[str(model["model_id"])].get("records", [])
                    if isinstance(item, Mapping)
                ]
                if record_source:
                    break
    record_order: list[dict[str, object]] = []
    seen_records: set[str] = set()
    for index, record in enumerate(record_source):
        record_id = _c_str(record.get("record_id"), f"{location}.records[{index}].record_id")
        if record_id in seen_records:
            raise PotentialResponseReportError(f"{location} has duplicate record order.")
        seen_records.add(record_id)
        if record_id not in source_by_id:
            raise PotentialResponseReportError(
                f"{location}.records[{index}] is not an admitted source."
            )
        voltage = record.get("voltage", source_by_id[record_id].get("voltage"))
        _c_number(voltage, f"{location}.records[{index}].voltage", nullable=True)
        record_order.append({"record_id": record_id, "voltage": voltage})
    expected = group.get("expected_record_ids", group.get("record_ids"))
    if expected is not None:
        expected_ids = _c_string_list(expected, f"{location}.expected_record_ids")
        if len(expected_ids) != len(set(expected_ids)):
            raise PotentialResponseReportError(f"{location}.expected_record_ids must be unique.")
        if record_order and expected_ids != [item["record_id"] for item in record_order]:
            raise PotentialResponseReportError(
                f"{location}.expected_record_ids must preserve admitted record order."
            )
    reference = {
        "u0": _c_number(group.get("u0"), f"{location}.u0", nullable=True),
        "reference_voltage": _c_number(
            group.get("reference_voltage"),
            f"{location}.reference_voltage",
            nullable=True,
        ),
        "reference_voltage_scope": group.get("reference_voltage_scope"),
        "reference_record_id": group.get("reference_record_id"),
        "reference_record_voltage": _c_number(
            group.get("reference_record_voltage"),
            f"{location}.reference_record_voltage",
            nullable=True,
        ),
    }
    if reference["reference_voltage_scope"] is None:
        reference["reference_voltage_scope"] = "not_recorded"
    else:
        _c_str(reference["reference_voltage_scope"], f"{location}.reference_voltage_scope")
    if reference["reference_record_id"] is not None:
        _c_str(reference["reference_record_id"], f"{location}.reference_record_id")
        if reference["reference_record_id"] not in source_by_id:
            raise PotentialResponseReportError(
                f"{location}.reference_record_id is not an admitted source."
            )
        if record_order and reference["reference_record_id"] not in seen_records:
            raise PotentialResponseReportError(
                f"{location}.reference_record_id is not in the admitted record order."
            )
    result = {
        "group_id": group_id,
        "status": status,
        "reason": group.get("reason"),
        "identity": identity,
        "record_order": record_order,
        "reference": reference,
        "models": projected_models,
        "selection": {
            "model_order": list(settings.models),
            "status": "not_recorded",
            "reason": "model_selection_not_recorded",
        },
    }
    if result["reason"] is not None:
        _c_str(result["reason"], f"{location}.reason")
    return result


_C_DERIVATIVE_EXCLUDE = frozenset(
    {
        "x",
        "y",
        "baseline",
        "fitted",
        "components",
        "residual",
        "whitened_residual",
        "penalty_residual",
        "native_indices",
        "local_maxima",
        "derived_evaluation_points",
        "coalitions",
        "normalized_cc_envelope",
        "target_x",
        "target_y",
        "support",
        "curve",
        "curves",
        "rows",
        "unidentified_rows",
        "missing_ids_reasons",
        "timestamp_diagnostics",
    }
)


_C_FINITE_WINDOW_KEYS = {
    "status",
    "reason",
    "integral",
    "centroid_cm1",
    "window_cm1",
    "integration",
    "n_points",
    "additional_fitting_observations",
    "local_maxima",
    "derived_evaluation_points",
}
_C_CONTINUOUS_WINDOW_KEYS = {
    "status",
    "reason",
    "apex_cm1",
    "apex_value",
    "half_height",
    "fwhm_cm1",
    "fwhm_status",
    "fwhm_definition",
    "local_maxima",
    "n_points",
    "derived_evaluation_points",
    "interpolation",
    "extrapolation",
    "additional_fitting_observations",
}
_C_COMPONENT_KEYS = {
    "role",
    "candidate_id",
    "location_cm1",
    "center_cm1",
    "full_axis_area",
    "area",
    "fit_area",
    "area_status",
    "detection_evidence",
    "separation_status",
    "observed_fwhm_cm1",
    "fwhm_cm1",
    "observed_fwhm_status",
    "observed_apex_cm1",
    "observed_apex_value",
    "finite_window",
    "continuous_envelope",
    "eta",
    "asymmetry",
}
_C_OBSERVABLE_RECORD_KEYS = {
    "record_id",
    "voltage",
    "timestamp",
    "status",
    "components",
    "total_envelope",
    "cc_envelope",
    "signal_range_cm1",
    "native_points",
    "input_observations",
    "mechanism_identification",
}


def _c_optional_text(value: object, location: str) -> str | None:
    if value is None:
        return None
    return _c_str(value, location)


def _c_window_projection(
    value: object,
    location: str,
    *,
    continuous: bool,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = _C_CONTINUOUS_WINDOW_KEYS if continuous else _C_FINITE_WINDOW_KEYS
    unknown = set(value) - expected
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    status = _c_str(value.get("status"), f"{location}.status")
    allowed_status = (
        {
            "available",
            "qualified_boundary_apex",
            "qualified_near_equal_maxima",
            "unavailable",
        }
        if continuous
        else {"available", "unavailable", "unavailable_nonpositive_integral"}
    )
    if status not in allowed_status:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    reason = _c_optional_text(value.get("reason"), f"{location}.reason")
    if continuous:
        result: dict[str, object] = {
            "status": status,
            "reason": reason,
            "apex_cm1": _c_number(
                value.get("apex_cm1"),
                f"{location}.apex_cm1",
                nullable=True,
            ),
            "apex_value": _c_number(
                value.get("apex_value"),
                f"{location}.apex_value",
                nullable=True,
            ),
            "half_height": _c_number(
                value.get("half_height"),
                f"{location}.half_height",
                nullable=True,
            ),
            "fwhm_cm1": _c_number(
                value.get("fwhm_cm1"),
                f"{location}.fwhm_cm1",
                nullable=True,
            ),
            "fwhm_status": _c_optional_text(
                value.get("fwhm_status"),
                f"{location}.fwhm_status",
            ),
            "fwhm_definition": _c_optional_text(
                value.get("fwhm_definition"),
                f"{location}.fwhm_definition",
            ),
            "n_points": (
                None
                if value.get("n_points") is None
                else _c_int(value["n_points"], f"{location}.n_points", nonnegative=True)
            ),
            "interpolation": _c_optional_text(
                value.get("interpolation"),
                f"{location}.interpolation",
            ),
            "extrapolation": _c_optional_text(
                value.get("extrapolation"),
                f"{location}.extrapolation",
            ),
            "additional_fitting_observations": (
                None
                if value.get("additional_fitting_observations") is None
                else _c_int(
                    value["additional_fitting_observations"],
                    f"{location}.additional_fitting_observations",
                    nonnegative=True,
                )
            ),
        }
        if status == "unavailable" and reason is None:
            raise PotentialResponseReportError(
                f"{location}.unavailable status requires reason."
            )
        if status != "unavailable" and (
            result["apex_cm1"] is None or result["apex_value"] is None
        ):
            raise PotentialResponseReportError(
                f"{location}.{status} requires apex values."
            )
        if result["fwhm_status"] == "available" and result["fwhm_cm1"] is None:
            raise PotentialResponseReportError(
                f"{location}.available FWHM requires fwhm_cm1."
            )
        if result["fwhm_cm1"] is not None and result["fwhm_status"] is None:
            raise PotentialResponseReportError(
                f"{location}.fwhm_cm1 requires fwhm_status."
            )
        return result
    result = {
        "status": status,
        "reason": reason,
        "integral": _c_number(
            value.get("integral"),
            f"{location}.integral",
            nullable=True,
        ),
        "centroid_cm1": _c_number(
            value.get("centroid_cm1"),
            f"{location}.centroid_cm1",
            nullable=True,
        ),
        "window_cm1": (
            None
            if value.get("window_cm1") is None
            else _c_array(value["window_cm1"], f"{location}.window_cm1", ndim=1)
        ),
        "integration": _c_optional_text(
            value.get("integration"),
            f"{location}.integration",
        ),
        "n_points": (
            None
            if value.get("n_points") is None
            else _c_int(value["n_points"], f"{location}.n_points", nonnegative=True)
        ),
        "additional_fitting_observations": (
            None
            if value.get("additional_fitting_observations") is None
            else _c_int(
                value["additional_fitting_observations"],
                f"{location}.additional_fitting_observations",
                nonnegative=True,
            )
        ),
    }
    if status == "available" and (
        result["integral"] is None or result["centroid_cm1"] is None
    ):
        raise PotentialResponseReportError(
            f"{location}.available finite window requires values."
        )
    if status != "available" and (
        result["integral"] is not None or result["centroid_cm1"] is not None
    ):
        raise PotentialResponseReportError(
            f"{location}.unavailable finite window cannot carry values."
        )
    return result


def _c_detection_projection(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    allowed = {"status", "reason", "method", "separation_status"}
    unknown = set(value) - allowed
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    return {
        "status": _c_str(value.get("status"), f"{location}.status"),
        "reason": _c_optional_text(value.get("reason"), f"{location}.reason"),
        "method": _c_optional_text(value.get("method"), f"{location}.method"),
        "separation_status": _c_optional_text(
            value.get("separation_status"),
            f"{location}.separation_status",
        ),
    }


def _c_envelope_projection(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    allowed = {
        "status",
        "reason",
        "finite_window",
        "continuous_envelope",
        "curve_definition",
        "roles",
    }
    unknown = set(value) - allowed
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    declared_roles = value.get("roles")
    if declared_roles is None:
        declared_roles = list(roles)
    else:
        declared_roles = _c_string_list(declared_roles, f"{location}.roles")
        if tuple(declared_roles) != roles:
            raise PotentialResponseReportError(f"{location}.roles disagree with settings.")
    finite = value.get("finite_window")
    continuous = value.get("continuous_envelope")
    if finite is None:
        finite = {"status": "unavailable", "reason": "not_recorded"}
    if continuous is None:
        continuous = {"status": "unavailable", "reason": "not_recorded"}
    return {
        "status": _c_str(value.get("status"), f"{location}.status"),
        "reason": _c_optional_text(value.get("reason"), f"{location}.reason"),
        "finite_window": _c_window_projection(
            finite,
            f"{location}.finite_window",
            continuous=False,
        ),
        "continuous_envelope": _c_window_projection(
            continuous,
            f"{location}.continuous_envelope",
            continuous=True,
        ),
        "curve_definition": _c_optional_text(
            value.get("curve_definition"),
            f"{location}.curve_definition",
        ),
        "roles": declared_roles,
    }


def _c_component_projection(
    value: object,
    location: str,
    *,
    role: str,
    candidate_id: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(value, _C_COMPONENT_KEYS, location)
    if value["role"] != role or value["candidate_id"] != candidate_id:
        raise PotentialResponseReportError(
            f"{location} role/candidate does not match settings."
        )
    for name in (
        "location_cm1",
        "center_cm1",
        "full_axis_area",
        "area",
        "fit_area",
        "observed_fwhm_cm1",
        "fwhm_cm1",
        "observed_apex_cm1",
        "observed_apex_value",
        "eta",
        "asymmetry",
    ):
        _c_number(value[name], f"{location}.{name}", nullable=True)
    area_status = _c_str(value["area_status"], f"{location}.area_status")
    if area_status not in {
        "detected_positive",
        "unassessed",
        "nonpositive_fit_not_detection",
    }:
        raise PotentialResponseReportError(f"{location}.area_status is unsupported.")
    separation = _c_str(value["separation_status"], f"{location}.separation_status")
    if separation not in {"resolved", "unresolved"}:
        raise PotentialResponseReportError(f"{location}.separation_status is unsupported.")
    fwhm_status = _c_str(
        value["observed_fwhm_status"],
        f"{location}.observed_fwhm_status",
    )
    return {
        "role": role,
        "candidate_id": candidate_id,
        "location_cm1": value["location_cm1"],
        "center_cm1": value["center_cm1"],
        "full_axis_area": value["full_axis_area"],
        "area": value["area"],
        "fit_area": value["fit_area"],
        "area_status": area_status,
        "detection_evidence": _c_detection_projection(
            value["detection_evidence"],
            f"{location}.detection_evidence",
        ),
        "separation_status": separation,
        "observed_fwhm_cm1": value["observed_fwhm_cm1"],
        "fwhm_cm1": value["fwhm_cm1"],
        "observed_fwhm_status": fwhm_status,
        "observed_apex_cm1": value["observed_apex_cm1"],
        "observed_apex_value": value["observed_apex_value"],
        "finite_window": _c_window_projection(
            value["finite_window"],
            f"{location}.finite_window",
            continuous=False,
        ),
        "continuous_envelope": _c_window_projection(
            value["continuous_envelope"],
            f"{location}.continuous_envelope",
            continuous=True,
        ),
        "eta": value["eta"],
        "asymmetry": value["asymmetry"],
    }


def _c_observable_record_projection(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
    candidates: Mapping[str, str],
    source_ids: set[str],
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    record_id = _c_str(value.get("record_id"), f"{location}.record_id")
    if record_id not in source_ids:
        raise PotentialResponseReportError(
            f"{location}.record_id is not an admitted source."
        )
    if set(value) == {"record_id", "status", "reason", "components"}:
        if value["status"] != "unavailable":
            raise PotentialResponseReportError(
                f"{location}.shape-failure status must be unavailable."
            )
        if not isinstance(value["components"], Mapping) or value["components"]:
            raise PotentialResponseReportError(
                f"{location}.shape-failure components must be an empty object."
            )
        return {
            "record_id": record_id,
            "status": "unavailable",
            "reason": _c_str(value["reason"], f"{location}.reason"),
            "components": {},
        }
    required_record_keys = _C_OBSERVABLE_RECORD_KEYS
    allowed_record_keys = required_record_keys | {"reason"}
    unknown = set(value) - allowed_record_keys
    missing = required_record_keys - set(value)
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    if missing:
        raise PotentialResponseReportError(
            f"{location} is missing fields: {sorted(missing)}."
        )
    status = _c_str(value["status"], f"{location}.status")
    if status not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    component_map = value["components"]
    if not isinstance(component_map, Mapping) or set(component_map) != set(roles):
        raise PotentialResponseReportError(f"{location}.components must match settings roles.")
    components = {
        role: _c_component_projection(
            component_map[role],
            f"{location}.components.{role}",
            role=role,
            candidate_id=candidates[role],
        )
        for role in roles
    }
    cc_roles = tuple(role for role in roles if role in {"CC_low", "CC_mid", "CC_high"})
    return {
        "record_id": record_id,
        "voltage": _c_number(value["voltage"], f"{location}.voltage", nullable=True),
        "timestamp": _c_optional_text(value["timestamp"], f"{location}.timestamp"),
        "status": status,
        "reason": _c_optional_text(value.get("reason"), f"{location}.reason"),
        "components": components,
        "total_envelope": _c_envelope_projection(
            value["total_envelope"],
            f"{location}.total_envelope",
            roles=roles,
        ),
        "cc_envelope": _c_envelope_projection(
            value["cc_envelope"],
            f"{location}.cc_envelope",
            roles=cc_roles,
        ),
        "signal_range_cm1": _c_array(
            value["signal_range_cm1"],
            f"{location}.signal_range_cm1",
            ndim=1,
        ),
        "native_points": _c_int(value["native_points"], f"{location}.native_points", nonnegative=True),
        "input_observations": _c_str(
            value["input_observations"],
            f"{location}.input_observations",
        ),
        "mechanism_identification": _c_str(
            value["mechanism_identification"],
            f"{location}.mechanism_identification",
        ),
    }


def _c_closed_observables_projection(
    value: object,
    location: str,
    *,
    model_id: str,
    settings: PotentialResponseSettings,
    source_ids: set[str],
    model_record_ids: set[str],
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "status",
        "quantity_scope",
        "model_id",
        "records",
        "components",
        "trajectories",
        "ratios",
        "registration",
        "counterfactuals",
        "timestamp_diagnostics",
        "reference_covariance_status",
    }
    _c_exact(value, expected, location)
    status = _c_str(value["status"], f"{location}.status")
    if status not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    if value["model_id"] != model_id:
        raise PotentialResponseReportError(f"{location}.model_id disagrees with model.")
    quantity_scope = _c_str(value["quantity_scope"], f"{location}.quantity_scope")
    if quantity_scope != "conditional_observed_profile_descriptive_not_mechanism_identification":
        raise PotentialResponseReportError(f"{location}.quantity_scope is unsupported.")
    roles = tuple(canonical_role(item.role) for item in settings.bands)
    candidates = {
        canonical_role(item.role): item.candidate_id for item in settings.bands
    }
    records_raw = value["records"]
    if not isinstance(records_raw, list):
        raise PotentialResponseReportError(f"{location}.records must be an array.")
    records = [
        _c_observable_record_projection(
            item,
            f"{location}.records[{index}]",
            roles=roles,
            candidates=candidates,
            source_ids=source_ids,
        )
        for index, item in enumerate(records_raw)
    ]
    if not {item["record_id"] for item in records} <= model_record_ids:
        raise PotentialResponseReportError(
            f"{location}.records contain records outside the fitted model."
        )
    component_map = value["components"]
    if not isinstance(component_map, Mapping) or set(component_map) != set(roles):
        raise PotentialResponseReportError(f"{location}.components must match settings roles.")
    # The component-series detail is evidence-owned; validate its role domain and
    # finite values here, then keep only the per-record typed projection above.
    for role, series in component_map.items():
        if not isinstance(series, list):
            raise PotentialResponseReportError(
                f"{location}.components.{role} must be an array."
            )
        unavailable_indices = {
            index
            for index, record in enumerate(records)
            if record["status"] == "unavailable" and not record["components"]
        }
        if any(index >= len(series) for index in unavailable_indices):
            raise PotentialResponseReportError(
                f"{location}.components.{role} is missing an unavailable placeholder."
            )
        for index, item in enumerate(series):
            if index in unavailable_indices:
                if not isinstance(item, Mapping) or item:
                    raise PotentialResponseReportError(
                        f"{location}.components.{role}[{index}] must be an empty "
                        "unavailable placeholder."
                    )
                continue
            _c_component_projection(
                item,
                f"{location}.components.{role}[{index}]",
                role=role,
                candidate_id=candidates[role],
            )
    timestamp = value["timestamp_diagnostics"]
    if not isinstance(timestamp, Mapping):
        raise PotentialResponseReportError(
            f"{location}.timestamp_diagnostics must be an object."
        )
    timestamp_projection = _c_timestamp_diagnostics_projection(
        timestamp,
        f"{location}.timestamp_diagnostics",
    )
    return {
        "status": status,
        "quantity_scope": quantity_scope,
        "model_id": model_id,
        "records": records,
        "components": {
            role: [
                record["components"][role]
                for record in records
                if role in record["components"]
            ]
            for role in roles
        },
        "trajectories": _c_trajectory_projection(
            value["trajectories"],
            f"{location}.trajectories",
            roles=roles,
            source_ids=source_ids,
        ),
        "ratios": _c_ratios_projection(
            value["ratios"],
            f"{location}.ratios",
            roles=roles,
            source_ids=source_ids,
        ),
        "registration": _c_registration_projection(
            value["registration"],
            f"{location}.registration",
            source_ids=source_ids,
        ),
        "counterfactuals": _c_counterfactual_projection(
            value["counterfactuals"],
            f"{location}.counterfactuals",
            source_ids=source_ids,
        ),
        "timestamp_diagnostics": timestamp_projection,
        "reference_covariance_status": _c_optional_text(
            value["reference_covariance_status"],
            f"{location}.reference_covariance_status",
        ),
    }


def _c_nullable_array(
    value: object,
    location: str,
    *,
    ndim: int | None = None,
) -> object:
    if value is None:
        return None
    if not isinstance(value, list):
        raise PotentialResponseReportError(f"{location} must be an array or null.")

    def walk(item: object, path: str) -> object:
        if isinstance(item, list):
            return [walk(child, f"{path}[{index}]") for index, child in enumerate(item)]
        if item is None:
            return None
        _c_number(item, path)
        return item

    result = walk(value, location)
    if ndim is not None and len(_c_shape(result, location)) != ndim:
        raise PotentialResponseReportError(f"{location} must be {ndim}-dimensional.")
    return result


def _c_role_array_map(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
    allow_subset: bool = False,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    if set(value) - set(roles) or (not allow_subset and set(value) != set(roles)):
        raise PotentialResponseReportError(
            f"{location} must contain settings-bound role keys."
        )
    return {
        role: _c_nullable_array(value[role], f"{location}.{role}", ndim=1)
        for role in roles
        if role in value
    }


def _c_trajectory_series_map(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
    branch: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    if branch == "fitted_trajectories":
        expected = {"centers_cm1", "areas", "observed_fwhm_cm1"}
    else:
        expected = {"centers_cm1"}
    _c_exact(value, expected, location)
    return {
        name: _c_role_array_map(
            value[name],
            f"{location}.{name}",
            roles=roles,
            allow_subset=branch != "fitted_trajectories",
        )
        for name in expected
    }


def _c_trajectory_slopes(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != set(roles):
        raise PotentialResponseReportError(f"{location} must contain exactly the settings roles.")
    projected: dict[str, object] = {}
    expected = {
        "center_slope_cm1_per_v",
        "center_curvature_cm1_per_v2",
        "width_log_slope_per_v",
        "center_mode",
        "linearity_evidence",
    }
    for role in roles:
        item = value[role]
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(f"{location}.{role} must be an object.")
        _c_exact(item, expected, f"{location}.{role}")
        for name in (
            "center_slope_cm1_per_v",
            "center_curvature_cm1_per_v2",
            "width_log_slope_per_v",
        ):
            _c_number(item[name], f"{location}.{role}.{name}", nullable=True)
        _c_str(item["center_mode"], f"{location}.{role}.center_mode")
        if item["center_mode"] not in {"linear", "quadratic", "free"}:
            raise PotentialResponseReportError(
                f"{location}.{role}.center_mode is unsupported."
            )
        _c_str(item["linearity_evidence"], f"{location}.{role}.linearity_evidence")
        projected[role] = dict(item)
    return projected


def _c_trajectory_projection(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
    source_ids: set[str],
) -> object:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    if value.get("status") == "unavailable":
        _c_exact(value, {"status", "reason"}, location)
        _c_str(value["status"], f"{location}.status")
        _c_str(value["reason"], f"{location}.reason")
        return {"status": "unavailable", "reason": value["reason"]}
    expected = {
        "status",
        "reference_voltage",
        "u_ref_is_measured_record",
        "u_ref_record_id",
        "u0",
        "voltage",
        "u_relative_to_reference",
        "u_relative_to_u0",
        "center_modes",
        "fitted_trajectories",
        "free_trajectories",
        "imposed_linear_predictions",
        "imposed_quadratic_predictions",
        "parameter_slopes",
        "center_delta_from_reference_cm1",
        "conditional_area_relative_to_reference",
        "width_relative_to_reference",
        "reference_uncertainty",
        "separation",
    }
    _c_exact(value, expected, location)
    _c_str(value["status"], f"{location}.status")
    if value["status"] != "available":
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    _c_number(value["reference_voltage"], f"{location}.reference_voltage", nullable=True)
    _c_bool(value["u_ref_is_measured_record"], f"{location}.u_ref_is_measured_record")
    if value["u_ref_record_id"] is not None:
        _c_str(value["u_ref_record_id"], f"{location}.u_ref_record_id")
        if value["u_ref_record_id"] not in source_ids:
            raise PotentialResponseReportError(
                f"{location}.u_ref_record_id is not an admitted source."
            )
    _c_number(value["u0"], f"{location}.u0")
    arrays: dict[str, object] = {}
    for name in ("voltage", "u_relative_to_reference", "u_relative_to_u0"):
        arrays[name] = _c_nullable_array(
            value[name],
            f"{location}.{name}",
            ndim=1,
        )
    center_modes = value["center_modes"]
    if not isinstance(center_modes, Mapping) or set(center_modes) != set(roles):
        raise PotentialResponseReportError(
            f"{location}.center_modes must contain exactly the settings roles."
        )
    for role, mode in center_modes.items():
        _c_str(mode, f"{location}.center_modes.{role}")
        if mode not in {"linear", "quadratic", "free"}:
            raise PotentialResponseReportError(
                f"{location}.center_modes.{role} is unsupported."
            )
    fitted = _c_trajectory_series_map(
        value["fitted_trajectories"],
        f"{location}.fitted_trajectories",
        roles=roles,
        branch="fitted_trajectories",
    )
    free = _c_trajectory_series_map(
        value["free_trajectories"],
        f"{location}.free_trajectories",
        roles=roles,
        branch="free_trajectories",
    )
    linear = _c_trajectory_series_map(
        value["imposed_linear_predictions"],
        f"{location}.imposed_linear_predictions",
        roles=roles,
        branch="imposed_linear_predictions",
    )
    quadratic = _c_trajectory_series_map(
        value["imposed_quadratic_predictions"],
        f"{location}.imposed_quadratic_predictions",
        roles=roles,
        branch="imposed_quadratic_predictions",
    )
    slopes = _c_trajectory_slopes(
        value["parameter_slopes"],
        f"{location}.parameter_slopes",
        roles=roles,
    )
    role_arrays = {
        name: _c_role_array_map(
            value[name],
            f"{location}.{name}",
            roles=roles,
        )
        for name in (
            "center_delta_from_reference_cm1",
            "conditional_area_relative_to_reference",
            "width_relative_to_reference",
        )
    }
    _c_str(value["reference_uncertainty"], f"{location}.reference_uncertainty")
    _c_str(value["separation"], f"{location}.separation")
    return {
        "status": "available",
        "reference_voltage": value["reference_voltage"],
        "u_ref_is_measured_record": value["u_ref_is_measured_record"],
        "u_ref_record_id": value["u_ref_record_id"],
        "u0": value["u0"],
        **arrays,
        "center_modes": dict(center_modes),
        "fitted_trajectories": fitted,
        "free_trajectories": free,
        "imposed_linear_predictions": linear,
        "imposed_quadratic_predictions": quadratic,
        "parameter_slopes": slopes,
        **role_arrays,
        "reference_uncertainty": value["reference_uncertainty"],
        "separation": value["separation"],
    }


def _c_ratios_projection(
    value: object,
    location: str,
    *,
    roles: tuple[str, ...],
    source_ids: set[str],
) -> object:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    valid_roles = set(roles) | {"CC_total"}
    result: dict[str, object] = {}
    for pair, ratio in value.items():
        if not isinstance(pair, str) or "/" not in pair:
            raise PotentialResponseReportError(f"{location} has an invalid ratio identifier.")
        numerator, denominator = pair.split("/", 1)
        if numerator not in valid_roles or denominator not in valid_roles:
            raise PotentialResponseReportError(f"{location}.{pair} is not settings-bound.")

        if not isinstance(ratio, Mapping):
            raise PotentialResponseReportError(f"{location}.{pair} must be an object.")
        _c_exact(
            ratio,
            {"numerator", "denominator", "series", "epsilon"},
            f"{location}.{pair}",
        )
        if ratio["numerator"] != numerator or ratio["denominator"] != denominator:
            raise PotentialResponseReportError(f"{location}.{pair} numerator/denominator link is invalid.")
        _c_str(ratio["epsilon"], f"{location}.{pair}.epsilon")
        series = ratio["series"]
        if not isinstance(series, list):
            raise PotentialResponseReportError(f"{location}.{pair}.series must be an array.")
        rows: list[dict[str, object]] = []
        for index, row in enumerate(series):
            if not isinstance(row, Mapping):
                raise PotentialResponseReportError(f"{location}.{pair}.series[{index}] must be an object.")
            _c_exact(
                row,
                {"record_id", "voltage", "value", "log_ratio", "status", "log_status"},
                f"{location}.{pair}.series[{index}]",
            )
            record_id = _c_str(row["record_id"], f"{location}.{pair}.series[{index}].record_id")
            if record_id not in source_ids:
                raise PotentialResponseReportError(f"{location}.{pair}.series record is not admitted.")
            _c_number(row["voltage"], f"{location}.{pair}.series[{index}].voltage")
            _c_number(row["value"], f"{location}.{pair}.series[{index}].value", nullable=True)
            _c_number(row["log_ratio"], f"{location}.{pair}.series[{index}].log_ratio", nullable=True)
            _c_str(row["status"], f"{location}.{pair}.series[{index}].status")
            _c_str(row["log_status"], f"{location}.{pair}.series[{index}].log_status")
            rows.append(dict(row))
        result[pair] = {
            "numerator": numerator,
            "denominator": denominator,
            "series": rows,
            "epsilon": ratio["epsilon"],
        }
    return result


def _c_registration_projection(
    value: object,
    location: str,
    *,
    source_ids: set[str],
) -> object:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    status = _c_str(value.get("status"), f"{location}.status")
    if status == "unavailable" and set(value) == {"status", "reason", "series"}:
        _c_exact(value, {"status", "reason", "series"}, location)
        _c_str(value["reason"], f"{location}.reason")
        if value["series"] != []:
            raise PotentialResponseReportError(f"{location}.unavailable registration must have empty series.")
        return {"status": status, "reason": value["reason"], "series": []}
    _c_exact(
        value,
        {
            "status",
            "reference_record_id",
            "reference_voltage",
            "reference_selection",
            "reference_is_measured_record",
            "series",
            "curve_definition",
            "positive_shift_convention",
            "reference_covariance_status",
        },
        location,
    )
    if status not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    record_id = _c_str(value["reference_record_id"], f"{location}.reference_record_id")
    if record_id not in source_ids:
        raise PotentialResponseReportError(f"{location}.reference_record_id is not admitted.")
    _c_number(value["reference_voltage"], f"{location}.reference_voltage")
    for name in (
        "reference_selection",
        "curve_definition",
        "positive_shift_convention",
        "reference_covariance_status",
    ):
        _c_str(value[name], f"{location}.{name}")
    _c_bool(value["reference_is_measured_record"], f"{location}.reference_is_measured_record")
    series = value["series"]
    if not isinstance(series, list):
        raise PotentialResponseReportError(f"{location}.series must be an array.")
    for index, row in enumerate(series):
        row_location = f"{location}.series[{index}]"
        if not isinstance(row, Mapping):
            raise PotentialResponseReportError(f"{row_location} must be an object.")
        row_status = _c_str(row.get("status"), f"{row_location}.status")
        if row_status not in {
            "available", "unavailable", "reference",
            "qualified_boundary", "qualified_multiple_minima",
        }:
            raise PotentialResponseReportError(f"{row_location}.status is unsupported.")
        row_id = _c_str(row.get("record_id"), f"{row_location}.record_id")
        if row_id not in source_ids:
            raise PotentialResponseReportError(f"{row_location}.record_id is not admitted.")
        if row_status == "reference":
            if (
                row_id != record_id
                or row.get("voltage") != value["reference_voltage"]
                or row.get("shift_cm1") != 0.0
                or row.get("scale") != 1.0
                or row.get("loss") != 0.0
                or row.get("reference_difference_is_identity") is not True
            ):
                raise PotentialResponseReportError(f"{row_location}.reference identity is inconsistent.")
        elif row.get("reference_difference_is_identity") is True:
            raise PotentialResponseReportError(f"{row_location}.identity requires reference status.")
        elif row_status != "unavailable" and row_id == record_id:
            raise PotentialResponseReportError(f"{row_location}.reference record requires reference status.")
        if row_status == "unavailable":
            if row.get("shift_cm1") is not None:
                raise PotentialResponseReportError(f"{row_location}.unavailable shift must be null.")
            _c_str(row.get("reason"), f"{row_location}.reason")
        else:
            _c_number(row.get("shift_cm1"), f"{row_location}.shift_cm1")
    expected_status = (
        "available" if any(row.get("shift_cm1") is not None for row in series)
        else "unavailable"
    )
    if status != expected_status:
        raise PotentialResponseReportError(f"{location}.status disagrees with registration series.")
    projected_input = all(
        isinstance(row, Mapping) and "target_native_indices" not in row
        for row in series
    )
    if projected_input:
        projected_rows: list[dict[str, object]] = []
        for index, row in enumerate(series):
            if not isinstance(row, Mapping):
                raise PotentialResponseReportError(
                    f"{location}.series[{index}] must be an object."
                )
            allowed = {
                "record_id",
                "voltage",
                "status",
                "reason",
                "shift_cm1",
                "scale",
                "background_intercept",
                "background_slope",
                "loss",
                "positive_shift_convention",
                "reference_covariance_status",
                "reference_difference_is_identity",
            }
            if set(row) - allowed or {"record_id", "voltage", "status", "shift_cm1",
                                      "positive_shift_convention",
                                      "reference_covariance_status"} - set(row):
                raise PotentialResponseReportError(
                    f"{location}.series[{index}] has unsupported or missing fields."
                )
            row_id = _c_str(row["record_id"], f"{location}.series[{index}].record_id")
            if row_id not in source_ids:
                raise PotentialResponseReportError(
                    f"{location}.series[{index}] is not admitted."
                )
            _c_number(row["voltage"], f"{location}.series[{index}].voltage")
            _c_str(row["status"], f"{location}.series[{index}].status")
            _c_optional_text(row.get("reason"), f"{location}.series[{index}].reason")
            _c_number(
                row["shift_cm1"],
                f"{location}.series[{index}].shift_cm1",
                nullable=True,
            )
            for name in ("scale", "background_intercept", "background_slope", "loss"):
                _c_number(row.get(name), f"{location}.series[{index}].{name}", nullable=True)
            _c_str(
                row["positive_shift_convention"],
                f"{location}.series[{index}].positive_shift_convention",
            )
            _c_str(
                row["reference_covariance_status"],
                f"{location}.series[{index}].reference_covariance_status",
            )
            if row.get("reference_difference_is_identity") is not None:
                _c_bool(
                    row["reference_difference_is_identity"],
                    f"{location}.series[{index}].reference_difference_is_identity",
                )
            projected_rows.append(
                {
                    "record_id": row_id,
                    "voltage": row["voltage"],
                    "status": row["status"],
                    "reason": row.get("reason"),
                    "shift_cm1": row["shift_cm1"],
                    "scale": row.get("scale"),
                    "background_intercept": row.get("background_intercept"),
                    "background_slope": row.get("background_slope"),
                    "loss": row.get("loss"),
                    "positive_shift_convention": row["positive_shift_convention"],
                    "reference_covariance_status": row[
                        "reference_covariance_status"
                    ],
                    "reference_difference_is_identity": row.get(
                        "reference_difference_is_identity"
                    ),
                }
            )
        return {
            "status": status,
            "reference_record_id": record_id,
            "reference_voltage": value["reference_voltage"],
            "reference_selection": value["reference_selection"],
            "reference_is_measured_record": value["reference_is_measured_record"],
            "series": projected_rows,
            "curve_definition": value["curve_definition"],
            "positive_shift_convention": value["positive_shift_convention"],
            "reference_covariance_status": value["reference_covariance_status"],
        }
    projected_rows: list[dict[str, object]] = []
    allowed_row = {
        "record_id",
        "voltage",
        "status",
        "reason",
        "shift_cm1",
        "scale",
        "background_intercept",
        "background_slope",
        "loss",
        "n_points",
        "target_native_indices",
        "mask_fixed_across_shifts",
        "positive_shift_convention",
        "interpolation",
        "extrapolation",
        "common_native_range_cm1",
        "reference_range_cm1",
        "target_range_cm1",
        "competing_minima",
        "reference_covariance_status",
        "reference_difference_is_identity",
    }
    required_row = allowed_row - {"reason", "reference_difference_is_identity"}
    for index, row in enumerate(series):
        if not isinstance(row, Mapping):
            raise PotentialResponseReportError(f"{location}.series[{index}] must be an object.")
        if row.get("status") == "unavailable":
            _c_exact(
                row,
                {
                    "record_id",
                    "voltage",
                    "status",
                    "reason",
                    "shift_cm1",
                    "positive_shift_convention",
                    "reference_covariance_status",
                },
                f"{location}.series[{index}]",
            )
            row_id = _c_str(row["record_id"], f"{location}.series[{index}].record_id")
            if row_id not in source_ids:
                raise PotentialResponseReportError(f"{location}.series[{index}] is not admitted.")
            _c_number(row["voltage"], f"{location}.series[{index}].voltage")
            _c_str(row["status"], f"{location}.series[{index}].status")
            _c_str(row["reason"], f"{location}.series[{index}].reason")
            _c_number(row["shift_cm1"], f"{location}.series[{index}].shift_cm1", nullable=True)
            _c_str(
                row["positive_shift_convention"],
                f"{location}.series[{index}].positive_shift_convention",
            )
            _c_str(
                row["reference_covariance_status"],
                f"{location}.series[{index}].reference_covariance_status",
            )
            projected_rows.append(
                {
                    "record_id": row_id,
                    "voltage": row["voltage"],
                    "status": row["status"],
                    "reason": row["reason"],
                    "shift_cm1": row["shift_cm1"],
                    "scale": None,
                    "background_intercept": None,
                    "background_slope": None,
                    "loss": None,
                    "positive_shift_convention": row[
                        "positive_shift_convention"
                    ],
                    "reference_covariance_status": row[
                        "reference_covariance_status"
                    ],
                    "reference_difference_is_identity": None,
                }
            )
            continue
        unknown = set(row) - allowed_row
        missing = required_row - set(row)
        if unknown or missing:
            raise PotentialResponseReportError(
                f"{location}.series[{index}] has unsupported or missing fields."
            )
        row_id = _c_str(row["record_id"], f"{location}.series[{index}].record_id")
        if row_id not in source_ids:
            raise PotentialResponseReportError(f"{location}.series[{index}] is not admitted.")
        _c_number(row["voltage"], f"{location}.series[{index}].voltage")
        _c_str(row["status"], f"{location}.series[{index}].status")
        if row.get("reason") is not None:
            _c_str(row["reason"], f"{location}.series[{index}].reason")
        _c_number(row["shift_cm1"], f"{location}.series[{index}].shift_cm1", nullable=True)
        _c_number(row["scale"], f"{location}.series[{index}].scale", nullable=True)
        _c_number(row["loss"], f"{location}.series[{index}].loss", nullable=True)
        _c_int(row["n_points"], f"{location}.series[{index}].n_points", nonnegative=True)
        _c_int_list(
            row["target_native_indices"],
            f"{location}.series[{index}].target_native_indices",
            nonnegative=True,
        )
        _c_bool(row["mask_fixed_across_shifts"], f"{location}.series[{index}].mask_fixed_across_shifts")
        for name in (
            "positive_shift_convention",
            "interpolation",
            "extrapolation",
            "reference_covariance_status",
        ):
            _c_str(row[name], f"{location}.series[{index}].{name}")
        for name in (
            "common_native_range_cm1",
            "reference_range_cm1",
            "target_range_cm1",
        ):
            _c_array(row[name], f"{location}.series[{index}].{name}", ndim=1)
        minima = row["competing_minima"]
        if not isinstance(minima, list):
            raise PotentialResponseReportError(
                f"{location}.series[{index}].competing_minima must be an array."
            )
        for minimum_index, minimum in enumerate(minima):
            if not isinstance(minimum, Mapping):
                raise PotentialResponseReportError(
                    f"{location}.series[{index}].competing_minima[{minimum_index}] must be an object."
                )
            _c_exact(
                minimum,
                {"shift_cm1", "loss"},
                f"{location}.series[{index}].competing_minima[{minimum_index}]",
            )
            _c_number(
                minimum["shift_cm1"],
                f"{location}.series[{index}].competing_minima[{minimum_index}].shift_cm1",
            )
            _c_number(
                minimum["loss"],
                f"{location}.series[{index}].competing_minima[{minimum_index}].loss",
            )
        if row.get("reference_difference_is_identity") is not None:
            _c_bool(
                row["reference_difference_is_identity"],
                f"{location}.series[{index}].reference_difference_is_identity",
            )
        projected_rows.append(
            {
                "record_id": row_id,
                "voltage": row["voltage"],
                "status": row["status"],
                "reason": row.get("reason"),
                "shift_cm1": row["shift_cm1"],
                "scale": row["scale"],
                "background_intercept": row["background_intercept"],
                "background_slope": row["background_slope"],
                "loss": row["loss"],
                "positive_shift_convention": row["positive_shift_convention"],
                "reference_covariance_status": row[
                    "reference_covariance_status"
                ],
                "reference_difference_is_identity": row.get(
                    "reference_difference_is_identity"
                ),
            }
        )
    return {
        "status": status,
        "reference_record_id": record_id,
        "reference_voltage": value["reference_voltage"],
        "reference_selection": value["reference_selection"],
        "reference_is_measured_record": value["reference_is_measured_record"],
        "series": projected_rows,
        "curve_definition": value["curve_definition"],
        "positive_shift_convention": value["positive_shift_convention"],
        "reference_covariance_status": value["reference_covariance_status"],
    }


def _c_shapley_projection(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    status = _c_str(value.get("status"), f"{location}.status")
    if status == "unavailable":
        _c_exact(value, {"status", "reason"}, location)
        return {
            "status": status,
            "reason": _c_str(value["reason"], f"{location}.reason"),
        }
    _c_exact(
        value,
        {
            "status",
            "features",
            "values",
            "base_value",
            "full_value",
            "sum_of_effects",
            "conservation_residual",
            "conservation",
            "permutations",
        },
        location,
    )
    if status != "available":
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    features = _c_string_list(value["features"], f"{location}.features")
    if features != ["center", "relative_proportion", "width"]:
        raise PotentialResponseReportError(f"{location}.features are unsupported.")
    values = value["values"]
    if not isinstance(values, Mapping) or set(values) != set(features):
        raise PotentialResponseReportError(f"{location}.values must match features.")
    values_out = {
        feature: _c_number(values[feature], f"{location}.values.{feature}")
        for feature in features
    }
    for name in (
        "base_value",
        "full_value",
        "sum_of_effects",
        "conservation_residual",
    ):
        _c_number(value[name], f"{location}.{name}")
    _c_bool(value["conservation"], f"{location}.conservation")
    _c_int(value["permutations"], f"{location}.permutations", nonnegative=True)
    return {
        "status": status,
        "features": features,
        "values": values_out,
        "base_value": value["base_value"],
        "full_value": value["full_value"],
        "sum_of_effects": value["sum_of_effects"],
        "conservation_residual": value["conservation_residual"],
        "conservation": value["conservation"],
        "permutations": value["permutations"],
    }


def _c_counterfactual_projection(
    value: object,
    location: str,
    *,
    source_ids: set[str],
) -> object:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    if value.get("status") == "unavailable":
        _c_exact(value, {"status", "reason"}, location)
        _c_str(value["status"], f"{location}.status")
        _c_str(value["reason"], f"{location}.reason")
        return {"status": "unavailable", "reason": value["reason"]}
    required_root = {
        "status",
        "reference_record_id",
        "reference_voltage",
        "features",
        "records",
        "feature_convention",
        "sign",
        "reference_cc_integral",
        "normalization",
        "causal_label",
    }
    unknown_root = set(value) - required_root - {"normalized_cc_envelope"}
    missing_root = required_root - set(value)
    if unknown_root or missing_root:
        raise PotentialResponseReportError(
            f"{location} has unsupported or missing fields."
        )
    if "normalized_cc_envelope" in value:
        _c_json_tree(value["normalized_cc_envelope"], f"{location}.normalized_cc_envelope")
    _c_str(value["status"], f"{location}.status")
    _c_str(value["reference_record_id"], f"{location}.reference_record_id")
    if value["reference_record_id"] not in source_ids:
        raise PotentialResponseReportError(
            f"{location}.reference_record_id is not an admitted source."
        )
    _c_number(value["reference_voltage"], f"{location}.reference_voltage")
    _c_string_list(value["features"], f"{location}.features")
    if value["features"] != ["center", "relative_proportion", "width"]:
        raise PotentialResponseReportError(f"{location}.features are unsupported.")
    _c_str(value["feature_convention"], f"{location}.feature_convention")
    _c_str(value["sign"], f"{location}.sign")
    _c_number(value["reference_cc_integral"], f"{location}.reference_cc_integral")
    _c_str(value["normalization"], f"{location}.normalization")
    _c_str(value["causal_label"], f"{location}.causal_label")
    if not isinstance(value["records"], list):
        raise PotentialResponseReportError(f"{location}.records must be an array.")
    if value["status"] != "available":
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    for index, row in enumerate(value["records"]):
        row_location = f"{location}.records[{index}]"
        if not isinstance(row, Mapping):
            raise PotentialResponseReportError(f"{row_location} must be an object.")
        if row.get("status") not in {"available", "unavailable"}:
            raise PotentialResponseReportError(f"{row_location}.status is unsupported.")
        row_id = _c_str(row.get("record_id"), f"{row_location}.record_id")
        if row_id not in source_ids:
            raise PotentialResponseReportError(f"{row_location}.record_id is not admitted.")
    projected_input = all(
        isinstance(item, Mapping) and "coalitions" not in item
        for item in value["records"]
    )
    if projected_input:
        projected_records: list[dict[str, object]] = []
        for index, row in enumerate(value["records"]):
            if not isinstance(row, Mapping):
                raise PotentialResponseReportError(
                    f"{location}.records[{index}] must be an object."
                )
            if row.get("status") == "unavailable":
                _c_exact(
                    row,
                    {"record_id", "voltage", "status", "reason"},
                    f"{location}.records[{index}]",
                )
                _c_str(row["record_id"], f"{location}.records[{index}].record_id")
                _c_number(row["voltage"], f"{location}.records[{index}].voltage")
                _c_str(row["status"], f"{location}.records[{index}].status")
                _c_str(row["reason"], f"{location}.records[{index}].reason")
                projected_records.append(dict(row))
                continue
            _c_exact(
                row,
                {"record_id", "voltage", "status", "reason", "shapley"},
                f"{location}.records[{index}]",
            )
            _c_str(row["record_id"], f"{location}.records[{index}].record_id")
            if row["record_id"] not in source_ids:
                raise PotentialResponseReportError(
                    f"{location}.records[{index}].record_id is not an admitted source."
                )
            _c_number(row["voltage"], f"{location}.records[{index}].voltage")
            _c_str(row["status"], f"{location}.records[{index}].status")
            if row["reason"] is not None:
                _c_str(row["reason"], f"{location}.records[{index}].reason")
            shapley = row["shapley"]
            if not isinstance(shapley, Mapping) or set(shapley) != {
                "apex_cm1",
                "centroid_cm1",
                "registration_shift_cm1",
            }:
                raise PotentialResponseReportError(
                    f"{location}.records[{index}].shapley has unsupported quantities."
                )
            projected_records.append(
                {
                    "record_id": row["record_id"],
                    "voltage": row["voltage"],
                    "status": row["status"],
                    "reason": row["reason"],
                    "shapley": {
                        quantity: _c_shapley_projection(
                            shapley[quantity],
                            f"{location}.records[{index}].shapley.{quantity}",
                        )
                        for quantity in (
                            "apex_cm1",
                            "centroid_cm1",
                            "registration_shift_cm1",
                        )
                    },
                }
            )
        return {
            "status": value["status"],
            "reference_record_id": value["reference_record_id"],
            "reference_voltage": value["reference_voltage"],
            "features": value["features"],
            "records": projected_records,
            "feature_convention": value["feature_convention"],
            "sign": value["sign"],
            "reference_cc_integral": value["reference_cc_integral"],
            "normalization": value["normalization"],
            "causal_label": value["causal_label"],
        }
    projected_records: list[dict[str, object]] = []
    for index, row in enumerate(value["records"]):
        if not isinstance(row, Mapping):
            raise PotentialResponseReportError(
                f"{location}.records[{index}] must be an object."
            )
        if row.get("status") == "unavailable":
            _c_exact(
                row,
                {"record_id", "voltage", "status", "reason"},
                f"{location}.records[{index}]",
            )
            _c_str(row["record_id"], f"{location}.records[{index}].record_id")
            _c_number(row["voltage"], f"{location}.records[{index}].voltage")
            _c_str(row["status"], f"{location}.records[{index}].status")
            _c_str(row["reason"], f"{location}.records[{index}].reason")
            projected_records.append(
                {
                    "record_id": row["record_id"],
                    "voltage": row["voltage"],
                    "status": row["status"],
                    "reason": row["reason"],
                }
            )
            continue
        required_row = {"record_id", "voltage", "status", "coalitions", "shapley"}
        unknown_row = set(row) - required_row - {"reason"}
        missing_row = required_row - set(row)
        if unknown_row or missing_row:
            raise PotentialResponseReportError(
                f"{location}.records[{index}] has unsupported or missing fields."
            )
        _c_str(row["record_id"], f"{location}.records[{index}].record_id")
        if row["record_id"] not in source_ids:
            raise PotentialResponseReportError(
                f"{location}.records[{index}].record_id is not an admitted source."
            )
        _c_number(row["voltage"], f"{location}.records[{index}].voltage")
        _c_str(row["status"], f"{location}.records[{index}].status")
        if row.get("reason") is not None:
            _c_str(row["reason"], f"{location}.records[{index}].reason")
        if not isinstance(row["coalitions"], Mapping) or not isinstance(
            row["shapley"], Mapping
        ):
            raise PotentialResponseReportError(
                f"{location}.records[{index}] coalition/shapley nodes must be objects."
            )
        shapley = row["shapley"]
        if set(shapley) != {
            "apex_cm1",
            "centroid_cm1",
            "registration_shift_cm1",
        }:
            raise PotentialResponseReportError(
                f"{location}.records[{index}].shapley has unsupported quantities."
            )
        shapley_projection = {
            quantity: _c_shapley_projection(
                shapley[quantity],
                f"{location}.records[{index}].shapley.{quantity}",
            )
            for quantity in (
                "apex_cm1",
                "centroid_cm1",
                "registration_shift_cm1",
            )
        }
        projected_records.append(
            {
                "record_id": row["record_id"],
                "voltage": row["voltage"],
                "status": row["status"],
                "reason": row.get("reason"),
                "shapley": shapley_projection,
            }
        )
    return {
        "status": value["status"],
        "reference_record_id": value["reference_record_id"],
        "reference_voltage": value["reference_voltage"],
        "features": value["features"],
        "records": projected_records,
        "feature_convention": value["feature_convention"],
        "sign": value["sign"],
        "reference_cc_integral": value["reference_cc_integral"],
        "normalization": value["normalization"],
        "causal_label": value["causal_label"],
    }


def _c_timestamp_diagnostics_projection(
    value: Mapping[str, Any],
    location: str,
) -> dict[str, object]:
    if value.get("status") == "unavailable":
        _c_exact(
            value,
            {"status", "reason", "timestamp_source", "no_ordering_time_substitution"},
            location,
        )
        _c_str(value["status"], f"{location}.status")
        _c_str(value["reason"], f"{location}.reason")
        _c_str(value["timestamp_source"], f"{location}.timestamp_source")
        _c_bool(
            value["no_ordering_time_substitution"],
            f"{location}.no_ordering_time_substitution",
        )
        return {
            "status": value["status"],
            "reason": value["reason"],
            "timestamp_source": value["timestamp_source"],
            "no_ordering_time_substitution": value[
                "no_ordering_time_substitution"
            ],
        }
    expected = {
        "status",
        "timestamp_source",
        "n_actual_timestamps",
        "u_t_correlation",
        "design_condition",
        "design",
        "regressions",
        "losses_are_distinct",
        "no_ordering_time_substitution",
    }
    if "reason" in value:
        expected.add("reason")
    _c_exact(value, expected, location)
    status = _c_str(value["status"], f"{location}.status")
    if status not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    _c_optional_text(value.get("reason"), f"{location}.reason")
    _c_str(value["timestamp_source"], f"{location}.timestamp_source")
    _c_int(value["n_actual_timestamps"], f"{location}.n_actual_timestamps", nonnegative=True)
    _c_number(value["u_t_correlation"], f"{location}.u_t_correlation", nullable=True)
    for name in ("design_condition", "design"):
        design = value[name]
        if not isinstance(design, Mapping):
            raise PotentialResponseReportError(f"{location}.{name} must be an object.")
        allowed = {"voltage_centered", "time_centered_seconds"}
        if name == "design":
            allowed.add("U_t_correlation")
        _c_exact(design, allowed, f"{location}.{name}")
        _c_bool(design["voltage_centered"], f"{location}.{name}.voltage_centered")
        _c_bool(design["time_centered_seconds"], f"{location}.{name}.time_centered_seconds")
        if name == "design":
            _c_number(
                design["U_t_correlation"],
                f"{location}.{name}.U_t_correlation",
                nullable=True,
            )
    regressions = value["regressions"]
    if not isinstance(regressions, Mapping) or set(regressions) != {
        "U_only",
        "t_only",
        "U_plus_t",
    }:
        raise PotentialResponseReportError(
            f"{location}.regressions must contain the three declared fits."
        )
    for name, regression in regressions.items():
        if not isinstance(regression, Mapping):
            raise PotentialResponseReportError(
                f"{location}.regressions.{name} must be an object."
            )
        regression_location = f"{location}.regressions.{name}"
        _c_str(regression.get("status"), f"{regression_location}.status")
        if regression["status"] == "unavailable":
            expected = {"status", "reason", "loss"}
            if name == "U_plus_t" and "ridge_diagnostic" in regression:
                expected.add("ridge_diagnostic")
            _c_exact(regression, expected, regression_location)
            _c_str(regression["reason"], f"{regression_location}.reason")
            _c_number(regression["loss"], f"{regression_location}.loss", nullable=True)
        else:
            expected = {
                "status",
                "coefficients",
                "loss",
                "n",
                "rank",
                "condition_number",
                "potential_associated_label",
            }
            if name == "U_plus_t":
                expected.add("ridge_diagnostic")
            _c_exact(regression, expected, regression_location)
            _c_array(regression["coefficients"], f"{regression_location}.coefficients", ndim=1)
            _c_number(regression["loss"], f"{regression_location}.loss")
            _c_int(regression["n"], f"{regression_location}.n", nonnegative=True)
            _c_int(regression["rank"], f"{regression_location}.rank", nonnegative=True)
            _c_number(
                regression["condition_number"],
                f"{regression_location}.condition_number",
                nullable=regression["status"] == "qualified_rank_deficient",
            )
            _c_optional_text(
                regression["potential_associated_label"],
                f"{regression_location}.potential_associated_label",
            )
        if name == "U_plus_t" and "ridge_diagnostic" in regression:
            ridge = regression["ridge_diagnostic"]
            ridge_location = f"{regression_location}.ridge_diagnostic"
            if not isinstance(ridge, Mapping):
                raise PotentialResponseReportError(f"{ridge_location} must be an object.")
            status = _c_str(ridge.get("status"), f"{ridge_location}.status")
            if status == "unavailable":
                _c_exact(ridge, {"status", "reason"}, ridge_location)
                _c_str(ridge["reason"], f"{ridge_location}.reason")
            else:
                _c_exact(
                    ridge,
                    {"status", "lambda", "coefficients", "loss", "label"},
                    ridge_location,
                )
                if status == "available":
                    _c_number(ridge["lambda"], f"{ridge_location}.lambda")
                    _c_array(ridge["coefficients"], f"{ridge_location}.coefficients", ndim=1)
                    _c_number(ridge["loss"], f"{ridge_location}.loss")
                    _c_str(ridge["label"], f"{ridge_location}.label")
    _c_bool(value["losses_are_distinct"], f"{location}.losses_are_distinct")
    _c_bool(
        value["no_ordering_time_substitution"],
        f"{location}.no_ordering_time_substitution",
    )
    return _c_json_tree(value, location)


def _c_derivative_projection(
    model_id: str,
    model: Mapping[str, Any],
    location: str,
    *,
    group_id: str,
    settings: PotentialResponseSettings,
    source_ids: set[str],
) -> dict[str, object]:
    observables = model.get("observables")
    if observables is None:
        return {
            "group_id": group_id,
            "model_id": model_id,
            "status": "unavailable",
            "reason": "not_recorded",
            "quantity_scope": None,
            "records": [],
            "components": {
                canonical_role(band.role): []
                for band in settings.bands
            },
            "trajectories": {"status": "unavailable", "reason": "not_recorded"},
            "ratios": {},
            "registration": {"status": "unavailable", "reason": "not_recorded", "series": []},
            "counterfactuals": {"status": "unavailable", "reason": "not_recorded"},
            "timestamp_diagnostics": {
                "status": "unavailable",
                "reason": "not_recorded",
                "timestamp_source": "not_recorded",
                "no_ordering_time_substitution": True,
            },
            "reference_covariance_status": "not_recorded",
        }
    model_record_ids = {
        str(item.get("record_id"))
        for item in model.get("records", [])
        if isinstance(item, Mapping) and item.get("record_id") is not None
    }
    closed = _c_closed_observables_projection(
        observables,
        f"{location}.observables",
        model_id=model_id,
        settings=settings,
        source_ids=source_ids,
        model_record_ids=model_record_ids,
    )
    return {
        "group_id": group_id,
        "model_id": model_id,
        "status": closed["status"],
        "reason": None,
        "quantity_scope": closed["quantity_scope"],
        "records": closed["records"],
        "components": closed["components"],
        "trajectories": closed["trajectories"],
        "ratios": closed["ratios"],
        "registration": closed["registration"],
        "counterfactuals": closed["counterfactuals"],
        "timestamp_diagnostics": closed["timestamp_diagnostics"],
        "reference_covariance_status": closed["reference_covariance_status"],
    }


_C_SUMMARY_KEYS = {
    "status",
    "scope",
    "within_source_spot_sweep",
    "n_expected",
    "n_expected_known",
    "n_unidentified_rows",
    "unidentified_rows",
    "denominator_status",
    "n_used",
    "missing",
    "missing_ids_reasons",
    "equal_spot_weights",
    "mean",
    "arithmetic_mean",
    "sd_ddof1",
    "sem",
    "single_spot_status",
    "scope_fields",
    "calibrated_coverage",
    "replication_caveat",
    "approved_band_only",
    "reml",
    "reml_mean",
    "reml_variance",
    "tau",
    "t_ci",
    "identity",
    "model_id",
    "quantity",
    "role",
    "voltage",
    "reference_voltage",
    "rows",
    "units",
    "quantity_scope",
    "reference_covariance_status",
}


def _c_t_ci_projection(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(value, {"status", "confidence_level", "lower", "upper", "df"}, location)
    status = _c_str(value["status"], f"{location}.status")
    if status not in {"available", "unavailable_single_or_missing_spot_variance"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    level = _c_number(value["confidence_level"], f"{location}.confidence_level")
    if not 0.0 < float(level) < 1.0:
        raise PotentialResponseReportError(f"{location}.confidence_level is outside (0, 1).")
    lower = _c_number(value["lower"], f"{location}.lower", nullable=True)
    upper = _c_number(value["upper"], f"{location}.upper", nullable=True)
    df = _c_int(value["df"], f"{location}.df", nonnegative=True)
    if status == "available" and (lower is None or upper is None):
        raise PotentialResponseReportError(f"{location}.available CI requires endpoints.")
    if status != "available" and (lower is not None or upper is not None):
        raise PotentialResponseReportError(f"{location}.unavailable CI cannot have endpoints.")
    return {
        "status": status,
        "confidence_level": level,
        "lower": lower,
        "upper": upper,
        "df": df,
    }


def _c_reml_projection(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    allowed = {
        "status",
        "tau",
        "tau2",
        "mean",
        "variance",
        "method",
        "n",
        "objective",
    }
    if set(value) - allowed or {"status", "tau", "mean", "variance"} - set(value):
        raise PotentialResponseReportError(f"{location} has unsupported or missing fields.")
    status = _c_str(value["status"], f"{location}.status")
    result = {
        "status": status,
        "tau": _c_number(value["tau"], f"{location}.tau", nullable=True),
        "tau2": _c_number(value.get("tau2"), f"{location}.tau2", nullable=True),
        "mean": _c_number(value["mean"], f"{location}.mean", nullable=True),
        "variance": _c_number(value["variance"], f"{location}.variance", nullable=True),
        "method": _c_optional_text(value.get("method"), f"{location}.method"),
        "n": (
            None
            if value.get("n") is None
            else _c_int(value["n"], f"{location}.n", nonnegative=True)
        ),
        "objective": _c_number(value.get("objective"), f"{location}.objective", nullable=True),
    }
    if status == "available":
        if result["method"] is None or result["tau"] is None or result["mean"] is None:
            raise PotentialResponseReportError(f"{location}.available REML requires typed values.")
    return result


def _c_summary_projection(
    value: object,
    location: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    unknown = set(value) - _C_SUMMARY_KEYS
    if unknown:
        raise PotentialResponseReportError(
            f"{location} contains unsupported fields: {sorted(unknown)}."
        )
    identity = value.get("identity", {})
    if not isinstance(identity, Mapping):
        raise PotentialResponseReportError(f"{location}.identity must be an object.")
    if set(identity) - {
        "metal",
        "compound",
        "cohort",
        "electrode_id",
        "batch_id",
        "reference_voltage",
    }:
        raise PotentialResponseReportError(f"{location}.identity contains unsupported fields.")
    identity_projection: dict[str, object] = {}
    for name, item in identity.items():
        identity_projection[name] = _c_optional_text(item, f"{location}.identity.{name}") if name != "reference_voltage" else _c_number(item, f"{location}.identity.{name}", nullable=True)
    result: dict[str, object] = {
        "status": _c_str(value.get("status"), f"{location}.status"),
        "scope": _c_optional_text(value.get("scope"), f"{location}.scope"),
        "n_expected": _c_int(value["n_expected"], f"{location}.n_expected", nonnegative=True) if value.get("n_expected") is not None else None,
        "n_expected_known": _c_int(value["n_expected_known"], f"{location}.n_expected_known", nonnegative=True),
        "n_unidentified_rows": _c_int(value["n_unidentified_rows"], f"{location}.n_unidentified_rows", nonnegative=True),
        "denominator_status": _c_str(value["denominator_status"], f"{location}.denominator_status"),
        "n_used": _c_int(value["n_used"], f"{location}.n_used", nonnegative=True),
        "equal_spot_weights": _c_bool(value["equal_spot_weights"], f"{location}.equal_spot_weights"),
        "mean": _c_number(value["mean"], f"{location}.mean", nullable=True),
        "arithmetic_mean": _c_number(value["arithmetic_mean"], f"{location}.arithmetic_mean", nullable=True),
        "sd_ddof1": _c_number(value["sd_ddof1"], f"{location}.sd_ddof1", nullable=True),
        "sem": _c_number(value["sem"], f"{location}.sem", nullable=True),
        "single_spot_status": _c_optional_text(value["single_spot_status"], f"{location}.single_spot_status"),
        "scope_fields": _c_string_list(value["scope_fields"], f"{location}.scope_fields"),
        "calibrated_coverage": _c_bool(value["calibrated_coverage"], f"{location}.calibrated_coverage"),
        "replication_caveat": _c_str(value["replication_caveat"], f"{location}.replication_caveat"),
        "approved_band_only": _c_bool(value["approved_band_only"], f"{location}.approved_band_only"),
        "reml": _c_reml_projection(value["reml"], f"{location}.reml"),
        "reml_mean": _c_number(value["reml_mean"], f"{location}.reml_mean", nullable=True),
        "reml_variance": _c_number(value["reml_variance"], f"{location}.reml_variance", nullable=True),
        "tau": _c_number(value["tau"], f"{location}.tau", nullable=True),
        "t_ci": _c_t_ci_projection(value["t_ci"], f"{location}.t_ci"),
        "identity": identity_projection,
        "model_id": _c_optional_text(value.get("model_id"), f"{location}.model_id"),
        "quantity": _c_optional_text(value.get("quantity"), f"{location}.quantity"),
        "role": _c_optional_text(value.get("role"), f"{location}.role"),
        "voltage": _c_number(value.get("voltage"), f"{location}.voltage", nullable=True),
        "reference_voltage": _c_number(value.get("reference_voltage"), f"{location}.reference_voltage", nullable=True),
        "units": _c_optional_text(value.get("units"), f"{location}.units"),
        "quantity_scope": _c_optional_text(value.get("quantity_scope"), f"{location}.quantity_scope"),
        "reference_covariance_status": _c_optional_text(
            value.get("reference_covariance_status"),
            f"{location}.reference_covariance_status",
        ),
    }
    if result["status"] not in {"available", "partial", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    return result


def _c_voltage_scope_projection(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "status",
        "full_ranges",
        "overlap_status",
        "overlap_au_ag_range",
        "actual_common_au_ag_voltages",
        "actual_common_au_ag_range",
        "unknown_records",
        "endpoint_extrapolation",
    }
    _c_exact(value, expected, location)
    return {
        "status": _c_str(value["status"], f"{location}.status"),
        "full_ranges": _c_json_tree(value["full_ranges"], f"{location}.full_ranges"),
        "overlap_status": _c_str(value["overlap_status"], f"{location}.overlap_status"),
        "overlap_au_ag_range": _c_array(value["overlap_au_ag_range"], f"{location}.overlap_au_ag_range", ndim=1) if value["overlap_au_ag_range"] is not None else None,
        "actual_common_au_ag_voltages": _c_array(value["actual_common_au_ag_voltages"], f"{location}.actual_common_au_ag_voltages", ndim=1),
        "actual_common_au_ag_range": _c_array(value["actual_common_au_ag_range"], f"{location}.actual_common_au_ag_range", ndim=1) if value["actual_common_au_ag_range"] is not None else None,
        "unknown_records": _c_json_tree(value["unknown_records"], f"{location}.unknown_records"),
        "endpoint_extrapolation": _c_str(value["endpoint_extrapolation"], f"{location}.endpoint_extrapolation"),
    }


def _c_diagnostics_projection(
    payload: Mapping[str, Any],
    *,
    settings: PotentialResponseSettings,
    source_ids: set[str],
) -> dict[str, object]:
    diagnostics = payload.get("diagnostics")
    if diagnostics is None:
        return {
            "status": "unavailable",
            "reason": "not_recorded",
            "scope": None,
            "voltage_scope": {
                "status": "unavailable",
                "full_ranges": {},
                "overlap_status": "not_recorded",
                "overlap_au_ag_range": None,
                "actual_common_au_ag_voltages": [],
                "actual_common_au_ag_range": None,
                "unknown_records": [],
                "endpoint_extrapolation": "not_recorded",
            },
            "ratio_comparison_policy": None,
            "spot_summaries": [],
            "reference_covariance_status": None,
            "causal_status": None,
        }
    if not isinstance(diagnostics, Mapping):
        raise PotentialResponseReportError("C payload diagnostics must be an object.")
    allowed = {
        "scope",
        "voltage_scope",
        "ratio_comparison_policy",
        "spot_summaries",
        "reference_covariance_status",
        "causal_status",
    }
    unknown = set(diagnostics) - allowed - {"groups"}
    if unknown:
        raise PotentialResponseReportError(
            f"C diagnostics contains unsupported fields: {sorted(unknown)}."
        )
    voltage_scope = diagnostics.get("voltage_scope")
    if not isinstance(voltage_scope, Mapping):
        raise PotentialResponseReportError("C diagnostics.voltage_scope must be an object.")
    raw_summaries = diagnostics.get("spot_summaries", {})
    if isinstance(raw_summaries, Mapping):
        summary_items = list(raw_summaries.items())
    elif isinstance(raw_summaries, list):
        summary_items = [(str(index), item) for index, item in enumerate(raw_summaries)]
    else:
        raise PotentialResponseReportError("C diagnostics.spot_summaries must be an object or array.")
    summaries = [
        _c_summary_projection(summary, f"payload.diagnostics.spot_summaries[{key}]")
        for key, summary in summary_items
    ]
    raw_groups = diagnostics.get("groups", [])
    if not isinstance(raw_groups, list):
        raise PotentialResponseReportError("C diagnostics.groups must be an array.")
    for group_index, group in enumerate(raw_groups):
        if not isinstance(group, Mapping):
            raise PotentialResponseReportError(
                f"payload.diagnostics.groups[{group_index}] must be an object."
            )
        _c_exact(
            group,
            {"group_id", "models"},
            f"payload.diagnostics.groups[{group_index}]",
        )
        _c_str(
            group["group_id"],
            f"payload.diagnostics.groups[{group_index}].group_id",
        )
        models = group["models"]
        if not isinstance(models, Mapping) or set(models) != set(settings.models):
            raise PotentialResponseReportError(
                f"payload.diagnostics.groups[{group_index}].models is not settings-bound."
            )
        for model_id, observables in models.items():
            if not isinstance(observables, Mapping):
                raise PotentialResponseReportError(
                    f"payload.diagnostics.groups[{group_index}].models.{model_id} must be an object."
                )
            model_records = {
                str(item.get("record_id"))
                for item in observables.get("records", [])
                if isinstance(item, Mapping) and item.get("record_id") is not None
            }
            _c_closed_observables_projection(
                observables,
                f"payload.diagnostics.groups[{group_index}].models.{model_id}",
                model_id=model_id,
                settings=settings,
                source_ids=source_ids,
                model_record_ids=model_records,
            )
    result: dict[str, object] = {
        "status": "available",
        "reason": None,
        "scope": diagnostics.get("scope"),
        "voltage_scope": _c_voltage_scope_projection(
            voltage_scope,
            "payload.diagnostics.voltage_scope",
        ),
        "ratio_comparison_policy": diagnostics.get("ratio_comparison_policy"),
        "spot_summaries": summaries,
        "reference_covariance_status": diagnostics.get("reference_covariance_status"),
        "causal_status": diagnostics.get("causal_status"),
    }
    for name in ("scope", "ratio_comparison_policy", "reference_covariance_status", "causal_status"):
        if result[name] is not None:
            _c_str(result[name], f"payload.diagnostics.{name}")
    return result


def _c_uncertainty_projection(payload: Mapping[str, Any], diagnostics: Mapping[str, object]) -> dict[str, object]:
    if payload.get("uncertainty") not in (None, {}):
        raise PotentialResponseReportError(
            "Unsupported reviewed uncertainty variant; no typed registry is available."
        )
    validation = payload.get("validation")
    if validation is not None:
        if not isinstance(validation, Mapping):
            raise PotentialResponseReportError("C validation must be an object.")
        status = validation.get("status")
        if status != "not_requested":
            raise PotentialResponseReportError(
                "Unsupported reviewed bootstrap/validation variant; retain it as evidence only."
            )
        allowed_not_requested = {
            "schema_version",
            "status",
            "configuration",
            "input_sha256",
            "settings_sha256",
            "bootstrap_ledger",
            "calibration_status",
            "reference_covariance_status",
            "interval_claim",
        }
        unknown = set(validation) - allowed_not_requested
        if unknown:
            raise PotentialResponseReportError(
                "Unsupported reviewed validation fields affect scientific identity."
            )
        if validation.get("calibration_status") not in (
            None,
            "observed_profile_uncalibrated",
        ):
            raise PotentialResponseReportError(
                "Unsupported reviewed validation calibration status."
            )
        if validation.get("interval_claim") not in (None, "none"):
            raise PotentialResponseReportError(
                "Unsupported reviewed validation interval claim."
            )
    summaries = diagnostics.get("spot_summaries")
    entries: list[dict[str, object]] = []
    if isinstance(summaries, Mapping):
        summary_items = list(summaries.values())
    elif isinstance(summaries, list):
        summary_items = summaries
    else:
        summary_items = []
    has_available = False
    if summary_items:
        for index, summary in enumerate(summary_items):
            if not isinstance(summary, Mapping):
                raise PotentialResponseReportError(
                    f"diagnostics.spot_summaries[{index}] must be an object."
                )
            summary_projection = _c_summary_projection(
                summary,
                f"diagnostics.spot_summaries[{index}]",
            )
            t_ci = summary.get("t_ci")
            reml = summary.get("reml")
            if t_ci is None and reml is None:
                continue
            t_ci_projection = (
                _c_t_ci_projection(
                    t_ci,
                    f"diagnostics.spot_summaries[{index}].t_ci",
                )
                if t_ci is not None
                else None
            )
            reml_projection = (
                _c_reml_projection(
                    reml,
                    f"diagnostics.spot_summaries[{index}].reml",
                )
                if reml is not None
                else None
            )
            uncertainty: dict[str, object] = {
                "identity": summary_projection["identity"],
                "status": summary_projection["status"],
                "model_id": summary.get("model_id"),
                "quantity": summary.get("quantity"),
                "role": summary.get("role"),
                "voltage": summary_projection["voltage"],
                "reference_voltage": summary_projection["reference_voltage"],
                "t_ci": t_ci_projection,
                "reml": reml_projection,
            }
            for source in (t_ci, reml):
                if isinstance(source, Mapping) and source.get("status") == "available":
                    has_available = True
            for name in ("model_id", "quantity", "role"):
                if uncertainty[name] is not None:
                    _c_str(uncertainty[name], f"diagnostics.spot_summaries[{index}].{name}")
            entries.append(uncertainty)
    return {
        "status": "available" if has_available else "unavailable",
        "reason": None if has_available else (
            "not_automatically_estimated" if entries else "not_recorded"
        ),
        "spot_summary_uncertainty": entries,
        "bootstrap": {
            "status": "unavailable",
            "reason": "unregistered_metric_registry",
        },
    }


def _c_selection_projection(
    payload: Mapping[str, Any],
    groups: list[Mapping[str, object]],
    settings: PotentialResponseSettings,
) -> dict[str, object]:
    selected = payload.get("selected_model")
    if selected is None:
        selected = payload.get("selection")
    if selected is not None:
        if not isinstance(selected, Mapping):
            raise PotentialResponseReportError("C payload selection must be an object.")
        allowed = {
            "status",
            "reason",
            "model_id",
            "selected_model",
            "selected",
            "scope",
            "criterion",
            "groups",
            "models",
            "flags",
        }
        unknown = set(selected) - allowed
        if unknown:
            raise PotentialResponseReportError(
                f"payload.selection contains unsupported fields: {sorted(unknown)}."
            )
        selected = _c_scalar_tree(selected, "payload.selection")
        for name in ("model_id", "selected_model", "selected", "scope", "criterion"):
            if name in selected and selected[name] is not None:
                _c_str(selected[name], f"payload.selection.{name}")
        if selected.get("status") is not None:
            _c_str(selected["status"], "payload.selection.status")
        if selected.get("reason") is not None:
            _c_str(selected["reason"], "payload.selection.reason")
        if selected.get("model_id") is not None and selected["model_id"] not in settings.models:
            raise PotentialResponseReportError(
                "payload.selection.model_id is not in settings.models."
            )
        if selected.get("selected_model") is not None and selected["selected_model"] not in settings.models:
            raise PotentialResponseReportError(
                "payload.selection.selected_model is not in settings.models."
            )
        if selected.get("groups") is not None:
            if not isinstance(selected["groups"], list) or any(
                not isinstance(item, str) for item in selected["groups"]
            ):
                raise PotentialResponseReportError(
                    "payload.selection.groups must be an array of strings."
                )
        if selected.get("models") is not None:
            if not isinstance(selected["models"], list) or any(
                not isinstance(item, str) or item not in settings.models
                for item in selected["models"]
            ):
                raise PotentialResponseReportError(
                    "payload.selection.models must use settings model IDs."
                )
        if selected.get("flags") is not None:
            _c_string_list(selected["flags"], "payload.selection.flags")
    else:
        selected = {
            "status": "unavailable",
            "reason": "model_selection_not_recorded",
        }
    return {
        "status": "available" if selected.get("status") not in {"unavailable", None} else "unavailable",
        "reason": None if selected.get("status") not in {"unavailable", None} else "model_selection_not_recorded",
        "model_order": list(settings.models),
        "groups": [group["group_id"] for group in groups],
        "producer_selection": selected,
    }


def _c_result_projection(payload: Mapping[str, Any]) -> dict[str, object]:
    try:
        settings = PotentialResponseSettings.from_dict(payload["settings"])
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError("C result settings are invalid.") from error
    settings_dict = _c_json_tree(payload["settings"], "payload.settings")
    settings_hash = _c_hash(payload.get("settings_sha256"), "payload.settings_sha256")
    if settings_hash != canonical_sha256(settings_dict):
        raise PotentialResponseReportError("C result settings hash does not match settings.")
    input_hash = _c_hash(payload.get("input_sha256"), "payload.input_sha256")
    if settings.review_input_sha256 is not None and settings.review_input_sha256 != input_hash:
        raise PotentialResponseReportError(
            "C result settings review_input_sha256 does not match input_sha256."
        )
    observations = _c_source_observations(payload)
    source_by_id = {str(item["record_id"]): item for item in observations}
    groups_raw = payload.get("groups")
    if not isinstance(groups_raw, list):
        raise PotentialResponseReportError("C result groups must be an array.")
    groups = [
        _c_group_projection(
            group,
            f"payload.groups[{index}]",
            settings,
            source_by_id,
        )
        for index, group in enumerate(groups_raw)
    ]
    provenance = payload.get("provenance")
    producer_profile = (
        provenance.get("profile_id")
        if isinstance(provenance, Mapping)
        else None
    )
    if producer_profile is not None:
        _c_str(producer_profile, "payload.provenance.profile_id")
        for group in groups:
            for model in group["models"]:
                profile_id = model.get("profile_id")
                if profile_id is not None and profile_id != producer_profile:
                    raise PotentialResponseReportError(
                        "C result model profile_id disagrees with provenance.profile_id."
                    )
    code_hashes = payload.get("code_hashes")
    if not isinstance(code_hashes, Mapping) or any(
        not isinstance(key, str)
        or _c_hash(value, f"payload.code_hashes.{key}") is None
        for key, value in code_hashes.items()
    ):
        raise PotentialResponseReportError("C result code_hashes must be a digest map.")
    diagnostics = _c_diagnostics_projection(
        payload,
        settings=settings,
        source_ids=set(source_by_id),
    )
    derived: list[dict[str, object]] = []
    for group_index, raw_group in enumerate(groups_raw):
        if not isinstance(raw_group, Mapping) or not isinstance(raw_group.get("models"), Mapping):
            raise PotentialResponseReportError("C result group models must be an object.")
        for model_id in settings.models:
            raw_model = raw_group["models"][model_id]
            if isinstance(raw_model, Mapping):
                derived.append(
                    _c_derivative_projection(
                        model_id,
                        raw_model,
                        f"payload.groups[{group_index}].models.{model_id}",
                        group_id=str(raw_group["group_id"]),
                        settings=settings,
                        source_ids=set(source_by_id),
                    )
                )
    result: dict[str, object] = {
        "schema_version": _C_RESULT_SCHEMA_VERSION,
        "kind": _C_REFERENCE_KIND,
        "level": _C_REFERENCE_LEVEL_RESULT,
        "source_schema_version": payload.get("schema_version"),
        "input_sha256": input_hash,
        "settings_sha256": settings_hash,
        "settings": settings_dict,
        "effective_settings": settings.to_dict(),
        "scientific_code_hashes": dict(code_hashes),
        "status": _c_str(payload.get("status"), "payload.status"),
        "execution_status": payload.get("execution_status", "completed"),
        "currentness": payload.get("currentness", "current"),
        "interpretation_scope": payload.get("interpretation_scope", "conditional"),
        "calibration_status": payload.get(
            "calibration_status", "observed_profile_uncalibrated"
        ),
        "observations": observations,
        "groups": groups,
        "selection": _c_selection_projection(payload, groups, settings),
        "derived": derived,
        "diagnostics": diagnostics,
        "uncertainty": _c_uncertainty_projection(payload, diagnostics),
    }
    if result["source_schema_version"] != POTENTIAL_RESPONSE_SCHEMA_VERSION:
        raise PotentialResponseReportError("C result source schema is unsupported.")
    for name in ("execution_status", "currentness", "interpretation_scope", "calibration_status"):
        _c_str(result[name], f"payload.{name}")
    if result["execution_status"] not in {"completed", "failed"}:
        raise PotentialResponseReportError("C result execution_status is unsupported.")
    if result["currentness"] not in {"current", "stale", "unavailable"}:
        raise PotentialResponseReportError("C result currentness is unsupported.")
    if result["interpretation_scope"] != "conditional":
        raise PotentialResponseReportError("C result interpretation_scope is unsupported.")
    if result["calibration_status"] != "observed_profile_uncalibrated":
        raise PotentialResponseReportError("C result calibration status is unsupported.")
    return result


_C_OPERATIONAL_PAYLOAD_FIELDS = frozenset(
    {
        "figure_spec",
        "figure_selection",
        "asset_inventory",
        "assets",
        "destination",
        "output_path",
        "report_path",
        "generated_at",
        "save_time",
        "renderer",
        "renderer_version",
        "dpi",
    }
)


def _c_evidence_payload(payload: Mapping[str, Any]) -> dict[str, object]:
    """Retain producer data while excluding downstream render/receipt metadata."""
    result: dict[str, object] = {}
    for key, value in payload.items():
        if key in _C_OPERATIONAL_PAYLOAD_FIELDS:
            continue
        if key == "payload_sha256":
            continue
        result[key] = _c_json_tree(value, f"payload.{key}")
    return result


def _c_evidence_mirrors(payload: Mapping[str, Any]) -> dict[str, object]:
    """Build every retained evidence view from one sealed producer payload."""
    audit = payload.get("audit")
    input_audit = payload.get("input_audit")
    provenance = payload.get("provenance")
    if not isinstance(audit, Mapping) or not isinstance(input_audit, Mapping):
        raise PotentialResponseReportError("C evidence requires complete audit objects.")
    if not isinstance(provenance, Mapping):
        raise PotentialResponseReportError("C evidence requires provenance.")
    derivative_evidence: dict[str, object] = {}
    if "diagnostics" in payload:
        derivative_evidence["diagnostics"] = _c_json_tree(
            payload["diagnostics"], "payload.diagnostics"
        )
    raw_groups = payload.get("groups")
    if isinstance(raw_groups, list):
        derivative_evidence["groups"] = [
            _c_json_tree(group, f"payload.groups[{index}]")
            for index, group in enumerate(raw_groups)
            if isinstance(group, Mapping)
        ]
    validation = payload.get("validation")
    uncertainty_evidence = (
        {
            "status": "unavailable",
            "reason": "not_recorded",
        }
        if validation is None
        else _c_json_tree(validation, "payload.validation")
    )
    return {
        "audit": _c_json_tree(audit, "payload.audit"),
        "input_audit": _c_json_tree(input_audit, "payload.input_audit"),
        "failures": _c_json_tree(payload.get("failures", []), "payload.failures"),
        "exclusions": _c_json_tree(payload.get("exclusions", []), "payload.exclusions"),
        "code_hashes": _c_json_tree(payload.get("code_hashes", {}), "payload.code_hashes"),
        "provenance": _c_json_tree(provenance, "payload.provenance"),
        "ancillary_bindings": _c_json_tree(
            payload.get("ancillary_bindings", provenance.get("ancillary_bindings", [])),
            "payload.ancillary_bindings",
        ),
        "derivative_evidence": derivative_evidence,
        "uncertainty_evidence": uncertainty_evidence,
    }


def _c_evidence_projection(
    payload: Mapping[str, Any],
    result_ref: CReference,
) -> dict[str, object]:
    producer_payload = _c_evidence_payload(payload)
    mirrors = _c_evidence_mirrors(payload)
    declared_payload_sha = payload.get("payload_sha256")
    if declared_payload_sha is not None:
        _c_hash(declared_payload_sha, "payload.payload_sha256")
    return {
        "schema_version": _C_EVIDENCE_SCHEMA_VERSION,
        "kind": _C_REFERENCE_KIND,
        "level": _C_REFERENCE_LEVEL_EVIDENCE,
        "result_ref": {
            "schema_version": result_ref.schema_version,
            "sha256": result_ref.sha256,
        },
        "source_schema_version": payload.get("schema_version"),
        "producer_payload_sha256": canonical_sha256(producer_payload),
        "payload_sha256": declared_payload_sha,
        "producer_payload": producer_payload,
        **mirrors,
    }


def _c_validate_identity(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "metal",
        "compound",
        "cohort",
        "source_spot_id",
        "spot_label",
        "electrode_id",
        "batch_id",
        "sweep_id",
        "physical_spot",
        "status",
        "reason",
    }
    _c_exact(value, expected, location)
    for name in expected - {"physical_spot", "status", "reason"}:
        item = value[name]
        if item is not None:
            _c_str(item, f"{location}.{name}")
    physical = value["physical_spot"]
    if not isinstance(physical, Mapping):
        raise PotentialResponseReportError(f"{location}.physical_spot must be an object.")
    _c_exact(physical, {"id", "status", "reason"}, f"{location}.physical_spot")
    if physical["id"] is not None:
        _c_str(physical["id"], f"{location}.physical_spot.id")
    _c_str(physical["status"], f"{location}.physical_spot.status")
    if physical["status"] not in {"declared_metadata", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.physical_spot.status is unsupported.")
    if physical["reason"] is not None:
        _c_str(physical["reason"], f"{location}.physical_spot.reason")
    _c_str(value["status"], f"{location}.status")
    if value["status"] not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")


def _c_validate_observations(value: object, location: str) -> dict[str, Mapping[str, object]]:
    if not isinstance(value, list) or not value:
        raise PotentialResponseReportError(f"{location} must be a non-empty array.")
    expected = {
        "record_id",
        "raw_file_sha256",
        "raw_hash_status",
        "source_kind",
        "voltage",
        "voltage_kind",
        "timestamp",
        "acquisition_order",
        "array",
        "identity",
    }
    result: dict[str, Mapping[str, object]] = {}
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(f"{location}[{index}] must be an object.")
        _c_exact(item, expected, f"{location}[{index}]")
        record_id = _c_str(item["record_id"], f"{location}[{index}].record_id")
        if record_id in result:
            raise PotentialResponseReportError(f"{location} contains duplicate record IDs.")
        _c_hash(item["raw_file_sha256"], f"{location}[{index}].raw_file_sha256", nullable=True)
        _c_str(item["raw_hash_status"], f"{location}[{index}].raw_hash_status")
        _c_str(item["source_kind"], f"{location}[{index}].source_kind")
        _c_number(item["voltage"], f"{location}[{index}].voltage", nullable=True)
        if item["voltage_kind"] is not None:
            _c_str(item["voltage_kind"], f"{location}[{index}].voltage_kind")
        if item["timestamp"] is not None:
            _c_str(item["timestamp"], f"{location}[{index}].timestamp")
        if item["acquisition_order"] is not None:
            _c_int(item["acquisition_order"], f"{location}[{index}].acquisition_order", nonnegative=True)
        array = item["array"]
        if not isinstance(array, Mapping):
            raise PotentialResponseReportError(f"{location}[{index}].array must be an object.")
        _c_exact(
            array,
            {"shape", "dtype", "order", "native_indices", "array_sha256"},
            f"{location}[{index}].array",
        )
        if array["dtype"] != "float64" or array["order"] != "C":
            raise PotentialResponseReportError(f"{location}[{index}].array encoding is unsupported.")
        shape = _c_int_list(array["shape"], f"{location}[{index}].array.shape", nonnegative=True)
        if shape != [len(array["native_indices"])]:
            raise PotentialResponseReportError(f"{location}[{index}].array.shape is inconsistent.")
        indices = _c_int_list(
            array["native_indices"],
            f"{location}[{index}].array.native_indices",
            nonnegative=True,
        )
        if len(set(indices)) != len(indices):
            raise PotentialResponseReportError(f"{location}[{index}].array.native_indices must be unique.")
        _c_hash(array["array_sha256"], f"{location}[{index}].array.array_sha256")
        _c_validate_identity(item["identity"], f"{location}[{index}].identity")
        result[record_id] = item
    return result


def _c_validate_model_projection(
    value: object,
    location: str,
    source_ids: set[str],
    settings_models: tuple[str, ...],
) -> set[str]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "model_id",
        "status",
        "flags",
        "found_solution",
        "error",
        "parameters",
        "parameter_names",
        "vector",
        "covariance",
        "covariance_diagnostics",
        "parameter_map",
        "bounds",
        "scores",
        "noise",
        "optimizer",
        "background",
        "execution_status",
        "interpretation_scope",
        "identity_status",
        "information_criterion_scope",
        "profile_id",
        "n_points",
        "n_parameters",
        "records",
        "selection",
        "uncertainty",
        "width_freedom_comparison",
    }
    _c_exact(value, expected, location)
    model_id = _c_str(value["model_id"], f"{location}.model_id")
    if model_id not in settings_models:
        raise PotentialResponseReportError(f"{location}.model_id is not in settings.models.")
    status = _c_str(value["status"], f"{location}.status")
    if status not in {"converged", "qualified", "failed", "not_attempted"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    _c_string_list(value["flags"], f"{location}.flags")
    if value["found_solution"] is not None:
        _c_bool(value["found_solution"], f"{location}.found_solution")
    if value["error"] is not None:
        _c_str(value["error"], f"{location}.error")
    parameters = value["parameters"]
    if not isinstance(parameters, Mapping):
        raise PotentialResponseReportError(f"{location}.parameters must be an object.")
    for name, item in parameters.items():
        _c_str(name, f"{location}.parameters key")
        _c_number(item, f"{location}.parameters.{name}")
    _c_string_list(value["parameter_names"], f"{location}.parameter_names")
    if value["vector"] is not None:
        _c_array(value["vector"], f"{location}.vector", ndim=1)
    if value["covariance"] is not None:
        covariance = _c_array(value["covariance"], f"{location}.covariance", ndim=2)
        if isinstance(value["vector"], list) and isinstance(covariance, list):
            n = len(value["vector"])
            if len(covariance) != n or any(len(row) != n for row in covariance):
                raise PotentialResponseReportError(f"{location}.covariance shape disagrees with vector.")
    covariance_diagnostics = value["covariance_diagnostics"]
    _c_validate_covariance_diagnostics(
        covariance_diagnostics,
        f"{location}.covariance_diagnostics",
    )
    _c_json_tree(value["parameter_map"], f"{location}.parameter_map")
    if not isinstance(value["bounds"], Mapping):
        raise PotentialResponseReportError(f"{location}.bounds must be an object.")
    for name, bound in value["bounds"].items():
        _c_str(name, f"{location}.bounds key")
        _c_array(bound, f"{location}.bounds.{name}", ndim=1)
    _c_validate_scores(value["scores"], f"{location}.scores")
    _c_validate_noise(value["noise"], f"{location}.noise")
    _c_validate_optimizer(value["optimizer"], f"{location}.optimizer")
    background = value["background"]
    if not isinstance(background, Mapping):
        raise PotentialResponseReportError(f"{location}.background must be an object.")
    if set(background) == {"status", "reason"}:
        _c_str(background["status"], f"{location}.background.status")
        _c_str(background["reason"], f"{location}.background.reason")
    else:
        _c_exact(
            background,
            {"method", "curvature_penalty"},
            f"{location}.background",
        )
        _c_str(background["method"], f"{location}.background.method")
        _c_number(
            background["curvature_penalty"],
            f"{location}.background.curvature_penalty",
        )
    for name in ("execution_status", "interpretation_scope", "identity_status", "information_criterion_scope", "profile_id"):
        if value[name] is not None:
            _c_str(value[name], f"{location}.{name}")
    for name in ("n_points", "n_parameters"):
        if value[name] is not None:
            _c_int(value[name], f"{location}.{name}", nonnegative=True)
    if not isinstance(value["records"], list):
        raise PotentialResponseReportError(f"{location}.records must be an array.")
    record_ids: set[str] = set()
    for index, record in enumerate(value["records"]):
        _c_validate_record_projection(record, f"{location}.records[{index}]", source_ids, status)
        record_id = record["record_id"]
        if record_id in record_ids:
            raise PotentialResponseReportError(f"{location}.records has duplicate IDs.")
        record_ids.add(record_id)
    selection = value["selection"]
    if not isinstance(selection, Mapping):
        raise PotentialResponseReportError(f"{location}.selection must be an object.")
    _c_exact(selection, {"status", "reason"}, f"{location}.selection")
    _c_str(selection["status"], f"{location}.selection.status")
    if selection["reason"] is not None:
        _c_str(selection["reason"], f"{location}.selection.reason")
    uncertainty = value["uncertainty"]
    if not isinstance(uncertainty, Mapping):
        raise PotentialResponseReportError(f"{location}.uncertainty must be an object.")
    _c_exact(uncertainty, {"status", "reason"}, f"{location}.uncertainty")
    _c_str(uncertainty["status"], f"{location}.uncertainty.status")
    if uncertainty["reason"] is not None:
        _c_str(uncertainty["reason"], f"{location}.uncertainty.reason")
    covariance_available = value["covariance"] is not None
    covariance_status = covariance_diagnostics["status"]
    if status in {"failed", "not_attempted"} and (
        covariance_available or covariance_status == "available"
    ):
        raise PotentialResponseReportError(
            f"{location}.{status} model cannot carry scientific covariance."
        )
    if (
        uncertainty["status"] == "available"
        and (not covariance_available or covariance_status != "available")
    ):
        raise PotentialResponseReportError(
            f"{location}.uncertainty cannot be available without covariance diagnostics."
        )
    if (
        uncertainty["status"] == "unavailable"
        and (covariance_available and covariance_status == "available")
    ):
        raise PotentialResponseReportError(
            f"{location}.uncertainty is unavailable despite available covariance."
        )
    if value["width_freedom_comparison"] is not None:
        comparison = value["width_freedom_comparison"]
        if not isinstance(comparison, Mapping):
            raise PotentialResponseReportError(
                f"{location}.width_freedom_comparison must be an object."
            )
        _c_exact(
            comparison,
            {"reference_model", "matched", "unmatched_width_freedom"},
            f"{location}.width_freedom_comparison",
        )
        _c_str(
            comparison["reference_model"],
            f"{location}.width_freedom_comparison.reference_model",
        )
        _c_bool(comparison["matched"], f"{location}.width_freedom_comparison.matched")
        _c_str(
            comparison["unmatched_width_freedom"],
            f"{location}.width_freedom_comparison.unmatched_width_freedom",
        )
    return record_ids


def _c_validate_scores(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(value, {"values", "status", "reason"}, location)
    values = value["values"]
    statuses = value["status"]
    reasons = value["reason"]
    if not isinstance(values, Mapping) or not isinstance(statuses, Mapping) or not isinstance(reasons, Mapping):
        raise PotentialResponseReportError(f"{location} values/status/reason must be objects.")
    _c_exact(values, set(_C_SCORE_FIELDS), f"{location}.values")
    _c_exact(statuses, set(_C_SCORE_FIELDS), f"{location}.status")
    _c_exact(reasons, set(_C_SCORE_FIELDS), f"{location}.reason")
    for name in _C_SCORE_FIELDS:
        _c_number(values[name], f"{location}.values.{name}", nullable=True)
        _c_str(statuses[name], f"{location}.status.{name}")
        if statuses[name] not in {"available", "unavailable"}:
            raise PotentialResponseReportError(f"{location}.status.{name} is unsupported.")
        if reasons[name] is not None:
            _c_str(reasons[name], f"{location}.reason.{name}")
        if statuses[name] == "available" and values[name] is None:
            raise PotentialResponseReportError(f"{location}.{name} cannot be available with null value.")
        if statuses[name] == "unavailable" and values[name] is not None:
            raise PotentialResponseReportError(f"{location}.{name} cannot be unavailable with a value.")


def _c_validate_noise(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(
        value,
        {
            "status",
            "reason",
            "failure",
            "model",
            "rho",
            "sigma",
            "converged",
            "stationary_first_variance",
        },
        location,
    )
    _c_str(value["status"], f"{location}.status")
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")
    if value["failure"] is not None:
        _c_str(value["failure"], f"{location}.failure")
    if value["status"] != "failed" and value["failure"] is not None:
        raise PotentialResponseReportError(
            f"{location}.failure is only valid for failed noise state."
        )
    if value["model"] is not None:
        _c_str(value["model"], f"{location}.model")
    for name in ("rho", "sigma", "stationary_first_variance"):
        _c_number(value[name], f"{location}.{name}", nullable=True)
    if value["converged"] is not None:
        _c_bool(value["converged"], f"{location}.converged")


def _c_validate_covariance_diagnostics(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "status",
        "reason",
        "rank",
        "columns",
        "condition",
        "scope",
        "calibrated",
        "method",
        "noise_uncertainty_included",
        "fixed_parameter_indices",
    }
    _c_exact(value, expected, location)
    _c_str(value["status"], f"{location}.status")
    if value["status"] not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")
    for name in ("rank", "columns"):
        if value[name] is not None:
            _c_int(value[name], f"{location}.{name}", nonnegative=True)
    _c_number(value["condition"], f"{location}.condition", nullable=True)
    for name in ("scope", "method"):
        if value[name] is not None:
            _c_str(value[name], f"{location}.{name}")
    for name in ("calibrated", "noise_uncertainty_included"):
        if value[name] is not None:
            _c_bool(value[name], f"{location}.{name}")
    if value["fixed_parameter_indices"] is not None:
        _c_int_list(
            value["fixed_parameter_indices"],
            f"{location}.fixed_parameter_indices",
            nonnegative=True,
        )
    if value["status"] == "available":
        for name in (
            "rank",
            "condition",
            "scope",
            "calibrated",
            "method",
            "noise_uncertainty_included",
            "fixed_parameter_indices",
        ):
            if value[name] is None:
                raise PotentialResponseReportError(
                    f"{location}.available covariance diagnostics require {name}."
                )
        if value["reason"] is not None:
            raise PotentialResponseReportError(
                f"{location}.available covariance diagnostics cannot have reason."
            )
    else:
        if value["reason"] is None:
            raise PotentialResponseReportError(
                f"{location}.unavailable covariance diagnostics require reason."
            )
        if any(
            value[name] is not None
            for name in (
                "scope",
                "calibrated",
                "method",
                "noise_uncertainty_included",
                "fixed_parameter_indices",
            )
        ):
            raise PotentialResponseReportError(
                f"{location}.unavailable covariance diagnostics contain scientific fields."
            )


def _c_validate_optimizer(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(
        value,
        {
            "status",
            "reason",
            "converged",
            "starts_requested",
            "starts_evaluated",
            "final_noise_starts",
            "continuations",
            "total_nfev",
        },
        location,
    )
    _c_str(value["status"], f"{location}.status")
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")
    if value["converged"] is not None:
        _c_bool(value["converged"], f"{location}.converged")
    for name in (
        "starts_requested",
        "starts_evaluated",
        "final_noise_starts",
        "continuations",
        "total_nfev",
    ):
        if value[name] is not None:
            _c_int(value[name], f"{location}.{name}", nonnegative=True)


def _c_validate_record_projection(
    value: object,
    location: str,
    source_ids: set[str],
    model_status: str,
) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "record_id",
        "voltage",
        "timestamp",
        "status",
        "reason",
        "n_points",
        "array",
        "fitted_values",
    }
    _c_exact(value, expected, location)
    record_id = _c_str(value["record_id"], f"{location}.record_id")
    if record_id not in source_ids:
        raise PotentialResponseReportError(f"{location}.record_id is not an admitted source.")
    _c_number(value["voltage"], f"{location}.voltage")
    if value["timestamp"] is not None:
        _c_str(value["timestamp"], f"{location}.timestamp")
    _c_str(value["status"], f"{location}.status")
    if value["status"] != model_status:
        raise PotentialResponseReportError(
            f"{location}.status disagrees with enclosing model status."
        )
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")
    _c_int(value["n_points"], f"{location}.n_points", nonnegative=True)
    array = value["array"]
    if not isinstance(array, Mapping):
        raise PotentialResponseReportError(f"{location}.array must be an object.")
    _c_exact(
        array,
        {"shape", "dtype", "order", "native_indices", "array_sha256"},
        f"{location}.array",
    )
    if array["dtype"] != "float64" or array["order"] != "C":
        raise PotentialResponseReportError(f"{location}.array encoding is unsupported.")
    shape = _c_int_list(array["shape"], f"{location}.array.shape", nonnegative=True)
    indices = _c_int_list(
        array["native_indices"],
        f"{location}.array.native_indices",
        nonnegative=True,
    )
    if shape != [value["n_points"]] or len(indices) != value["n_points"]:
        raise PotentialResponseReportError(f"{location}.array shape is inconsistent.")
    _c_hash(array["array_sha256"], f"{location}.array.array_sha256")
    fitted = value["fitted_values"]
    if not isinstance(fitted, Mapping):
        raise PotentialResponseReportError(f"{location}.fitted_values must be an object.")
    expected_fitted = {
        name
        for name in ("centers_cm1", "fwhm_cm1", "areas", "eta", "asymmetry")
    } | {
        f"{name}_{suffix}"
        for name in ("centers_cm1", "fwhm_cm1", "areas", "eta", "asymmetry")
        for suffix in ("status", "reason")
    }
    _c_exact(fitted, expected_fitted, f"{location}.fitted_values")
    for name in ("centers_cm1", "fwhm_cm1", "areas", "eta", "asymmetry"):
        item = fitted[name]
        status = fitted[f"{name}_status"]
        reason = fitted[f"{name}_reason"]
        _c_str(status, f"{location}.fitted_values.{name}_status")
        if status not in {"available", "unavailable"}:
            raise PotentialResponseReportError(f"{location}.fitted_values.{name}_status is unsupported.")
        if item is not None:
            _c_array(item, f"{location}.fitted_values.{name}", ndim=1)
        if status == "available" and item is None:
            raise PotentialResponseReportError(f"{location}.fitted_values.{name} is unexpectedly null.")
        if status == "unavailable" and item is not None:
            raise PotentialResponseReportError(f"{location}.fitted_values.{name} must be null when unavailable.")
        if reason is not None:
            _c_str(reason, f"{location}.fitted_values.{name}_reason")


def _c_validate_group_projection(
    value: object,
    location: str,
    source_ids: set[str],
    settings_models: tuple[str, ...],
) -> set[str]:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    _c_exact(
        value,
        {"group_id", "status", "reason", "identity", "record_order", "reference", "models", "selection"},
        location,
    )
    _c_str(value["group_id"], f"{location}.group_id")
    _c_str(value["status"], f"{location}.status")
    if value["status"] not in {"complete", "partial", "failed"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    if value["reason"] is not None:
        _c_str(value["reason"], f"{location}.reason")
    _c_validate_identity(value["identity"], f"{location}.identity")
    order = value["record_order"]
    if not isinstance(order, list):
        raise PotentialResponseReportError(f"{location}.record_order must be an array.")
    seen_order: set[str] = set()
    for index, item in enumerate(order):
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(f"{location}.record_order[{index}] must be an object.")
        _c_exact(item, {"record_id", "voltage"}, f"{location}.record_order[{index}]")
        record_id = _c_str(item["record_id"], f"{location}.record_order[{index}].record_id")
        if record_id not in source_ids or record_id in seen_order:
            raise PotentialResponseReportError(f"{location}.record_order has an invalid or duplicate record.")
        seen_order.add(record_id)
        _c_number(item["voltage"], f"{location}.record_order[{index}].voltage", nullable=True)
    reference = value["reference"]
    if not isinstance(reference, Mapping):
        raise PotentialResponseReportError(f"{location}.reference must be an object.")
    _c_exact(
        reference,
        {
            "u0",
            "reference_voltage",
            "reference_voltage_scope",
            "reference_record_id",
            "reference_record_voltage",
        },
        f"{location}.reference",
    )
    for name in ("u0", "reference_voltage", "reference_record_voltage"):
        _c_number(reference[name], f"{location}.reference.{name}", nullable=True)
    _c_str(reference["reference_voltage_scope"], f"{location}.reference.reference_voltage_scope")
    if reference["reference_record_id"] is not None:
        _c_str(reference["reference_record_id"], f"{location}.reference.reference_record_id")
        if reference["reference_record_id"] not in source_ids:
            raise PotentialResponseReportError(
                f"{location}.reference.record_id is not an admitted source."
            )
        if reference["reference_record_id"] not in seen_order and seen_order:
            raise PotentialResponseReportError(f"{location}.reference.record_id is not in record_order.")
    models = value["models"]
    if not isinstance(models, list) or [item.get("model_id") for item in models if isinstance(item, Mapping)] != list(settings_models):
        raise PotentialResponseReportError(f"{location}.models must preserve settings model order.")
    record_ids: set[str] = set()
    for index, model in enumerate(models):
        record_ids.update(
            _c_validate_model_projection(
                model,
                f"{location}.models[{index}]",
                source_ids,
                settings_models,
            )
        )
    selection = value["selection"]
    if not isinstance(selection, Mapping):
        raise PotentialResponseReportError(f"{location}.selection must be an object.")
    _c_exact(selection, {"model_order", "status", "reason"}, f"{location}.selection")
    if selection["model_order"] != list(settings_models):
        raise PotentialResponseReportError(f"{location}.selection.model_order disagrees with settings.")
    _c_str(selection["status"], f"{location}.selection.status")
    if selection["reason"] is not None:
        _c_str(selection["reason"], f"{location}.selection.reason")
    return record_ids


def _c_validate_derived(
    value: object,
    location: str,
    *,
    settings: PotentialResponseSettings,
    source_ids: set[str],
    group_model_records: Mapping[tuple[str, str], set[str]],
) -> None:
    if not isinstance(value, list):
        raise PotentialResponseReportError(f"{location} must be an array.")
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise PotentialResponseReportError(f"{location}[{index}] must be an object.")
        required = {
            "group_id",
            "model_id",
            "status",
            "reason",
            "quantity_scope",
            "records",
            "components",
            "trajectories",
            "ratios",
            "registration",
            "counterfactuals",
            "timestamp_diagnostics",
            "reference_covariance_status",
        }
        _c_exact(item, required, f"{location}[{index}]")
        group_id = _c_str(item["group_id"], f"{location}[{index}].group_id")
        _c_str(item["model_id"], f"{location}[{index}].model_id")
        if item["model_id"] not in settings.models:
            raise PotentialResponseReportError(
                f"{location}[{index}].model_id is not in settings.models."
            )
        model_record_ids = group_model_records.get((group_id, item["model_id"]))
        if model_record_ids is None:
            raise PotentialResponseReportError(
                f"{location}[{index}] group/model link is not declared."
            )
        _c_str(item["status"], f"{location}[{index}].status")
        if item["reason"] is not None:
            _c_str(item["reason"], f"{location}[{index}].reason")
        if item["quantity_scope"] is not None:
            _c_str(item["quantity_scope"], f"{location}[{index}].quantity_scope")
        if item["reference_covariance_status"] is not None:
            _c_str(
                item["reference_covariance_status"],
                f"{location}[{index}].reference_covariance_status",
            )
        roles = tuple(canonical_role(band.role) for band in settings.bands)
        candidates = {
            canonical_role(band.role): band.candidate_id
            for band in settings.bands
        }
        records = item["records"]
        if not isinstance(records, list):
            raise PotentialResponseReportError(
                f"{location}[{index}].records must be an array."
            )
        record_ids = set()
        for record_index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise PotentialResponseReportError(
                    f"{location}[{index}].records[{record_index}] must be an object."
                )
            record_id = _c_str(
                record.get("record_id"),
                f"{location}[{index}].records[{record_index}].record_id",
            )
            if (
                record_id not in source_ids
                or record_id not in model_record_ids
                or record_id in record_ids
            ):
                raise PotentialResponseReportError(
                    f"{location}[{index}].records contains an invalid or duplicate record."
                )
            record_ids.add(record_id)
            _c_observable_record_projection(
                record,
                f"{location}[{index}].records[{record_index}]",
                roles=roles,
                candidates=candidates,
                source_ids=source_ids,
            )
        components = item["components"]
        if not isinstance(components, Mapping) or set(components) != set(roles):
            raise PotentialResponseReportError(
                f"{location}[{index}].components must match settings roles."
            )
        for role, series in components.items():
            if not isinstance(series, list):
                raise PotentialResponseReportError(
                    f"{location}[{index}].components.{role} must be an array."
                )
            for component_index, component in enumerate(series):
                _c_component_projection(
                    component,
                    f"{location}[{index}].components.{role}[{component_index}]",
                    role=role,
                    candidate_id=candidates[role],
                )
        _c_trajectory_projection(
            item["trajectories"],
            f"{location}[{index}].trajectories",
            roles=roles,
            source_ids=source_ids,
        )
        _c_ratios_projection(
            item["ratios"],
            f"{location}[{index}].ratios",
            roles=roles,
            source_ids=source_ids,
        )
        _c_registration_projection(
            item["registration"],
            f"{location}[{index}].registration",
            source_ids=source_ids,
        )
        _c_counterfactual_projection(
            item["counterfactuals"],
            f"{location}[{index}].counterfactuals",
            source_ids=source_ids,
        )
        timestamp = item["timestamp_diagnostics"]
        if not isinstance(timestamp, Mapping):
            raise PotentialResponseReportError(
                f"{location}[{index}].timestamp_diagnostics must be an object."
            )
        _c_timestamp_diagnostics_projection(
            timestamp,
            f"{location}[{index}].timestamp_diagnostics",
        )


def _c_validate_result_projection(value: object) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError("C result projection must be an object.")
    _c_exact(value, _C_RESULT_KEYS, "C result projection")
    if value["schema_version"] != _C_RESULT_SCHEMA_VERSION:
        raise PotentialResponseReportError("Unsupported C result reference schema.")
    if value["kind"] != _C_REFERENCE_KIND or value["level"] != _C_REFERENCE_LEVEL_RESULT:
        raise PotentialResponseReportError("C result reference kind/level is invalid.")
    if value["source_schema_version"] != POTENTIAL_RESPONSE_SCHEMA_VERSION:
        raise PotentialResponseReportError("C result source schema is invalid.")
    _c_hash(value["input_sha256"], "C result input_sha256")
    _c_hash(value["settings_sha256"], "C result settings_sha256")
    try:
        settings = PotentialResponseSettings.from_dict(value["settings"])
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError("C result settings are invalid.") from error
    if canonical_sha256(value["settings"]) != value["settings_sha256"]:
        raise PotentialResponseReportError("C result settings digest does not match settings.")
    try:
        effective_settings = PotentialResponseSettings.from_dict(value["effective_settings"])
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError("C result effective settings are invalid.") from error
    if (
        canonical_json_bytes(effective_settings.to_dict())
        != canonical_json_bytes(value["effective_settings"])
        or canonical_json_bytes(effective_settings.to_dict())
        != canonical_json_bytes(settings.to_dict())
    ):
        raise PotentialResponseReportError("C result effective settings are not canonical.")
    if not isinstance(value["scientific_code_hashes"], Mapping):
        raise PotentialResponseReportError("C result scientific_code_hashes must be an object.")
    for key, item in value["scientific_code_hashes"].items():
        _c_str(key, "C result scientific_code_hashes key")
        _c_hash(item, f"C result scientific_code_hashes.{key}")
    _c_str(value["status"], "C result status")
    if value["status"] not in {"complete", "partial", "fit_failed"}:
        raise PotentialResponseReportError("C result status is unsupported.")
    _c_str(value["execution_status"], "C result execution_status")
    if value["execution_status"] not in {"completed", "failed"}:
        raise PotentialResponseReportError("C result execution_status is unsupported.")
    _c_str(value["currentness"], "C result currentness")
    if value["currentness"] not in {"current", "stale", "unavailable"}:
        raise PotentialResponseReportError("C result currentness is unsupported.")
    _c_str(value["interpretation_scope"], "C result interpretation_scope")
    if value["interpretation_scope"] != "conditional":
        raise PotentialResponseReportError("C result interpretation_scope is unsupported.")
    _c_str(value["calibration_status"], "C result calibration_status")
    if value["calibration_status"] != "observed_profile_uncalibrated":
        raise PotentialResponseReportError("C result calibration_status is unsupported.")
    source_by_id = _c_validate_observations(value["observations"], "C result observations")
    groups = value["groups"]
    if not isinstance(groups, list) or not groups:
        raise PotentialResponseReportError("C result groups must be a non-empty array.")
    group_ids: set[str] = set()
    group_id_order: list[str] = []
    for index, group in enumerate(groups):
        group_id = group.get("group_id") if isinstance(group, Mapping) else None
        if group_id in group_ids:
            raise PotentialResponseReportError("C result group IDs must be unique.")
        if isinstance(group_id, str):
            group_ids.add(group_id)
            group_id_order.append(group_id)
        _c_validate_group_projection(
            group,
            f"C result groups[{index}]",
            set(source_by_id),
            settings.models,
        )
    group_model_records: dict[tuple[str, str], set[str]] = {}
    for group in groups:
        group_id = str(group["group_id"])
        for model in group["models"]:
            group_model_records[(group_id, str(model["model_id"]))] = {
                str(record["record_id"])
                for record in model["records"]
            }
    selection = value["selection"]
    if not isinstance(selection, Mapping):
        raise PotentialResponseReportError("C result selection must be an object.")
    _c_exact(
        selection,
        {"status", "reason", "model_order", "groups", "producer_selection"},
        "C result selection",
    )
    _c_str(selection["status"], "C result selection.status")
    if selection["status"] not in {"available", "unavailable"}:
        raise PotentialResponseReportError("C result selection.status is unsupported.")
    if selection["reason"] is not None:
        _c_str(selection["reason"], "C result selection.reason")
    if selection["model_order"] != list(settings.models):
        raise PotentialResponseReportError("C result selection.model_order disagrees with settings.")
    if selection["groups"] != group_id_order:
        raise PotentialResponseReportError("C result selection.groups disagrees with groups.")
    producer_selection = selection["producer_selection"]
    if not isinstance(producer_selection, Mapping):
        raise PotentialResponseReportError(
            "C result selection.producer_selection must be an object."
        )
    allowed_selection = {
        "status",
        "reason",
        "model_id",
        "selected_model",
        "selected",
        "scope",
        "criterion",
        "groups",
        "models",
        "flags",
    }
    unknown_selection = set(producer_selection) - allowed_selection
    if unknown_selection:
        raise PotentialResponseReportError(
            "C result selection.producer_selection contains unsupported fields."
        )
    for name in (
        "status",
        "reason",
        "model_id",
        "selected_model",
        "selected",
        "scope",
        "criterion",
    ):
        if producer_selection.get(name) is not None:
            _c_str(producer_selection[name], f"C result selection.producer_selection.{name}")
    for name in ("groups", "models", "flags"):
        if producer_selection.get(name) is not None:
            _c_string_list(
                producer_selection[name],
                f"C result selection.producer_selection.{name}",
            )
    for name in ("model_id", "selected_model"):
        if (
            producer_selection.get(name) is not None
            and producer_selection[name] not in settings.models
        ):
            raise PotentialResponseReportError(
                f"C result selection.producer_selection.{name} is not settings-bound."
            )
    _c_validate_derived(
        value["derived"],
        "C result derived",
        settings=settings,
        source_ids=set(source_by_id),
        group_model_records=group_model_records,
    )
    expected_derived_order = [
        (str(group["group_id"]), str(model["model_id"]))
        for group in groups
        for model in group["models"]
    ]
    actual_derived_order = [
        (str(item.get("group_id")), str(item.get("model_id")))
        for item in value["derived"]
        if isinstance(item, Mapping)
    ]
    if actual_derived_order != expected_derived_order:
        raise PotentialResponseReportError(
            "C result derived order does not match group/model order."
        )
    diagnostics = value["diagnostics"]
    _c_validate_diagnostics_projection(diagnostics, "C result diagnostics")
    uncertainty = value["uncertainty"]
    if not isinstance(uncertainty, Mapping):
        raise PotentialResponseReportError("C result uncertainty must be an object.")
    _c_exact(
        uncertainty,
        {"status", "reason", "spot_summary_uncertainty", "bootstrap"},
        "C result uncertainty",
    )
    _c_str(uncertainty["status"], "C result uncertainty.status")
    if uncertainty["status"] not in {"available", "unavailable"}:
        raise PotentialResponseReportError("C result uncertainty.status is unsupported.")
    if uncertainty["reason"] is not None:
        _c_str(uncertainty["reason"], "C result uncertainty.reason")
    if not isinstance(uncertainty["spot_summary_uncertainty"], list):
        raise PotentialResponseReportError("C result spot-summary uncertainty must be an array.")
    available_entries = 0
    for index, entry in enumerate(uncertainty["spot_summary_uncertainty"]):
        location = f"C result spot_summary_uncertainty[{index}]"
        if not isinstance(entry, Mapping):
            raise PotentialResponseReportError(f"{location} must be an object.")
        _c_exact(
            entry,
            {
                "identity",
                "status",
                "model_id",
                "quantity",
                "role",
                "voltage",
                "reference_voltage",
                "t_ci",
                "reml",
            },
            location,
        )
        identity = entry["identity"]
        if not isinstance(identity, Mapping):
            raise PotentialResponseReportError(f"{location}.identity must be an object.")
        for name, identity_value in identity.items():
            if name not in {
                "metal",
                "compound",
                "cohort",
                "electrode_id",
                "batch_id",
                "reference_voltage",
            }:
                raise PotentialResponseReportError(
                    f"{location}.identity contains unsupported fields."
                )
            if name == "reference_voltage":
                _c_number(identity_value, f"{location}.identity.{name}", nullable=True)
            else:
                _c_optional_text(identity_value, f"{location}.identity.{name}")
        status = _c_str(entry["status"], f"{location}.status")
        if status not in {"available", "partial", "unavailable"}:
            raise PotentialResponseReportError(f"{location}.status is unsupported.")
        for name in ("model_id", "quantity", "role"):
            _c_optional_text(entry[name], f"{location}.{name}")
        _c_number(entry["voltage"], f"{location}.voltage", nullable=True)
        _c_number(
            entry["reference_voltage"],
            f"{location}.reference_voltage",
            nullable=True,
        )
        if entry["t_ci"] is not None:
            _c_t_ci_projection(entry["t_ci"], f"{location}.t_ci")
            if entry["t_ci"]["status"] == "available":
                available_entries += 1
        if entry["reml"] is not None:
            _c_reml_projection(entry["reml"], f"{location}.reml")
            if entry["reml"]["status"] == "available":
                available_entries += 1
        if entry["status"] == "unavailable" and (
            entry["t_ci"] is not None
            and entry["t_ci"]["status"] == "available"
            or entry["reml"] is not None
            and entry["reml"]["status"] == "available"
        ):
            raise PotentialResponseReportError(
                f"{location}.status disagrees with available uncertainty."
            )
    if uncertainty["status"] == "available" and available_entries == 0:
        raise PotentialResponseReportError(
            "C result uncertainty.status available without available summary uncertainty."
        )
    if uncertainty["status"] == "unavailable" and available_entries:
        raise PotentialResponseReportError(
            "C result uncertainty.status unavailable with available summary uncertainty."
        )
    bootstrap = uncertainty["bootstrap"]
    if not isinstance(bootstrap, Mapping):
        raise PotentialResponseReportError("C result bootstrap uncertainty must be an object.")
    _c_exact(bootstrap, {"status", "reason"}, "C result uncertainty.bootstrap")
    _c_str(bootstrap["status"], "C result uncertainty.bootstrap.status")
    if bootstrap["status"] != "unavailable":
        raise PotentialResponseReportError("Unsupported C bootstrap uncertainty projection.")
    _c_str(bootstrap["reason"], "C result uncertainty.bootstrap.reason")
    expected_uncertainty = _c_uncertainty_projection({}, diagnostics)
    if canonical_json_bytes(uncertainty) != canonical_json_bytes(expected_uncertainty):
        raise PotentialResponseReportError(
            "C result uncertainty disagrees with diagnostic summaries."
        )


def _c_validate_diagnostics_projection(value: object, location: str) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError(f"{location} must be an object.")
    expected = {
        "status",
        "reason",
        "scope",
        "voltage_scope",
        "ratio_comparison_policy",
        "spot_summaries",
        "reference_covariance_status",
        "causal_status",
    }
    _c_exact(value, expected, location)
    _c_str(value["status"], f"{location}.status")
    if value["status"] not in {"available", "unavailable"}:
        raise PotentialResponseReportError(f"{location}.status is unsupported.")
    _c_optional_text(value["reason"], f"{location}.reason")
    _c_optional_text(value["scope"], f"{location}.scope")
    _c_voltage_scope_projection(value["voltage_scope"], f"{location}.voltage_scope")
    _c_optional_text(
        value["ratio_comparison_policy"],
        f"{location}.ratio_comparison_policy",
    )
    _c_optional_text(
        value["reference_covariance_status"],
        f"{location}.reference_covariance_status",
    )
    _c_optional_text(value["causal_status"], f"{location}.causal_status")
    if not isinstance(value["spot_summaries"], list):
        raise PotentialResponseReportError(f"{location}.spot_summaries must be an array.")
    for index, summary in enumerate(value["spot_summaries"]):
        _c_summary_projection(summary, f"{location}.spot_summaries[{index}]")


def _c_validate_evidence_projection(
    value: object,
    *,
    result_ref: CReference | None = None,
) -> None:
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError("C evidence projection must be an object.")
    _c_exact(value, _C_EVIDENCE_KEYS, "C evidence projection")
    if value["schema_version"] != _C_EVIDENCE_SCHEMA_VERSION:
        raise PotentialResponseReportError("Unsupported C evidence reference schema.")
    if value["kind"] != _C_REFERENCE_KIND or value["level"] != _C_REFERENCE_LEVEL_EVIDENCE:
        raise PotentialResponseReportError("C evidence reference kind/level is invalid.")
    link = value["result_ref"]
    if not isinstance(link, Mapping):
        raise PotentialResponseReportError("C evidence result_ref must be an object.")
    _c_exact(link, {"schema_version", "sha256"}, "C evidence result_ref")
    if link["schema_version"] != _C_RESULT_SCHEMA_VERSION:
        raise PotentialResponseReportError("C evidence result_ref schema is invalid.")
    _c_hash(link["sha256"], "C evidence result_ref.sha256")
    if result_ref is not None and link["sha256"] != result_ref.sha256:
        raise PotentialResponseReportError("C evidence/result references disagree.")
    if value["source_schema_version"] != POTENTIAL_RESPONSE_SCHEMA_VERSION:
        raise PotentialResponseReportError("C evidence source schema is invalid.")
    _c_hash(value["producer_payload_sha256"], "C evidence producer_payload_sha256")
    _c_hash(value["payload_sha256"], "C evidence payload_sha256", nullable=True)
    producer_payload = value["producer_payload"]
    if not isinstance(producer_payload, Mapping):
        raise PotentialResponseReportError("C evidence producer_payload must be an object.")
    if canonical_sha256(producer_payload) != value["producer_payload_sha256"]:
        raise PotentialResponseReportError("C evidence producer payload digest mismatch.")
    try:
        _validated_payload(producer_payload)
    except (PotentialResponseReportError, ValueError, TypeError, KeyError, OverflowError) as error:
        raise PotentialResponseReportError("C evidence producer payload is invalid.") from error
    expected_mirrors = _c_evidence_mirrors(producer_payload)
    for name, expected in expected_mirrors.items():
        actual = value[name]
        if (
            canonical_json_bytes(expected)
            != canonical_json_bytes(actual)
        ):
            raise PotentialResponseReportError(
                f"C evidence {name} does not match producer_payload."
            )
    if not isinstance(value["code_hashes"], Mapping):
        raise PotentialResponseReportError("C evidence code_hashes must be an object.")
    for key, item in value["code_hashes"].items():
        _c_str(key, "C evidence code_hashes key")
        _c_hash(item, f"C evidence code_hashes.{key}")


def _c_validate_reference_projection(schema: str, value: Mapping[str, Any]) -> None:
    if schema == _C_RESULT_SCHEMA_VERSION:
        _c_validate_result_projection(value)
    elif schema == _C_EVIDENCE_SCHEMA_VERSION:
        _c_validate_evidence_projection(value)
    else:
        raise PotentialResponseReportError(f"Unsupported reviewed reference schema: {schema!r}.")


def validate_c_result_reference(value: object) -> CReference:
    """Validate a portable C result reference and recompute its digest."""
    if isinstance(value, CReference):
        if value.schema_version != _C_RESULT_SCHEMA_VERSION:
            raise PotentialResponseReportError("Expected a reviewed C result reference.")
        _c_validate_result_projection(_c_plain(value.projection))
        expected = _c_digest(_C_HASH_DOMAIN_RESULT, value.projection)
        if expected != value.sha256:
            raise PotentialResponseReportError("C result reference digest mismatch.")
        return value
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError("C result reference must be an object.")
    _c_exact(value, _C_REFERENCE_KEYS, "C result reference")
    if value["schema_version"] != _C_RESULT_SCHEMA_VERSION:
        raise PotentialResponseReportError("Expected a reviewed C result reference.")
    return CReference(
        _C_RESULT_SCHEMA_VERSION,
        _c_hash(value["sha256"], "C result reference.sha256") or "",
        value["projection"],
    )


def validate_c_evidence_reference(
    value: object,
    *,
    result_ref: CReference | None = None,
) -> CReference:
    """Validate a portable C evidence reference and its producer-payload seal."""
    if isinstance(value, CReference):
        if value.schema_version != _C_EVIDENCE_SCHEMA_VERSION:
            raise PotentialResponseReportError("Expected a reviewed C evidence reference.")
        _c_validate_evidence_projection(_c_plain(value.projection), result_ref=result_ref)
        expected = _c_digest(_C_HASH_DOMAIN_EVIDENCE, value.projection)
        if expected != value.sha256:
            raise PotentialResponseReportError("C evidence reference digest mismatch.")
        return value
    if not isinstance(value, Mapping):
        raise PotentialResponseReportError("C evidence reference must be an object.")
    _c_exact(value, _C_REFERENCE_KEYS, "C evidence reference")
    if value["schema_version"] != _C_EVIDENCE_SCHEMA_VERSION:
        raise PotentialResponseReportError("Expected a reviewed C evidence reference.")
    reference = CReference(
        _C_EVIDENCE_SCHEMA_VERSION,
        _c_hash(value["sha256"], "C evidence reference.sha256") or "",
        value["projection"],
    )
    _c_validate_evidence_projection(
        _c_plain(reference.projection),
        result_ref=result_ref,
    )
    return reference


def build_c_references(result: "PotentialResponseResult") -> CReferenceBundle:
    """Build immutable C result/evidence references without scientific work."""
    if not isinstance(result, PotentialResponseResult):
        raise TypeError("build_c_references requires PotentialResponseResult.")
    payload = result.to_payload()
    validated = _validated_payload(payload)
    result_projection = _c_result_projection(validated)
    result_ref = CReference(
        _C_RESULT_SCHEMA_VERSION,
        _c_digest(_C_HASH_DOMAIN_RESULT, result_projection),
        result_projection,
    )
    evidence_projection = _c_evidence_projection(validated, result_ref)
    evidence_ref = CReference(
        _C_EVIDENCE_SCHEMA_VERSION,
        _c_digest(_C_HASH_DOMAIN_EVIDENCE, evidence_projection),
        evidence_projection,
    )
    return CReferenceBundle(result_ref, evidence_ref)


_C_PACKAGE_SCHEMA_V1 = "sers-reviewed-potential-response-package/v1"
_C_PACKAGE_SCHEMA_V2 = "sers-reviewed-potential-response-package/v2"
_C_PACKAGE_KEYS = frozenset({
    "schema_version",
    "references",
    "prepared",
    "data",
    "receipt",
    "assets",
})
_C_PACKAGE_REFERENCE_KEYS = frozenset({"result", "evidence"})
_C_PACKAGE_PREPARED_KEYS = frozenset({
    "selection",
    "spec",
    "result_sha256",
    "evidence_sha256",
    "assets",
    "prepared_sha256",
})
_C_PACKAGE_SPEC_KEYS = frozenset({
    "page",
    "layout_revision",
    "renderer_policy",
    "renderer_environment",
    "style_policy",
    "matplotlib_version",
    "renderer_version",
    "font_size_pt",
    "minimum_font_size_pt",
    "line_width_pt",
})
_C_PACKAGE_PAGE_KEYS = frozenset({
    "width_mm",
    "height_mm",
    "formats",
    "dpi",
    "nominal_dpi",
    "pixel_size",
    "pixel_width",
    "pixel_height",
    "rounding_policy",
    "pixel_rounding_policy",
    "density_policy",
    "png_density_policy",
    "png_density_ppm",
    "density_ppm",
    "layout_tolerance_mm",
})
_C_PACKAGE_PREPARED_ASSET_KEYS = frozenset({"format", "sha256", "byte_length"})
_C_PACKAGE_ASSET_KEYS = frozenset({"path", "sha256", "byte_length"})
_C_PACKAGE_RECEIPT_KEYS = frozenset({
    "schema_version",
    "domain",
    "result_sha256",
    "evidence_sha256",
    "result_review_sha256",
    "prepared_sha256",
    "data_sha256",
    "destination",
    "reviewer",
    "reviewed_at",
})
_C_PACKAGE_DATA_NAME = "plotted-data.csv"
_C_PACKAGE_FORMATS = frozenset({"pdf", "png", "svg"})
_C_PACKAGE_SUMMARY_NAME = "summary_ko.csv"
_C_PACKAGE_ASSET_NAMES_V1 = frozenset(
    {f"figure.{name}" for name in _C_PACKAGE_FORMATS} | {_C_PACKAGE_DATA_NAME}
)
_C_PACKAGE_ASSET_NAMES_V2 = _C_PACKAGE_ASSET_NAMES_V1 | {_C_PACKAGE_SUMMARY_NAME}
# Data-descriptor versions accepted inside a v1 package: {version: (keys, columns)}.
# The columns are literal so a later writer column change cannot redefine v1.
_C_PACKAGE_DATA_DESCRIPTORS: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "sers-reviewed-potential-response-data/v1": (
        frozenset({
            "schema_version",
            "columns",
            "row_count",
            "byte_length",
            "sha256",
            "result_sha256",
            "evidence_sha256",
            "prepared_sha256",
            "selection",
        }),
        (
            "source_id",
            "spot_id",
            "group_id",
            "model_id",
            "observable",
            "unit",
            "status",
            "reason",
            "uncertainty_method",
            "uncertainty_kind",
            "uncertainty_scope",
            "confidence_level",
            "scale_factor",
            "uncertainty_value",
            "lower",
            "upper",
            "observable_value",
            "axis_x_cm1",
            "voltage_V",
            "role_id",
            "candidate_id",
            "ratio_numerator",
            "ratio_denominator",
            "feature",
            "binding_kind",
            "scope_binding",
        ),
    ),
    "sers-reviewed-potential-response-data/v2": (
        frozenset({
            "schema_version",
            "columns",
            "row_count",
            "byte_length",
            "sha256",
            "result_sha256",
            "evidence_sha256",
            "prepared_sha256",
            "selection",
        }),
        (
            "source_id",
            "spot_id",
            "group_id",
            "model_id",
            "observable",
            "unit",
            "status",
            "reason",
            "uncertainty_method",
            "uncertainty_kind",
            "uncertainty_scope",
            "confidence_level",
            "scale_factor",
            "uncertainty_value",
            "lower",
            "upper",
            "uncertainty_status",
            "uncertainty_reason",
            "observable_value",
            "axis_x_cm1",
            "voltage_V",
            "role_id",
            "candidate_id",
            "ratio_numerator",
            "ratio_denominator",
            "feature",
            "binding_kind",
            "scope_binding",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class ReviewedPotentialPackageView:
    """Validated read-only view of one published reviewed C package.

    The view grants no current reuse authority: ``recorded_destination`` is
    the path recorded at approval time.  Unlike A, the C ``prepared_sha256``
    covers only manifest-resident metadata, so the reader recomputes it and
    ``prepared_sha256_recomputed`` is always True.
    """

    schema_version: str
    domain: str
    manifest_sha256: str
    references: ReviewedPackageReferences[CReference]
    selection: PotentialFigureSelection
    matplotlib_version: str
    receipt: Mapping[str, object]
    assets: Mapping[str, ReviewedPackageAsset]
    recorded_destination: str
    prepared_sha256: str
    data_sha256: str
    row_count: int
    prepared_sha256_recomputed: bool = True


def _c_package_selection(value: object) -> PotentialFigureSelection:
    try:
        selection = PotentialFigureSelection.from_dict(value)
    except (TypeError, ValueError) as error:
        raise PotentialResponseReportError(
            f"Reviewed package prepared.selection is invalid: {error}"
        ) from error
    if not canonical_equal(selection.to_dict(), value):
        raise PotentialResponseReportError(
            "Reviewed package prepared.selection is not in its closed form."
        )
    return selection


def _c_package_spec(value: object, selection: PotentialFigureSelection) -> tuple[str, ...]:
    """Check the recorded reviewed spec without constructing PotentialFigureSpec.

    PotentialFigureSpec pins the installed Matplotlib version, which a
    historical reader must report rather than require.
    """
    error = PotentialResponseReportError
    spec = require_closed(value, _C_PACKAGE_SPEC_KEYS, "prepared.spec", error=error)
    page = require_closed(spec["page"], _C_PACKAGE_PAGE_KEYS, "prepared.spec.page", error=error)
    width_mm = require_number(page["width_mm"], "prepared.spec.page.width_mm", error=error)
    height_mm = require_number(page["height_mm"], "prepared.spec.page.height_mm", error=error)
    formats = require_list(page["formats"], "prepared.spec.page.formats", error=error)
    if any(type(item) is not str for item in formats):
        raise error("Reviewed package prepared.spec.page.formats must contain text.")
    dpi = require_int(page["dpi"], "prepared.spec.page.dpi", error=error, minimum=1)
    tolerance = require_number(
        page["layout_tolerance_mm"], "prepared.spec.page.layout_tolerance_mm", error=error,
    )
    try:
        fixed = FixedPageSpec(width_mm, height_mm, dpi, tuple(formats))
    except (TypeError, ValueError) as exc:
        raise error(f"Reviewed package prepared.spec.page is not a fixed page: {exc}") from exc
    expected_page = {
        "width_mm": fixed.width_mm,
        "height_mm": fixed.height_mm,
        "formats": list(fixed.formats),
        "dpi": fixed.dpi,
        "nominal_dpi": fixed.dpi,
        "pixel_size": list(fixed.pixel_size),
        "pixel_width": fixed.pixel_width,
        "pixel_height": fixed.pixel_height,
        "rounding_policy": "half_up",
        "pixel_rounding_policy": "half_up",
        "density_policy": "upward_pixels_per_metre",
        "png_density_policy": "upward_pixels_per_metre",
        "png_density_ppm": fixed.png_density_ppm,
        "density_ppm": fixed.png_density_ppm,
        "layout_tolerance_mm": page["layout_tolerance_mm"],
    }
    if not canonical_equal(expected_page, page):
        raise error("Reviewed package prepared.spec.page disagrees with its fixed-page geometry.")
    if (
        fixed.dpi != _REVIEWED_NOMINAL_DPI
        or fixed.png_density_ppm != _REVIEWED_PNG_DENSITY_PPM
        or not {"pdf", "png"} <= set(fixed.formats)
        or width_mm < _REVIEWED_MIN_PAGE_WIDTH_MM
        or height_mm < _REVIEWED_MIN_PAGE_HEIGHT_MM
        or tolerance <= 0
    ):
        raise error("Reviewed package prepared.spec.page violates the reviewed page policy.")
    policy = _REVIEWED_FAMILY_POLICIES[selection.figure_id]
    for name, expected in policy.items():
        require_literal(spec[name], expected, f"prepared.spec.{name}", error=error)
    version = require_text(spec["matplotlib_version"], "prepared.spec.matplotlib_version", error=error)
    if spec["renderer_version"] != version:
        raise error("Reviewed package prepared.spec.renderer_version differs from matplotlib_version.")
    font = require_number(spec["font_size_pt"], "prepared.spec.font_size_pt", error=error)
    minimum = require_number(
        spec["minimum_font_size_pt"], "prepared.spec.minimum_font_size_pt", error=error,
    )
    line = require_number(spec["line_width_pt"], "prepared.spec.line_width_pt", error=error)
    if (
        minimum < _REVIEWED_MIN_FONT_SIZE_PT
        or font < minimum
        or line < _REVIEWED_MIN_LINE_WIDTH_PT
    ):
        raise error("Reviewed package prepared.spec violates the reviewed type and line policy.")
    return fixed.formats


def _c_package_prepared_assets(value: object) -> dict[str, tuple[str, int]]:
    error = PotentialResponseReportError
    rows = require_list(value, "prepared.assets", error=error)
    assets: dict[str, tuple[str, int]] = {}
    for index, entry in enumerate(rows):
        where = f"prepared.assets[{index}]"
        row = require_closed(entry, _C_PACKAGE_PREPARED_ASSET_KEYS, where, error=error)
        name = row["format"]
        if type(name) is not str or name not in _C_PACKAGE_FORMATS:
            raise error(f"Reviewed package {where}.format is unsupported.")
        if name in assets:
            raise error(f"Reviewed package prepared.assets lists {name} more than once.")
        assets[name] = (
            require_sha256(row["sha256"], f"{where}.sha256", error=error),
            require_int(row["byte_length"], f"{where}.byte_length", error=error),
        )
    return assets


def _c_package_data(value: object) -> dict[str, object]:
    error = PotentialResponseReportError
    version = value.get("schema_version") if type(value) is dict else None
    if type(version) is not str or version not in _C_PACKAGE_DATA_DESCRIPTORS:
        raise error(f"Unsupported reviewed C data descriptor schema_version: {version!r}.")
    keys, columns = _C_PACKAGE_DATA_DESCRIPTORS[version]
    data = require_closed(value, keys, "data", error=error)
    if not canonical_equal(data["columns"], list(columns)):
        raise error("Reviewed package data.columns differ from the descriptor version.")
    require_int(data["row_count"], "data.row_count", error=error)
    require_int(data["byte_length"], "data.byte_length", error=error)
    for name in ("sha256", "result_sha256", "evidence_sha256", "prepared_sha256"):
        require_sha256(data[name], f"data.{name}", error=error)
    return data


def _c_package_receipt(value: object) -> dict[str, object]:
    error = PotentialResponseReportError
    receipt = require_closed(value, _C_PACKAGE_RECEIPT_KEYS, "receipt", error=error)
    require_literal(
        receipt["schema_version"],
        "sers-reviewed-figure-approval/v1",
        "receipt.schema_version",
        error=error,
    )
    for name in (
        "result_sha256",
        "evidence_sha256",
        "result_review_sha256",
        "prepared_sha256",
        "data_sha256",
    ):
        require_sha256(receipt[name], f"receipt.{name}", error=error)
    require_text(receipt["destination"], "receipt.destination", error=error)
    # Same rule as the C writer: null or non-blank text.
    for name in ("reviewer", "reviewed_at"):
        item = receipt[name]
        if item is not None and (type(item) is not str or not item.strip()):
            raise error(f"Reviewed package receipt.{name} must be non-blank text or null.")
    return receipt


def _c_package_references(value: object) -> ReviewedPackageReferences[CReference]:
    error = PotentialResponseReportError
    references = require_closed(value, _C_PACKAGE_REFERENCE_KEYS, "references", error=error)
    try:
        result = validate_c_result_reference(references["result"])
    except (TypeError, ValueError) as exc:
        raise error(f"Reviewed package references.result is invalid: {exc}") from exc
    try:
        evidence = validate_c_evidence_reference(references["evidence"], result_ref=result)
    except (TypeError, ValueError) as exc:
        raise error(f"Reviewed package references.evidence is invalid: {exc}") from exc
    try:
        # The bundle also requires the evidence producer payload to project
        # to exactly the embedded scientific result.
        bundle = CReferenceBundle(result, evidence)
    except (TypeError, ValueError) as exc:
        raise error(f"Reviewed package references do not link: {exc}") from exc
    return ReviewedPackageReferences(bundle.result_ref, bundle.evidence_ref)


def _c_package_require_equal(values: Sequence[tuple[str, object]], subject: str) -> None:
    reference_location, reference_value = values[0]
    for location, value in values[1:]:
        if value != reference_value:
            raise PotentialResponseReportError(
                f"Reviewed package {location} does not match {reference_location} ({subject})."
            )


def load_reviewed_potential_response_package(
    path: str | Path,
) -> ReviewedPotentialPackageView:
    """Read and validate one published reviewed C package directory source-free.

    ``path`` is the package root directory (the parent of the manifest path
    returned by ``save_reviewed_potential_response_package``).  Only the
    manifest and its listed assets are read; no raw source, renderer, or
    fitter is touched and nothing is written.  Any violation raises
    ``PotentialResponseReportError`` and no partial view is returned.  This
    reader never falls back to ``load_potential_response_report``.
    """
    error = PotentialResponseReportError
    root = require_package_root(path, error=error)
    raw = read_package_file(root, MANIFEST_FILENAME, error=error)
    manifest = decode_manifest(raw, error=error)
    schema = manifest.get("schema_version")
    if type(schema) is not str or schema not in (_C_PACKAGE_SCHEMA_V1, _C_PACKAGE_SCHEMA_V2):
        raise error(f"Unsupported reviewed C package schema_version: {schema!r}.")
    # C packages carry their domain only inside the receipt.
    receipt_value = manifest.get("receipt")
    domain = receipt_value.get("domain") if type(receipt_value) is dict else None
    if domain != "C":
        raise error(f"Reviewed C package receipt.domain must be 'C': {domain!r}.")
    require_closed(manifest, _C_PACKAGE_KEYS, "manifest", error=error)
    prepared = require_closed(
        manifest["prepared"], _C_PACKAGE_PREPARED_KEYS, "prepared", error=error,
    )
    selection = _c_package_selection(prepared["selection"])
    formats = _c_package_spec(prepared["spec"], selection)
    for name in ("result_sha256", "evidence_sha256", "prepared_sha256"):
        require_sha256(prepared[name], f"prepared.{name}", error=error)
    figures = _c_package_prepared_assets(prepared["assets"])
    data = _c_package_data(manifest["data"])
    receipt = _c_package_receipt(receipt_value)
    assets = asset_descriptors(
        manifest["assets"],
        _C_PACKAGE_ASSET_KEYS,
        _C_PACKAGE_ASSET_NAMES_V1 if schema == _C_PACKAGE_SCHEMA_V1 else _C_PACKAGE_ASSET_NAMES_V2,
        "assets",
        error=error,
    )
    require_canonical(manifest, raw, error=error)
    references = _c_package_references(manifest["references"])

    _c_package_require_equal((
        ("references.result.sha256", references.result.sha256),
        ("prepared.result_sha256", prepared["result_sha256"]),
        ("data.result_sha256", data["result_sha256"]),
        ("receipt.result_sha256", receipt["result_sha256"]),
    ), "result binding")
    _c_package_require_equal((
        ("references.evidence.sha256", references.evidence.sha256),
        ("prepared.evidence_sha256", prepared["evidence_sha256"]),
        ("data.evidence_sha256", data["evidence_sha256"]),
        ("receipt.evidence_sha256", receipt["evidence_sha256"]),
    ), "evidence binding")
    _c_package_require_equal((
        ("prepared.prepared_sha256", prepared["prepared_sha256"]),
        ("data.prepared_sha256", data["prepared_sha256"]),
        ("receipt.prepared_sha256", receipt["prepared_sha256"]),
    ), "prepared binding")
    _c_package_require_equal((
        ("data.sha256", data["sha256"]),
        ("receipt.data_sha256", receipt["data_sha256"]),
    ), "data binding")
    if not canonical_equal(data["selection"], prepared["selection"]):
        raise error("Reviewed package data.selection differs from prepared.selection.")
    # The C seal covers only manifest-resident metadata, so it is recomputable.
    sealed = {name: item for name, item in prepared.items() if name != "prepared_sha256"}
    if canonical_sha256(sealed) != prepared["prepared_sha256"]:
        raise error("Reviewed package prepared.prepared_sha256 does not match its metadata.")
    if len(figures) != len(formats) or set(figures) != set(formats):
        raise error("Reviewed package prepared.assets formats differ from prepared.spec.page.formats.")
    expected_names = {f"figure.{name}" for name in figures} | {_C_PACKAGE_DATA_NAME}
    if schema == _C_PACKAGE_SCHEMA_V2:
        expected_names.add(_C_PACKAGE_SUMMARY_NAME)
    if set(assets) != expected_names:
        raise error(
            "Reviewed package assets do not list exactly the prepared figures and "
            f"{_C_PACKAGE_DATA_NAME}."
        )
    for name, (digest, byte_length) in figures.items():
        listed = assets[f"figure.{name}"]
        if (listed.sha256, listed.byte_length) != (digest, byte_length):
            raise error(f"Reviewed package figure.{name} differs from prepared.assets.")
    listed = assets[_C_PACKAGE_DATA_NAME]
    if (listed.sha256, listed.byte_length) != (data["sha256"], data["byte_length"]):
        raise error(f"Reviewed package {_C_PACKAGE_DATA_NAME} differs from data.")
    verify_inventory(root, assets, error=error)
    if schema == _C_PACKAGE_SCHEMA_V2:
        summary = read_package_file(root, _C_PACKAGE_SUMMARY_NAME, error=error)
        expected_header = b"\xef\xbb\xbf" + ",".join(_C_SUMMARY_COLUMNS).encode("utf-8") + b"\r\n"
        if not summary.startswith(expected_header):
            raise error("Reviewed package summary_ko.csv requires the UTF-8 BOM and header.")
    verify_csv_header(
        root, _C_PACKAGE_DATA_NAME, data["columns"], data["sha256"], error=error,
    )
    return ReviewedPotentialPackageView(
        schema_version=schema,
        domain="C",
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        references=references,
        selection=selection,
        matplotlib_version=prepared["spec"]["matplotlib_version"],
        receipt=MappingProxyType(dict(receipt)),
        assets=MappingProxyType(dict(assets)),
        recorded_destination=receipt["destination"],
        prepared_sha256=prepared["prepared_sha256"],
        data_sha256=data["sha256"],
        row_count=data["row_count"],
    )


__all__ = [
    "MANIFEST_FILENAME",
    "PAYLOAD_FILENAME",
    "POTENTIAL_RESPONSE_REPORT_TYPE",
    "POTENTIAL_RESPONSE_SCHEMA_VERSION",
    "REPORT_SCHEMA_VERSION",
    "REPORT_TYPE",
    "PotentialResponseReportError",
    "CReference",
    "CReferenceBundle",
    "PotentialFigureSelection",
    "PotentialFigureSpec",
    "PreparedFigureAsset",
    "PreparedPotentialFigure",
    "PreparedPotentialFigureData",
    "ReviewedPotentialPackageView",
    "build_c_references",
    "validate_c_result_reference",
    "validate_c_evidence_reference",
    "prepare_potential_response_figure",
    "prepare_potential_response_figure_data",
    "build_potential_response_figures",
    "load_potential_response_report",
    "load_reviewed_potential_response_package",
    "save_potential_response_report",
]
