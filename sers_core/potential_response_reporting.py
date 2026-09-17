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
import ctypes
from datetime import datetime, timezone
import errno
import hashlib
import html
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .plotting import MATPLOTLIB_LOCK
from .potential_response_plotting import (
    _iter_nested,
    _numeric_leaves,
    _number,
    _values,
    build_potential_response_figures,
)
from .potential_response_types import PotentialResponseSettings
from .types import canonical_sha256

if TYPE_CHECKING:
    from .potential_response_types import PotentialResponseResult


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
        settings = PotentialResponseSettings.from_dict(settings_payload)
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


def _atomic_rename_noreplace(stage: Path, output: Path) -> None:
    """Atomically rename a directory while refusing an existing destination."""
    stage_name = os.fsencode(os.fspath(stage))
    output_name = os.fsencode(os.fspath(output))
    if os.name == "nt":
        # Windows os.rename refuses to replace an existing destination.
        os.rename(stage, output)
        return
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            renameat2 = getattr(libc, "renameat2", None)
        except OSError as error:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            ) from error
        if renameat2 is None:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            )
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, stage_name, -100, output_name, 1)
    elif sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            renamex_np = getattr(libc, "renamex_np", None)
        except OSError as error:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            ) from error
        if renamex_np is None:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            )
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        result = renamex_np(stage_name, output_name, 4)
    else:
        raise OSError(
            errno.ENOTSUP,
            "atomic no-replace directory publication is unavailable",
            os.fspath(stage),
            os.fspath(output),
        )
    if result != 0:
        error_number = ctypes.get_errno() or errno.EIO
        raise OSError(
            error_number,
            os.strerror(error_number),
            os.fspath(stage),
            os.fspath(output),
        )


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


__all__ = [
    "MANIFEST_FILENAME",
    "PAYLOAD_FILENAME",
    "POTENTIAL_RESPONSE_REPORT_TYPE",
    "POTENTIAL_RESPONSE_SCHEMA_VERSION",
    "REPORT_SCHEMA_VERSION",
    "REPORT_TYPE",
    "PotentialResponseReportError",
    "build_potential_response_figures",
    "load_potential_response_report",
    "save_potential_response_report",
]
