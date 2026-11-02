from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import ntpath
import re
from typing import Any

import numpy as np

from ._covariance_math import covariance_bilinear
from .publication_estimands import (
    ProjectionDesign, SlopeEstimateIdentity, SlopeEstimator, SlopeTarget, WeightDefinition,
)
from .publication_metadata import ExperimentalMetadata
from .types import SpotSlopeResult


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_WEIGHT_RULE = "repeat_potential_cell_gls_then_correlated_gls/v1"


def _digest(domain: str, payload: Any) -> str:
    encoded = json.dumps([domain, payload], sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def slope_basis_digest(basis: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in basis.items() if key != "basis_id"}
    return _digest("sers-collected-slope-basis-v1", _json_value(payload))


def _record_key(record: str) -> str:
    return ntpath.normcase(ntpath.normpath(record))


def _indexed_records(values: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
    indexed = {}
    for record, value in values.items():
        if not isinstance(record, str) or not record:
            raise ValueError("Record maps require complete nonempty record paths.")
        key = _record_key(record)
        if key in indexed:
            raise ValueError("Ambiguous duplicate record paths after Windows path normalization.")
        indexed[key] = (record, value)
    return indexed


@dataclass(frozen=True, slots=True)
class BoundSlopeBatch:
    spot_slopes: tuple[SpotSlopeResult, ...]
    bindings: tuple[dict[str, Any], ...]
    compatible_groups: tuple[tuple[SpotSlopeResult, ...], ...]


def _metadata_context(
    record_ids: tuple[str, ...], potentials: tuple[float, ...],
    metadata_by_record: Mapping[str, ExperimentalMetadata],
) -> tuple[dict[str, Any], dict[str, str]]:
    rows = []
    for record, potential in zip(record_ids, potentials, strict=True):
        if record not in metadata_by_record:
            raise ValueError(f"Explicit experimental metadata is missing for record {record!r}.")
        metadata = metadata_by_record[record]
        if not isinstance(metadata, ExperimentalMetadata):
            raise TypeError("metadata_by_record must contain ExperimentalMetadata values.")
        if metadata.observed_potential_v is not None and metadata.observed_potential_v != potential:
            raise ValueError("Experimental metadata potential does not match the ordered center basis.")
        rows.append(metadata)
    context, reasons = {}, {}
    for field in ("reference_scale", "ir_convention", "planned_potentials_v"):
        values = [getattr(row, field) for row in rows]
        context[field] = values[0] if all(value == values[0] for value in values) else None
        if context[field] is None:
            reasons[field] = "not_declared" if all(value is None for value in values) else "inconsistent_record_declarations"
    return context, reasons


def _check_basis(row: SpotSlopeResult, basis: Mapping[str, Any]) -> tuple[tuple, np.ndarray]:
    if tuple(basis["row_identity"]) != row.identity or basis["status"] != row.status or basis["method"] != row.method:
        raise ValueError("Slope result and collected basis identity/status must match exactly.")
    order = tuple(tuple(axis) for axis in basis["center_axis_order"])
    if not order or any(len(axis) != 6 for axis in order) or len(set(order)) != len(order):
        raise ValueError("Center axis order requires complete unique six-field identities.")
    if any(axis[0] != row.matrix_id for axis in order):
        raise ValueError("All collected center axes must belong to the fitted matrix.")
    acquisitions = {}
    component_axes = set()
    for axis in order:
        record = _record_key(axis[3])
        acquisition = (axis[1], axis[2])
        if record in acquisitions and acquisitions[record] != acquisition:
            raise ValueError("A raw record cannot claim multiple spot/potential acquisition identities.")
        acquisitions[record] = acquisition
        component_axis = (record, axis[4], axis[5])
        if component_axis in component_axes:
            raise ValueError("Duplicate component axes refer to the same normalized raw record.")
        component_axes.add(component_axis)
    indices = np.asarray(basis["member_axis_indices"])
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Member axis indices must be an ordered integer vector.")
    expected = [index for index, axis in enumerate(order)
                if (axis[4], axis[5], axis[1]) == (row.candidate_id, row.component_id, row.spot_id)]
    if indices.tolist() != expected or not expected:
        raise ValueError("Member indices do not exactly match the ordered candidate/component/spot basis.")
    records = tuple(order[index][3] for index in indices)
    if len({_record_key(record) for record in records}) != len(records):
        raise ValueError("Ambiguous duplicate raw records within a slope center basis.")
    if np.asarray(basis["original_centers_cm1"]).shape != (len(order),):
        raise ValueError("Original center vector must match the full center axis order.")
    mask = np.asarray(basis["identity_valid_mask"])
    if mask.shape != (len(order),) or mask.dtype.kind != "b":
        raise ValueError("Identity mask must match the full center axis order.")
    covariance = basis["matrix_covariance_cm2"]
    if covariance is not None and np.asarray(covariance).shape != (len(order), len(order)):
        raise ValueError("Full center covariance must match its ordered axis basis.")
    for field in ("matrix_input_sha256", "assessment_input_sha256"):
        value = basis[field]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"Collected provenance {field} must be a lowercase SHA256 digest.")
    source, method = basis["center_covariance_source"], basis["center_covariance_method"]
    if covariance is None:
        if source is not None or method is not None:
            raise ValueError("Unavailable covariance cannot claim source or method provenance.")
    elif source != "winning_full_native_grid_weighted_jacobian" or not isinstance(method, str) or not method.strip():
        raise ValueError("Collected covariance source/method provenance is invalid.")
    if basis.get("basis_id") != slope_basis_digest(basis):
        raise ValueError("Collected basis content does not match its producer-side basis_id.")
    return order, indices


def bind_slope_results(
    spot_results: Sequence[SpotSlopeResult],
    basis_collector: Mapping[tuple[str, ...], Mapping[str, Any]],
    *,
    run_id: str,
    raw_sha256_by_record: Mapping[str, str],
    metadata_by_record: Mapping[str, ExperimentalMetadata],
) -> BoundSlopeBatch:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must identify the actual analysis run.")
    rows = tuple(spot_results)
    if len({row.identity for row in rows}) != len(rows):
        raise ValueError("Duplicate full slope rows cannot be bound.")
    if set(basis_collector) != {row.identity for row in rows}:
        raise ValueError("Collected bases must match the slope rows exactly.")
    raw_index = _indexed_records(raw_sha256_by_record)
    metadata_index = _indexed_records(metadata_by_record)
    bound_rows, bindings = [], []
    groups: dict[tuple[str, ...], list[SpotSlopeResult]] = {}
    for row in rows:
        basis = basis_collector[row.identity]
        order, indices = _check_basis(row, basis)
        full_raw_sha256s, full_raw_source_keys = [], []
        for axis in order:
            source_key, digest = raw_index.get(_record_key(axis[3]), (None, None))
            if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
                raise ValueError(f"Missing or invalid raw SHA256 for ordered record {axis[3]!r}.")
            full_raw_sha256s.append(digest)
            full_raw_source_keys.append(source_key)
        scope_payload = {
            "matrix_id": row.matrix_id, "selected_choice_id": row.selected_choice_id,
            "matrix_input_sha256": basis["matrix_input_sha256"],
            "center_axis_order": order,
        }
        scope_id = _digest("sers-center-sharing-scope-v1", scope_payload)
        matrix_members = tuple(dict.fromkeys(
            (row.region_id, axis[0], row.selected_choice_id, axis[4], axis[5], axis[1])
            for axis in order
        ))
        records = tuple(order[index][3] for index in indices)
        potentials = tuple(float.fromhex(order[index][2]) for index in indices)
        member_metadata = {record: metadata_index[_record_key(record)][1]
                           for record in records if _record_key(record) in metadata_index}
        context, unknown = _metadata_context(records, potentials, member_metadata)
        mask = tuple(bool(basis["identity_valid_mask"][index]) for index in indices)
        design = ProjectionDesign(
            records, potentials, mask, matrix_members, scope_id,
            planned_potentials_v=context["planned_potentials_v"],
            planned_potentials_unavailable_reason=unknown.get("planned_potentials_v"),
        )
        target = SlopeTarget(
            "design_projection", "observed_spot_slope", "component_model_maximum",
            row.component_id, design, context["reference_scale"], context["ir_convention"],
            (min(potentials), max(potentials)), None,
            unknown_reasons=tuple(
                (field, reason) for field, reason in {
                    **{key: unknown[key] for key in ("reference_scale", "ir_convention") if key in unknown},
                    "reference_potential_v": "not_declared", "fixed_weight": "not_declared",
                }.items()
            ),
        )
        full_covariance = basis["matrix_covariance_cm2"]
        full_covariance_id = None if full_covariance is None else _digest(
            "sers-collected-center-covariance-v1",
            {"axis_order": order, "values": _json_value(full_covariance),
             "source": basis["center_covariance_source"], "method": basis["center_covariance_method"]},
        )
        binding = {
            "schema_version": 1, "row_identity": list(row.identity),
            "status": row.status, "method": row.method,
            "target": target.to_dict(), "estimate": None,
            "estimate_unavailable_reason": row.uncertainty_unavailable_reason or "estimator_contract_unavailable",
            "basis": _json_value(dict(basis)),
            "full_center_covariance_id": full_covariance_id,
            "shape_sharing_scope_id": scope_id,
            "ordered_full_raw_sha256s": full_raw_sha256s,
            "ordered_full_raw_source_keys": full_raw_source_keys,
            "native_weight": None,
            "native_weight_unavailable_reason": row.uncertainty_unavailable_reason or "native_gls_not_produced",
            "experimental_metadata": [member_metadata[record].to_dict() for record in records],
        }
        transform = basis["collapse_transform"]
        if transform is not None:
            transform = np.asarray(transform, dtype=float)
            collapsed_u = np.asarray(basis["collapsed_potentials_v"], dtype=float)
            if transform.shape != (len(collapsed_u), len(order)):
                raise ValueError("Repeat-potential transform has an inconsistent basis.")
            outside = np.ones(len(order), dtype=bool)
            outside[indices] = False
            if np.any(transform[:, outside] != 0.0):
                raise ValueError("Repeat-potential transform includes other slope members.")
            local_transform = transform[:, indices]
            if not np.allclose(local_transform @ np.ones(len(indices)), 1.0, atol=1e-12, rtol=1e-10):
                raise ValueError("Repeat-potential transform does not preserve constants.")
            if not np.allclose(local_transform @ potentials, collapsed_u, atol=1e-12, rtol=1e-10):
                raise ValueError("Repeat-potential transform does not preserve ordered potentials.")
            original_y = np.asarray(basis["original_centers_cm1"])[indices]
            if not np.allclose(local_transform @ original_y, basis["collapsed_centers_cm1"], atol=1e-10, rtol=1e-12):
                raise ValueError("Collected collapse transform does not reproduce center estimates.")
            if row.method == "descriptive_ols":
                collapsed_map = np.linalg.lstsq(
                    np.column_stack((np.ones(len(collapsed_u)), collapsed_u)),
                    np.eye(len(collapsed_u)), rcond=None,
                )[0][1]
                binding["descriptive_original_center_map"] = (collapsed_map @ local_transform).tolist()
                binding["estimate_unavailable_reason"] = "descriptive_ols_has_no_native_gls_estimator_contract"
        estimate = None
        if row.method == "correlated_gls":
            if transform is None or full_covariance is None or basis["full_slope_map"] is None:
                raise ValueError("Native GLS requires its realized collapse, map and full covariance.")
            cell_covariance = np.asarray(basis["collapsed_covariance_cm2"], dtype=float)
            if not np.allclose(cell_covariance, transform @ full_covariance @ transform.T, atol=1e-12, rtol=1e-10):
                raise ValueError("Collapsed covariance does not match the collected full covariance.")
            local_map = np.asarray(basis["full_slope_map"])[indices]
            full_map = np.asarray(basis["full_slope_map"])
            if full_map.shape != (len(order),) or np.any(full_map[outside] != 0.0):
                raise ValueError("Realized slope map includes other slope members.")
            if not np.allclose(full_map, np.asarray(basis["collapsed_slope_map"]) @ transform, atol=1e-12, rtol=1e-10):
                raise ValueError("Realized slope map does not equal the native two-stage estimator.")
            precision = local_transform.T @ np.linalg.solve(cell_covariance, local_transform)
            x = np.column_stack((np.ones(len(indices)), potentials))
            expected_map = np.linalg.solve(x.T @ precision @ x, x.T @ precision)[1]
            if not np.allclose(local_map, expected_map, atol=1e-10, rtol=1e-9):
                raise ValueError("Effective native precision does not reproduce the actual slope map.")
            covariance = np.asarray(full_covariance)[np.ix_(indices, indices)]
            slope = float(local_map @ original_y)
            standard_error = float(np.sqrt(covariance_bilinear(full_map, full_covariance, full_map)))
            if not np.isclose(slope, row.slope, atol=1e-8, rtol=1e-9) or not np.isclose(standard_error, row.standard_error, atol=1e-12, rtol=1e-10):
                raise ValueError("Collected map and covariance do not reproduce the reported slope and SE.")
            weight = WeightDefinition("native_estimated", _WEIGHT_RULE, records,
                                      tuple(tuple(float(value) for value in line) for line in precision))
            estimator = SlopeEstimator(
                "native_weight_gls", target, weight,
                "Native estimated weights and shared fitted centers; common fixed-target mapping is unresolved.",
            )
            covariance_id = _digest("sers-slope-member-center-covariance-v1", {
                "full_center_covariance_id": full_covariance_id,
                "member_axis_indices": indices.tolist(), "record_ids": records,
                "values": covariance.tolist(),
            })
            source_input_sha256 = _digest("sers-slope-shared-input-v1", {
                **scope_payload, "ordered_full_raw_sha256s": full_raw_sha256s,
            })
            estimate = SlopeEstimateIdentity(
                estimator, row.identity, run_id, source_input_sha256,
                tuple(full_raw_sha256s[index] for index in indices),
                tuple(float(value) for value in local_map), covariance_id, records,
            )
            binding.update(estimate=estimate.to_dict(), estimate_unavailable_reason=None,
                           native_weight=weight.to_dict(), native_weight_unavailable_reason=None)
        inference = row.inference
        if inference is not None:
            inference = replace(inference, target_id=target.target_id,
                                estimator_id=None if estimate is None else estimate.estimator.estimator_id,
                                estimate_id=None if estimate is None else estimate.estimate_id)
        bound = replace(row, inference=inference)
        binding["binding_id"] = _digest("sers-slope-binding-v1", binding)
        bound_rows.append(bound)
        bindings.append(binding)
        key = (row.region_id, row.selected_choice_id, row.candidate_id, row.component_id, target.target_id)
        groups.setdefault(key, []).append(bound)
    return BoundSlopeBatch(tuple(bound_rows), tuple(bindings), tuple(tuple(group) for group in groups.values()))
