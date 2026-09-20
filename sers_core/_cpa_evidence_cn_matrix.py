"""Closed voltage-matrix evidence adapters."""
from __future__ import annotations

import math

import numpy as np

from ._cpa_evidence_schema import (
    JsonValue,
    _closed, _encode_relaxed, _fail, _finite, _int, _required_relaxed,
    _sequence, _string,
)
from .types import (
    VoltageMatrixExclusion, VoltageMatrixInputError, VoltageMatrixQCCell,
    VoltageMatrixRow, VoltageSetMatrix,
)

def _matrix_payload(matrix: VoltageSetMatrix) -> dict[str, JsonValue]:
    active = np.asarray(matrix.active_mask, dtype=bool)
    arrays = {name: np.asarray(getattr(matrix, name), dtype=float) for name in ("x", "y", "sigma")}
    if any(array.shape != active.shape for array in arrays.values()):
        _fail("CN matrix", "numeric arrays and active mask must share shape")
    numeric: dict[str, JsonValue] = {
        "active_mask": active.tolist(),
        "shape": list(active.shape),
    }
    for name, array in arrays.items():
        rows: list[list[float | None]] = []
        for row_index in range(active.shape[0]):
            row: list[float | None] = []
            for column_index in range(active.shape[1]):
                if active[row_index, column_index]:
                    item = float(array[row_index, column_index])
                    if not math.isfinite(item):
                        _fail(f"CN matrix.{name}", "active cells must be finite")
                    row.append(item)
                else:
                    if not math.isnan(float(array[row_index, column_index])):
                        _fail(f"CN matrix.{name}", "inactive padding must be NaN")
                    row.append(None)
            rows.append(row)
        numeric[name] = rows
    return {
        "canonical_parent": matrix.canonical_parent,
        "exclusions": [{
            "canonical_parent": item.canonical_parent,
            "reason": item.reason,
            "reference_id": item.reference_id,
            "region_id": item.region_id,
            "status": item.status,
        } for item in matrix.exclusions],
        "input_errors": [{
            "canonical_parent": item.canonical_parent,
            "field": item.field,
            "reason": item.reason,
            "record_id": item.record_id,
        } for item in matrix.input_errors],
        "matrix_id": matrix.matrix_id,
        "matrix_input_sha256": matrix.matrix_input_sha256,
        "numeric": numeric,
        "qc_cells": [{
            "matrix_id": item.matrix_id,
            "record_ids": list(item.record_ids),
            "spot_id": item.spot_id,
            "status": item.status,
            "voltage": item.voltage,
        } for item in matrix.qc_cells],
        "region_bounds_cm1": list(matrix.region_bounds_cm1),
        "region_id": matrix.region_id,
        "rows": [{
            "canonical_filepath": item.canonical_filepath,
            "matrix_id": item.matrix_id,
            "record_id": item.record_id,
            "row_status": item.row_status,
            "spot_id": item.spot_id,
            "voltage": _encode_relaxed(item.voltage),
        } for item in matrix.rows],
        "selected_candidate_ids": list(matrix.selected_candidate_ids),
        "status": matrix.status,
    }

def _matrix_numeric(value: JsonValue, location: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = _closed(value, location, {"active_mask", "shape", "sigma", "x", "y"})
    shape_items = _sequence(data["shape"], f"{location}.shape")
    if len(shape_items) != 2:
        _fail(f"{location}.shape", "must have two dimensions")
    shape = tuple(_int(item, f"{location}.shape[{index}]", minimum=0) for index, item in enumerate(shape_items))
    mask_rows = _sequence(data["active_mask"], f"{location}.active_mask")
    if len(mask_rows) != shape[0]:
        _fail(f"{location}.active_mask", "row count does not match shape")
    mask = np.zeros(shape, dtype=bool)
    for row_index, raw_row in enumerate(mask_rows):
        row = _sequence(raw_row, f"{location}.active_mask[{row_index}]")
        if len(row) != shape[1] or any(type(item) is not bool for item in row):
            _fail(f"{location}.active_mask[{row_index}]", "must match shape and contain booleans")
        mask[row_index] = row
    restored: list[np.ndarray] = []
    for name in ("x", "y", "sigma"):
        raw_rows = _sequence(data[name], f"{location}.{name}")
        if len(raw_rows) != shape[0]:
            _fail(f"{location}.{name}", "row count does not match shape")
        array = np.full(shape, np.nan, dtype=float)
        for row_index, raw_row in enumerate(raw_rows):
            row = _sequence(raw_row, f"{location}.{name}[{row_index}]")
            if len(row) != shape[1]:
                _fail(f"{location}.{name}[{row_index}]", "column count does not match shape")
            for column_index, item in enumerate(row):
                if mask[row_index, column_index]:
                    if item is None:
                        _fail(f"{location}.{name}[{row_index}][{column_index}]", "active cell cannot be null")
                    array[row_index, column_index] = _finite(item, f"{location}.{name}[{row_index}][{column_index}]")
                elif item is not None:
                    _fail(f"{location}.{name}[{row_index}][{column_index}]", "inactive padding must be null")
        restored.append(array)
    return restored[0], restored[1], restored[2], mask

def _matrix_from_payload(value: JsonValue, location: str) -> VoltageSetMatrix:
    names = {
        "canonical_parent", "exclusions", "input_errors", "matrix_id", "matrix_input_sha256",
        "numeric", "qc_cells", "region_bounds_cm1", "region_id", "rows",
        "selected_candidate_ids", "status",
    }
    data = _closed(value, location, names)
    x, y, sigma, active = _matrix_numeric(data["numeric"], f"{location}.numeric")
    rows: list[VoltageMatrixRow] = []
    for index, item in enumerate(_sequence(data["rows"], f"{location}.rows")):
        row_location = f"{location}.rows[{index}]"
        row = _closed(item, row_location, {
            "canonical_filepath", "matrix_id", "record_id", "row_status", "spot_id", "voltage",
        })
        rows.append(VoltageMatrixRow(
            matrix_id=_string(row["matrix_id"], f"{row_location}.matrix_id") or "",
            spot_id=_string(row["spot_id"], f"{row_location}.spot_id") or "",
            voltage=_required_relaxed(row["voltage"], f"{row_location}.voltage"),
            record_id=_string(row["record_id"], f"{row_location}.record_id") or "",
            canonical_filepath=_string(row["canonical_filepath"], f"{row_location}.canonical_filepath") or "",
            row_status=_string(row["row_status"], f"{row_location}.row_status"),
        ))
    exclusions: list[VoltageMatrixExclusion] = []
    for index, item in enumerate(_sequence(data["exclusions"], f"{location}.exclusions")):
        item_location = f"{location}.exclusions[{index}]"
        entry = _closed(item, item_location, {
            "canonical_parent", "reason", "reference_id", "region_id", "status",
        })
        exclusions.append(VoltageMatrixExclusion(
            region_id=_string(entry["region_id"], f"{item_location}.region_id") or "",
            canonical_parent=_string(entry["canonical_parent"], f"{item_location}.canonical_parent") or "",
            reference_id=_string(entry["reference_id"], f"{item_location}.reference_id") or "",
            status=_string(entry["status"], f"{item_location}.status"),
            reason=_string(entry["reason"], f"{item_location}.reason") or "",
        ))
    qc_cells: list[VoltageMatrixQCCell] = []
    for index, item in enumerate(_sequence(data["qc_cells"], f"{location}.qc_cells")):
        item_location = f"{location}.qc_cells[{index}]"
        entry = _closed(item, item_location, {"matrix_id", "record_ids", "spot_id", "status", "voltage"})
        qc_cells.append(VoltageMatrixQCCell(
            matrix_id=_string(entry["matrix_id"], f"{item_location}.matrix_id") or "",
            spot_id=_string(entry["spot_id"], f"{item_location}.spot_id") or "",
            voltage=_finite(entry["voltage"], f"{item_location}.voltage"),
            status=_string(entry["status"], f"{item_location}.status"),
            record_ids=tuple(
                _string(record_id, f"{item_location}.record_ids[{record_index}]") or ""
                for record_index, record_id in enumerate(_sequence(entry["record_ids"], f"{item_location}.record_ids"))
            ),
        ))
    errors: list[VoltageMatrixInputError] = []
    for index, item in enumerate(_sequence(data["input_errors"], f"{location}.input_errors")):
        item_location = f"{location}.input_errors[{index}]"
        entry = _closed(item, item_location, {"canonical_parent", "field", "reason", "record_id"})
        errors.append(VoltageMatrixInputError(
            canonical_parent=_string(entry["canonical_parent"], f"{item_location}.canonical_parent") or "",
            record_id=_string(entry["record_id"], f"{item_location}.record_id") or "",
            field=_string(entry["field"], f"{item_location}.field") or "",
            reason=_string(entry["reason"], f"{item_location}.reason") or "",
        ))
    bounds = _sequence(data["region_bounds_cm1"], f"{location}.region_bounds_cm1")
    if len(bounds) != 2:
        _fail(f"{location}.region_bounds_cm1", "must contain two values")
    return VoltageSetMatrix(
        matrix_id=_string(data["matrix_id"], f"{location}.matrix_id") or "",
        matrix_input_sha256=_string(data["matrix_input_sha256"], f"{location}.matrix_input_sha256", optional=True),
        region_id=_string(data["region_id"], f"{location}.region_id") or "",
        region_bounds_cm1=(_finite(bounds[0], f"{location}.region_bounds_cm1[0]"),
                           _finite(bounds[1], f"{location}.region_bounds_cm1[1]")),
        canonical_parent=_string(data["canonical_parent"], f"{location}.canonical_parent") or "",
        selected_candidate_ids=tuple(
            _string(item, f"{location}.selected_candidate_ids[{index}]") or ""
            for index, item in enumerate(_sequence(data["selected_candidate_ids"], f"{location}.selected_candidate_ids"))
        ),
        rows=tuple(rows),
        exclusions=tuple(exclusions),
        qc_cells=tuple(qc_cells),
        status=_string(data["status"], f"{location}.status"),
        input_errors=tuple(errors),
        x=x,
        y=y,
        sigma=sigma,
        active_mask=active,
    )
