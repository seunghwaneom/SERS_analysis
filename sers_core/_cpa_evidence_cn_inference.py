"""Closed covariance and slope evidence adapters."""
from __future__ import annotations

from collections.abc import Mapping

from ._cpa_evidence_schema import (
    JsonValue,
    _bool, _closed, _decode_relaxed, _encode_relaxed, _fail, _finite, _int,
    _pair_from_payload, _pair_payload, _required_relaxed, _sequence, _string,
)
from ._cpa_evidence_values import _decode_array, _encode_array
from .publication_aggregation import AggregateProvenance
from .publication_inference import SlopeInference
from .types import (
    AggregateSlopeResult, CenterCovariance, CenterCovarianceOrderEntry,
    MatrixFitProvenance, SlopeCovariance, SlopeCovarianceOrderEntry, SpotSlopeResult,
)

def _center_covariance_payload(value: CenterCovariance | None) -> JsonValue:
    if value is None:
        return None
    return {
        "condition_number": value.condition_number,
        "method": value.method,
        "order": [{
            "candidate_id": item.candidate_id,
            "component_id": item.component_id,
            "matrix_id": item.matrix_id,
            "record_id": item.record_id,
            "spot_id": item.spot_id,
            "voltage_hex": item.voltage_hex,
        } for item in value.order],
        "source": value.source,
        "values": _encode_array(value.values),
    }

def _center_covariance_from_payload(value: JsonValue, location: str) -> CenterCovariance | None:
    if value is None:
        return None
    data = _closed(value, location, {"condition_number", "method", "order", "source", "values"})
    order: list[CenterCovarianceOrderEntry] = []
    for index, item in enumerate(_sequence(data["order"], f"{location}.order")):
        item_location = f"{location}.order[{index}]"
        entry = _closed(item, item_location, {
            "candidate_id", "component_id", "matrix_id", "record_id", "spot_id", "voltage_hex",
        })
        order.append(CenterCovarianceOrderEntry(
            matrix_id=_string(entry["matrix_id"], f"{item_location}.matrix_id") or "",
            spot_id=_string(entry["spot_id"], f"{item_location}.spot_id") or "",
            voltage_hex=_string(entry["voltage_hex"], f"{item_location}.voltage_hex") or "",
            record_id=_string(entry["record_id"], f"{item_location}.record_id") or "",
            candidate_id=_string(entry["candidate_id"], f"{item_location}.candidate_id") or "",
            component_id=_string(entry["component_id"], f"{item_location}.component_id") or "",
        ))
    return CenterCovariance(
        values=_decode_array(data["values"], f"{location}.values"),
        order=tuple(order),
        source=_string(data["source"], f"{location}.source") or "",
        method=_string(data["method"], f"{location}.method") or "",
        condition_number=_finite(data["condition_number"], f"{location}.condition_number"),
    )

def _provenance_payload(value: MatrixFitProvenance) -> dict[str, JsonValue]:
    return {
        "assessment_input_sha256": value.assessment_input_sha256,
        "center_covariance": _center_covariance_payload(value.center_covariance),
        "center_covariance_axis_ids": [list(item) for item in value.center_covariance_axis_ids],
        "choice_id": value.choice_id,
        "covariance_method": value.covariance_method,
        "covariance_source": value.covariance_source,
        "decision_status": value.decision_status,
        "fit_status": value.fit_status,
        "matrix_id": value.matrix_id,
        "matrix_input_sha256": value.matrix_input_sha256,
        "objective_row_ids": [list(item) for item in value.objective_row_ids],
        "used_all_active_native_points": value.used_all_active_native_points,
    }

def _identity_rows(value: JsonValue, location: str, width: int) -> tuple[tuple[str, ...], ...]:
    rows: list[tuple[str, ...]] = []
    for index, item in enumerate(_sequence(value, location)):
        raw = _sequence(item, f"{location}[{index}]")
        if len(raw) != width:
            _fail(f"{location}[{index}]", f"must contain {width} identity fields")
        rows.append(tuple(
            _string(field, f"{location}[{index}][{field_index}]") or ""
            for field_index, field in enumerate(raw)
        ))
    return tuple(rows)

def _provenance_from_payload(value: JsonValue, location: str) -> MatrixFitProvenance:
    names = {
        "assessment_input_sha256", "center_covariance", "center_covariance_axis_ids",
        "choice_id", "covariance_method", "covariance_source", "decision_status", "fit_status",
        "matrix_id", "matrix_input_sha256", "objective_row_ids", "used_all_active_native_points",
    }
    data = _closed(value, location, names)
    return MatrixFitProvenance(
        matrix_id=_string(data["matrix_id"], f"{location}.matrix_id") or "",
        matrix_input_sha256=_string(data["matrix_input_sha256"], f"{location}.matrix_input_sha256") or "",
        assessment_input_sha256=_string(data["assessment_input_sha256"], f"{location}.assessment_input_sha256") or "",
        choice_id=_string(data["choice_id"], f"{location}.choice_id") or "",
        fit_status=_string(data["fit_status"], f"{location}.fit_status"),
        decision_status=_string(data["decision_status"], f"{location}.decision_status"),
        objective_row_ids=_identity_rows(data["objective_row_ids"], f"{location}.objective_row_ids", 4),
        center_covariance=_center_covariance_from_payload(data["center_covariance"], f"{location}.center_covariance"),
        covariance_method=_string(data["covariance_method"], f"{location}.covariance_method", optional=True),
        covariance_source=_string(data["covariance_source"], f"{location}.covariance_source", optional=True),
        used_all_active_native_points=_bool(data["used_all_active_native_points"], f"{location}.used_all_active_native_points"),
        center_covariance_axis_ids=_identity_rows(
            data["center_covariance_axis_ids"], f"{location}.center_covariance_axis_ids", 6,
        ),
    )

def _slope_covariance_payload(value: SlopeCovariance | None) -> JsonValue:
    if value is None:
        return None
    return {
        "interval_type": value.interval_type,
        "order": [{
            "candidate_id": item.candidate_id,
            "component_id": item.component_id,
            "matrix_id": item.matrix_id,
            "region_id": item.region_id,
            "selected_choice_id": item.selected_choice_id,
            "spot_id": item.spot_id,
        } for item in value.order],
        "source": value.source,
        "values": _encode_array(value.values),
    }

def _slope_covariance_from_payload(value: JsonValue, location: str) -> SlopeCovariance | None:
    if value is None:
        return None
    data = _closed(value, location, {"interval_type", "order", "source", "values"})
    order: list[SlopeCovarianceOrderEntry] = []
    for index, item in enumerate(_sequence(data["order"], f"{location}.order")):
        item_location = f"{location}.order[{index}]"
        entry = _closed(item, item_location, {
            "candidate_id", "component_id", "matrix_id", "region_id", "selected_choice_id", "spot_id",
        })
        order.append(SlopeCovarianceOrderEntry(
            region_id=_string(entry["region_id"], f"{item_location}.region_id") or "",
            matrix_id=_string(entry["matrix_id"], f"{item_location}.matrix_id") or "",
            selected_choice_id=_string(entry["selected_choice_id"], f"{item_location}.selected_choice_id") or "",
            candidate_id=_string(entry["candidate_id"], f"{item_location}.candidate_id") or "",
            component_id=_string(entry["component_id"], f"{item_location}.component_id") or "",
            spot_id=_string(entry["spot_id"], f"{item_location}.spot_id") or "",
        ))
    return SlopeCovariance(
        values=_decode_array(data["values"], f"{location}.values"),
        order=tuple(order),
        source=_string(data["source"], f"{location}.source") or "",
        interval_type=_string(data["interval_type"], f"{location}.interval_type") or "",
    )

def _spot_slope_payload(value: SpotSlopeResult) -> dict[str, JsonValue]:
    return {
        "candidate_id": value.candidate_id,
        "component_id": value.component_id,
        "inference": None if value.inference is None else value.inference.to_dict(),
        "interval_95": _pair_payload(value.interval_95),
        "interval_type": value.interval_type,
        "matrix_id": value.matrix_id,
        "method": value.method,
        "region_id": value.region_id,
        "selected_choice_id": value.selected_choice_id,
        "slope": _encode_relaxed(value.slope),
        "spot_id": value.spot_id,
        "standard_error": _encode_relaxed(value.standard_error),
        "status": value.status,
        "uncertainty_unavailable_reason": value.uncertainty_unavailable_reason,
        "voltage_count": value.voltage_count,
    }

def _spot_slope_from_payload(value: JsonValue, location: str) -> SpotSlopeResult:
    names = {
        "candidate_id", "component_id", "inference", "interval_95", "interval_type",
        "matrix_id", "method", "region_id", "selected_choice_id", "slope", "spot_id",
        "standard_error", "status", "uncertainty_unavailable_reason", "voltage_count",
    }
    data = _closed(value, location, names)
    inference_data = data["inference"]
    if inference_data is not None and not isinstance(inference_data, Mapping):
        _fail(f"{location}.inference", "must be an object or null")
    return SpotSlopeResult(
        region_id=_string(data["region_id"], f"{location}.region_id") or "",
        matrix_id=_string(data["matrix_id"], f"{location}.matrix_id") or "",
        selected_choice_id=_string(data["selected_choice_id"], f"{location}.selected_choice_id") or "",
        candidate_id=_string(data["candidate_id"], f"{location}.candidate_id") or "",
        component_id=_string(data["component_id"], f"{location}.component_id") or "",
        spot_id=_string(data["spot_id"], f"{location}.spot_id") or "",
        status=_string(data["status"], f"{location}.status"),
        method=_string(data["method"], f"{location}.method") or "",
        voltage_count=_int(data["voltage_count"], f"{location}.voltage_count", minimum=0),
        slope=_decode_relaxed(data["slope"], f"{location}.slope"),
        standard_error=_decode_relaxed(data["standard_error"], f"{location}.standard_error"),
        interval_95=_pair_from_payload(data["interval_95"], f"{location}.interval_95"),
        interval_type=_string(data["interval_type"], f"{location}.interval_type", optional=True),
        uncertainty_unavailable_reason=_string(
            data["uncertainty_unavailable_reason"], f"{location}.uncertainty_unavailable_reason", optional=True,
        ),
        inference=None if inference_data is None else SlopeInference.from_dict(inference_data),
    )

def _aggregate_payload(value: AggregateSlopeResult) -> dict[str, JsonValue]:
    return {
        "aggregation": None if value.aggregation is None else value.aggregation.to_dict(),
        "between_spot_sd": _encode_relaxed(value.between_spot_sd),
        "candidate_id": value.candidate_id,
        "component_id": value.component_id,
        "inference": None if value.inference is None else value.inference.to_dict(),
        "interval_95": _pair_payload(value.interval_95),
        "interval_type": value.interval_type,
        "mean_slope": _encode_relaxed(value.mean_slope),
        "method": value.method,
        "region_id": value.region_id,
        "standard_error": _encode_relaxed(value.standard_error),
        "status": value.status,
        "total_spot_count": value.total_spot_count,
        "uncertainty_unavailable_reason": value.uncertainty_unavailable_reason,
        "valid_spot_count": value.valid_spot_count,
    }

def _aggregate_from_payload(value: JsonValue, location: str) -> AggregateSlopeResult:
    names = {
        "aggregation", "between_spot_sd", "candidate_id", "component_id", "inference",
        "interval_95", "interval_type", "mean_slope", "method", "region_id", "standard_error",
        "status", "total_spot_count", "uncertainty_unavailable_reason", "valid_spot_count",
    }
    data = _closed(value, location, names)
    inference_data = data["inference"]
    aggregation_data = data["aggregation"]
    if inference_data is not None and not isinstance(inference_data, Mapping):
        _fail(f"{location}.inference", "must be an object or null")
    if aggregation_data is not None and not isinstance(aggregation_data, dict):
        _fail(f"{location}.aggregation", "must be an object or null")
    return AggregateSlopeResult(
        region_id=_string(data["region_id"], f"{location}.region_id") or "",
        candidate_id=_string(data["candidate_id"], f"{location}.candidate_id") or "",
        component_id=_string(data["component_id"], f"{location}.component_id") or "",
        status=_string(data["status"], f"{location}.status"),
        method=_string(data["method"], f"{location}.method") or "",
        valid_spot_count=_int(data["valid_spot_count"], f"{location}.valid_spot_count", minimum=0),
        total_spot_count=_int(data["total_spot_count"], f"{location}.total_spot_count", minimum=0),
        mean_slope=_decode_relaxed(data["mean_slope"], f"{location}.mean_slope"),
        standard_error=_decode_relaxed(data["standard_error"], f"{location}.standard_error"),
        interval_95=_pair_from_payload(data["interval_95"], f"{location}.interval_95"),
        interval_type=_string(data["interval_type"], f"{location}.interval_type", optional=True),
        uncertainty_unavailable_reason=_string(
            data["uncertainty_unavailable_reason"], f"{location}.uncertainty_unavailable_reason", optional=True,
        ),
        between_spot_sd=_decode_relaxed(data["between_spot_sd"], f"{location}.between_spot_sd"),
        inference=None if inference_data is None else SlopeInference.from_dict(inference_data),
        aggregation=None if aggregation_data is None else AggregateProvenance.from_dict(aggregation_data),
    )
