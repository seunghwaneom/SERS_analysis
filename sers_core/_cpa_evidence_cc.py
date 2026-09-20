"""Closed CC result envelope codec."""
from __future__ import annotations

from collections.abc import Mapping

from ._cpa_evidence_cc_fit import (
    _decode_relaxed_items, _fit_from_payload, _fit_payload, _relaxed_items,
    _required_relaxed_tuple, _settings_from_payload, _settings_payload,
)
from ._cpa_evidence_schema import (
    JsonValue,
    _CC_SCHEMA, _bool, _closed, _encode_relaxed, _fail, _int, _parse_canonical_json,
    _required_relaxed, _sequence, _sha, _string,
)
from .cpa_band import CPA_BAND_MODELS, CPABandResult
from .types import canonical_json_bytes

def _validate_cc_result(result: CPABandResult, location: str) -> None:
    if not isinstance(result, CPABandResult):
        _fail(location, "must be a CPABandResult")
    _sha(result.input_sha256, f"{location}.input_sha256")
    if tuple(fit.choice for fit in result.fits) != CPA_BAND_MODELS:
        _fail(f"{location}.fits", "must contain the complete declared five-model set in order")
    if any(
        fit.bounds_cm1 != result.settings.bounds_cm1 or fit.baseline_degree != 1
        for fit in result.fits
    ):
        _fail(f"{location}.fits", "primary fits must retain the exact configured ROI and baseline")
    expected_sensitivity = tuple(
        choice
        for choice in CPA_BAND_MODELS
        for _ in range(2)
    ) if result.settings.check_sensitivity else ()
    if tuple(fit.choice for fit in result.sensitivity_fits) != expected_sensitivity:
        _fail(
            f"{location}.sensitivity_fits",
            "must contain both retained sensitivity fits per model, or be empty when disabled",
        )
    model_keys = {fit.key: fit.choice.component_count for fit in result.fits}
    if result.preferred_model is not None and result.preferred_model not in model_keys:
        _fail(f"{location}.preferred_model", "does not identify a retained primary fit")
    if result.preferred_component_count is not None and result.preferred_component_count not in set(model_keys.values()):
        _fail(f"{location}.preferred_component_count", "does not identify a retained component count")
    if not result.settings.check_sensitivity and result.center_drifts_cm1:
        _fail(f"{location}.center_drifts_cm1", "must be empty when sensitivity is disabled")
    for key, values in result.center_drifts_cm1.items():
        if key not in model_keys or len(values) != model_keys[key]:
            _fail(f"{location}.center_drifts_cm1", "does not match a retained primary model")

def _cc_result_payload(result: CPABandResult) -> dict[str, JsonValue]:
    _validate_cc_result(result, "CC result")
    return {
        "center_drifts_cm1": {
            str(key): _relaxed_items(values)
            for key, values in sorted(result.center_drifts_cm1.items())
        },
        "filepath": result.filepath,
        "fits": [_fit_payload(fit) for fit in result.fits],
        "input_sha256": result.input_sha256,
        "is_voltage_applied": result.is_voltage_applied,
        "metal": result.metal,
        "notes": list(result.notes),
        "preferred_component_count": result.preferred_component_count,
        "preferred_model": result.preferred_model,
        "sensitivity_fits": [_fit_payload(fit) for fit in result.sensitivity_fits],
        "settings": _settings_payload(result.settings),
        "spot": result.spot,
        "status": result.status,
        "voltage": _encode_relaxed(result.voltage),
        "voltage_label": result.voltage_label,
    }

def encode_cc_result(result: CPABandResult) -> bytes:
    """Encode one pre-assignment CC engine result as canonical immutable JSON."""
    return canonical_json_bytes({
        "result": _cc_result_payload(result),
        "schema_version": _CC_SCHEMA,
        "tracking_phase": "pre_assignment",
    })

def decode_cc_result(payload: bytes) -> CPABandResult:
    """Decode a closed CC evidence envelope into fresh mutable engine objects."""
    envelope = _closed(
        _parse_canonical_json(payload, "CC evidence"),
        "CC evidence",
        {"result", "schema_version", "tracking_phase"},
    )
    if envelope["schema_version"] != _CC_SCHEMA:
        _fail("CC evidence.schema_version", "is unsupported")
    if envelope["tracking_phase"] != "pre_assignment":
        _fail("CC evidence.tracking_phase", "must be pre_assignment")
    names = {
        "center_drifts_cm1", "filepath", "fits", "input_sha256", "is_voltage_applied",
        "metal", "notes", "preferred_component_count", "preferred_model", "sensitivity_fits",
        "settings", "spot", "status", "voltage", "voltage_label",
    }
    data = _closed(envelope["result"], "CC evidence.result", names)
    drifts_data = data["center_drifts_cm1"]
    if not isinstance(drifts_data, Mapping) or any(not isinstance(key, str) for key in drifts_data):
        _fail("CC evidence.result.center_drifts_cm1", "must be an object with string keys")
    drifts: dict[str, tuple[float, ...]] = {}
    for key in sorted(drifts_data):
        values = _decode_relaxed_items(
            drifts_data[key], f"CC evidence.result.center_drifts_cm1.{key}",
        )
        drifts[key] = _required_relaxed_tuple(
            values, f"CC evidence.result.center_drifts_cm1.{key}",
        )
    input_sha = _string(data["input_sha256"], "CC evidence.result.input_sha256")
    assert input_sha is not None
    _sha(input_sha, "CC evidence.result.input_sha256")
    preferred_count = data["preferred_component_count"]
    if preferred_count is not None:
        preferred_count = _int(preferred_count, "CC evidence.result.preferred_component_count", minimum=1)
    status = _string(data["status"], "CC evidence.result.status")
    if status not in {"failed", "review_required", "ambiguous", "preferred", "preferred_count"}:
        _fail("CC evidence.result.status", "is outside the closed CC status domain")
    voltage = _required_relaxed(data["voltage"], "CC evidence.result.voltage")
    result = CPABandResult(
        filepath=_string(data["filepath"], "CC evidence.result.filepath") or "",
        metal=_string(data["metal"], "CC evidence.result.metal") or "",
        spot=_string(data["spot"], "CC evidence.result.spot") or "",
        voltage=voltage,
        settings=_settings_from_payload(data["settings"], "CC evidence.result.settings"),
        input_sha256=input_sha,
        fits=tuple(
            _fit_from_payload(item, f"CC evidence.result.fits[{index}]")
            for index, item in enumerate(_sequence(data["fits"], "CC evidence.result.fits"))
        ),
        sensitivity_fits=tuple(
            _fit_from_payload(item, f"CC evidence.result.sensitivity_fits[{index}]")
            for index, item in enumerate(_sequence(data["sensitivity_fits"], "CC evidence.result.sensitivity_fits"))
        ),
        center_drifts_cm1=drifts,
        status=status,
        preferred_model=_string(data["preferred_model"], "CC evidence.result.preferred_model", optional=True),
        notes=tuple(
            _string(item, f"CC evidence.result.notes[{index}]") or ""
            for index, item in enumerate(_sequence(data["notes"], "CC evidence.result.notes"))
        ),
        voltage_label=_string(data["voltage_label"], "CC evidence.result.voltage_label") or "",
        is_voltage_applied=_bool(data["is_voltage_applied"], "CC evidence.result.is_voltage_applied"),
        preferred_component_count=preferred_count,
    )
    _validate_cc_result(result, "CC evidence.result")
    return result
