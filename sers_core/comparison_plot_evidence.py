"""Closed, source-free gallery evidence for resolved comparison cohorts.

The existing numerical evidence codecs own records, fits, matrices and slopes.
This envelope supports every resolved region and retains the newer plotting and
producer fields that the single-region CPA envelope does not carry. It contains
data only: no rendered figures, pickle, import paths or executable objects.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, Mapping

import numpy as np

from ._cpa_evidence_cn_fit import (
    _fit_result_from_payload, _fit_result_payload, _record_from_payload, _record_payload,
)
from ._cpa_evidence_cn_inference import (
    _aggregate_from_payload, _aggregate_payload, _provenance_from_payload, _provenance_payload,
    _slope_covariance_from_payload, _slope_covariance_payload, _spot_slope_from_payload, _spot_slope_payload,
)
from ._cpa_evidence_cn_matrix import _matrix_from_payload, _matrix_payload
from ._cpa_evidence_schema import _closed, _parse_canonical_json, _plain_frozen, _sequence, _string
from ._cpa_evidence_values import (
    _decode_optional_array, _decode_value, _encode_optional_array, _encode_value,
)
from .scenarios import analysis_plan_to_dict, archived_analysis_plan_from_dict
from .types import (
    AdmissionLedgerExclusion, AdmissionLedgerRecord, AdmissionLedgerSnapshot, AnalysisResult,
    ProducerAdmissionBinding, RegionAnalysisResult, ResolvedAnalysisPlan, canonical_json_bytes,
    freeze_json_mapping,
)

_SCHEMA = "sers-comparison-plot-evidence/v1"
_BINDING_FIELDS = {
    "record_id", "raw_bytes_sha256", "raw_byte_length", "native_content_schema", "native_content_sha256",
}


def _binding(value: Any, location: str) -> ProducerAdmissionBinding | None:
    return None if value is None else ProducerAdmissionBinding(**_closed(value, location, _BINDING_FIELDS))


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    decoded = _decode_value(value, location)
    if not isinstance(decoded, dict):
        raise ValueError(f"{location} must be a mapping.")
    return decoded


def _record(value: Any, location: str):
    data = _closed(value, location, {"record", "admission_binding"})
    record = _record_from_payload(data["record"], f"{location}.record")
    record.admission_binding = _binding(data["admission_binding"], f"{location}.admission_binding")
    if record.admission_binding is not None and record.admission_binding.record_id != record.filepath:
        raise ValueError("Gallery record and admission binding identities differ.")
    return record


def _fit(value: Any, location: str):
    data = _closed(value, location, {"fit", "warnings", "diagnostics", "peak_prediction", "background_prediction"})
    fit = _fit_result_from_payload(data["fit"], f"{location}.fit")
    fit.warnings = tuple(_string(item, f"{location}.warnings") for item in _sequence(data["warnings"], location))
    fit.diagnostics = freeze_json_mapping(_mapping(data["diagnostics"], f"{location}.diagnostics"))
    for name in ("peak_prediction", "background_prediction"):
        setattr(fit, name, _decode_optional_array(data[name], f"{location}.{name}"))
    # Missing arrays and failed fits remain missing; present arrays must agree.
    for names in (
        ("x_roi", "y_roi", "fitted_y", "sigma", "peak_prediction", "background_prediction"),
        ("x_corrected", "y_corrected", "fit_mask", "baseline"),
    ):
        arrays = [getattr(fit, name) for name in names if getattr(fit, name) is not None]
        if any(array.ndim != 1 for array in arrays) or len({array.shape for array in arrays}) > 1:
            raise ValueError(f"{location} has inconsistent plotting array shapes.")
    if fit.covariance is not None and fit.covariance.shape != (len(fit.parameter_order),) * 2:
        raise ValueError(f"{location} covariance differs from parameter order.")
    return fit


def _matrix(value: Any, location: str):
    # The shared matrix decoder allocates its padded arrays. Check dimensions
    # against the encoded rows first, so an untrusted shape cannot request an
    # allocation larger than the actual retained data.
    if not isinstance(value, dict) or not isinstance(value.get("numeric"), dict):
        raise ValueError(f"{location} requires matrix numeric evidence.")
    numeric = value["numeric"]
    shape = _sequence(numeric.get("shape"), f"{location}.shape")
    if len(shape) != 2 or any(type(size) is not int or size < 0 for size in shape):
        raise ValueError(f"{location} has invalid matrix dimensions.")
    for name in ("active_mask", "x", "y", "sigma"):
        rows = _sequence(numeric.get(name), f"{location}.{name}")
        if len(rows) != shape[0] or any(len(_sequence(row, location)) != shape[1] for row in rows):
            raise ValueError(f"{location} matrix dimensions differ from retained rows.")
    return _matrix_from_payload(value, location)


def encode_comparison_plot_result(result: AnalysisResult) -> bytes:
    """Capture resolved gallery data as canonical, process-safe immutable bytes."""
    if not isinstance(result, AnalysisResult) or not isinstance(result.plan, ResolvedAnalysisPlan):
        raise ValueError("Comparison gallery evidence requires a resolved AnalysisResult.")
    if result.draft is not None or result.voltage_independent_results or result.voltage_independent_finalized:
        raise ValueError("Comparison gallery evidence requires the resolved cohort workflow.")
    regions = []
    for region in result.region_results:
        regions.append({
            "region_id": region.region.region_id,
            "fits": [{
                # FitResult uses () for absent frozen maps; the older codec
                # expects their JSON object spelling, including the empty case.
                "fit": _fit_result_payload(replace(
                    fit, baseline_provenance=fit.baseline_provenance or {},
                    global_shared_parameters=fit.global_shared_parameters or {},
                )),
                "warnings": list(fit.warnings),
                "diagnostics": _encode_value(_plain_frozen(fit.diagnostics or {})),
                "peak_prediction": _encode_optional_array(fit.peak_prediction),
                "background_prediction": _encode_optional_array(fit.background_prediction),
            } for fit in region.fits],
            "summaries": _encode_value(dict(region.summaries)),
            "voltage_matrices": [_matrix_payload(item) for item in region.voltage_matrices],
            "spot_slopes": [_spot_slope_payload(item) for item in region.spot_slopes],
            "slope_covariance": _slope_covariance_payload(region.slope_covariance),
            "aggregate_slopes": [_aggregate_payload(item) for item in region.aggregate_slopes],
            "final_fit_provenance": [_provenance_payload(item) for item in region.final_fit_provenance],
        })
    return canonical_json_bytes({
        "schema_version": _SCHEMA,
        "plan": analysis_plan_to_dict(result.plan),
        **{name: [{
            "record": _record_payload(record),
            "admission_binding": None if record.admission_binding is None else asdict(record.admission_binding),
        } for record in getattr(result, name)] for name in ("records", "raw_records", "source_records")},
        "regions": regions,
        "diagnostics": _encode_value(dict(result.diagnostics)),
        "producer_context": _encode_value(_plain_frozen(result.producer_context or {})),
        "input_admission": None if result.input_admission is None else asdict(result.input_admission),
    })


def decode_comparison_plot_result(payload: bytes) -> AnalysisResult:
    """Restore known result types only, validating shape, identity and plan bindings."""
    data = _closed(_parse_canonical_json(payload, "comparison gallery"), "comparison gallery", {
        "schema_version", "plan", "records", "raw_records", "source_records", "regions",
        "diagnostics", "producer_context", "input_admission",
    })
    if data["schema_version"] != _SCHEMA:
        raise ValueError("Unsupported comparison gallery evidence schema.")
    plan = archived_analysis_plan_from_dict(data["plan"])
    if not isinstance(plan, ResolvedAnalysisPlan) or canonical_json_bytes(analysis_plan_to_dict(plan)) != canonical_json_bytes(data["plan"]):
        raise ValueError("Comparison gallery requires an unchanged resolved plan.")
    records = {
        name: tuple(_record(item, f"{name}[{i}]") for i, item in enumerate(_sequence(data[name], name)))
        for name in ("records", "raw_records", "source_records")
    }
    paths = {name: tuple(record.filepath for record in items) for name, items in records.items()}
    if (
        not paths["records"] or paths["records"] != paths["raw_records"]
        or any(len(set(items)) != len(items) for items in paths.values())
        or (paths["source_records"] and not set(paths["records"]) <= set(paths["source_records"]))
    ):
        raise ValueError("Gallery records must retain unique, ordered raw and processed identities.")
    regions = []
    for i, value in enumerate(_sequence(data["regions"], "regions")):
        location = f"regions[{i}]"
        region = _closed(value, location, {
            "region_id", "fits", "summaries", "voltage_matrices", "spot_slopes",
            "slope_covariance", "aggregate_slopes", "final_fit_provenance",
        })
        region_id = _string(region["region_id"], f"{location}.region_id")
        selected = [item for item in plan.selected_regions if item.region_id == region_id]
        recommendations = [item for item in plan.recommendations if item.region_id == region_id]
        decisions = [item for item in plan.final_decisions if item.region_id == region_id]
        if len(selected) != 1 or len(recommendations) != 1 or len(decisions) != 1:
            raise ValueError("Gallery region must belong uniquely to the resolved plan.")
        fits = tuple(_fit(item, f"{location}.fits[{j}]") for j, item in enumerate(_sequence(region["fits"], location)))
        if len({fit.filepath for fit in fits}) != len(fits) or any(fit.filepath not in paths["records"] for fit in fits):
            raise ValueError("Gallery fit targets differ from the retained records.")
        by_path = {record.filepath: record for record in records["records"]}
        for fit in fits:
            record = by_path[fit.filepath]
            applied = record.metadata.get("is_voltage_applied", True)
            if fit.is_voltage_applied != applied or not (
                fit.voltage == record.voltage or (np.isnan(fit.voltage) and np.isnan(record.voltage))
            ):
                raise ValueError("Gallery fit voltage identity differs from its retained record.")
        restored = RegionAnalysisResult(
            region=selected[0], recommendation=recommendations[0], final_decision=decisions[0],
            fits=fits, summaries=_mapping(region["summaries"], f"{location}.summaries"),
            voltage_matrices=tuple(_matrix(item, f"{location}.voltage_matrices") for item in _sequence(region["voltage_matrices"], location)),
            spot_slopes=tuple(_spot_slope_from_payload(item, f"{location}.spot_slopes") for item in _sequence(region["spot_slopes"], location)),
            slope_covariance=_slope_covariance_from_payload(region["slope_covariance"], f"{location}.slope_covariance"),
            aggregate_slopes=tuple(_aggregate_from_payload(item, f"{location}.aggregate_slopes") for item in _sequence(region["aggregate_slopes"], location)),
            final_fit_provenance=tuple(_provenance_from_payload(item, f"{location}.final_fit_provenance") for item in _sequence(region["final_fit_provenance"], location)),
        )
        if any(matrix.region_id != region_id or any(row.record_id not in paths["records"] for row in matrix.rows)
               for matrix in restored.voltage_matrices):
            raise ValueError("Gallery matrix contains a foreign region or record.")
        regions.append(restored)
    admission = data["input_admission"]
    if admission is not None:
        admission = _closed(admission, "input_admission", {
            "schema_version", "discovered_record_ids", "admitted", "excluded", "selected_record_ids",
        })
        admitted = []
        for item in _sequence(admission["admitted"], "input_admission.admitted"):
            row = _closed(item, "admitted", {"record_id", "binding"})
            admitted.append(AdmissionLedgerRecord(row["record_id"], _binding(row["binding"], "admitted.binding")))
        admission = AdmissionLedgerSnapshot(
            schema_version=admission["schema_version"],
            discovered_record_ids=_sequence(admission["discovered_record_ids"], "discovered_record_ids"),
            admitted=tuple(admitted),
            excluded=tuple(AdmissionLedgerExclusion(**_closed(item, "excluded", {"record_id", "reason"}))
                           for item in _sequence(admission["excluded"], "excluded")),
            selected_record_ids=_sequence(admission["selected_record_ids"], "selected_record_ids"),
        )
    result = AnalysisResult(
        **records, draft=None, plan=plan, region_results=tuple(regions),
        diagnostics=_mapping(data["diagnostics"], "diagnostics"),
        producer_context=_mapping(data["producer_context"], "producer_context"),
        input_admission=admission,
    )
    if admission is not None:
        bindings = {item.record_id: item.binding for item in admission.admitted}
        if tuple(admission.selected_record_ids) != paths["records"] or any(
            bindings.get(record.filepath) != record.admission_binding
            for record in (result.source_records or result.raw_records)
        ):
            raise ValueError("Gallery input admission differs from retained source records.")
    return result


def validate_comparison_plot_binding(result: AnalysisResult, projection, plan: Mapping[str, Any] | None) -> None:
    """Bind replay to the cohort's separately stored plan and admitted raw hashes."""
    sources = result.source_records or result.raw_records
    bindings = tuple(
        (record.filepath, record.admission_binding.raw_bytes_sha256 if record.admission_binding else None)
        for record in sources
    )
    if (
        result.plan is None or result.plan.content_sha256 != projection.plan_sha256
        or plan is None or canonical_json_bytes(analysis_plan_to_dict(result.plan)) != canonical_json_bytes(plan)
        or bindings != tuple(zip(projection.source_record_ids, projection.source_raw_sha256, strict=True))
        or tuple(region.region.region_id for region in result.region_results) != tuple(region.region_id for region in projection.regions)
    ):
        raise ValueError("Comparison gallery source or plan identity differs from the cohort.")
