"""Closed complete coupled CN result codec."""
from __future__ import annotations

from collections.abc import Mapping

from ._cpa_evidence_cn_fit import (
    _fit_result_from_payload, _fit_result_payload, _record_from_payload, _record_payload,
)
from ._cpa_evidence_cn_inference import (
    _aggregate_from_payload, _aggregate_payload, _provenance_from_payload,
    _provenance_payload, _slope_covariance_from_payload, _slope_covariance_payload,
    _spot_slope_from_payload, _spot_slope_payload,
)
from ._cpa_evidence_cn_matrix import _matrix_from_payload, _matrix_payload
from ._cpa_evidence_cn_validation import _validate_region_evidence
from ._cpa_evidence_schema import (
    JsonValue,
    _CN_SCHEMA, _bool, _closed, _fail, _parse_canonical_json, _sequence,
    _string,
)
from ._cpa_evidence_values import _decode_value, _encode_value
from .scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from .types import (
    AnalysisResult, RegionAnalysisResult, ResolvedAnalysisPlan, SpectralRecord,
    canonical_json_bytes,
)

def _region_payload(region: RegionAnalysisResult, plan: ResolvedAnalysisPlan) -> dict[str, JsonValue]:
    plan_region = next((item for item in plan.selected_regions if item.region_id == region.region.region_id), None)
    plan_recommendation = next((item for item in plan.recommendations if item.region_id == region.region.region_id), None)
    plan_decision = next((item for item in plan.final_decisions if item.region_id == region.region.region_id), None)
    if region.region is not plan_region or region.recommendation is not plan_recommendation or region.final_decision is not plan_decision:
        _fail("CN result.region", "must reference the exact resolved plan region, recommendation, and decision")
    _validate_region_evidence(region, "CN result.region")
    return {
        "aggregate_slopes": [_aggregate_payload(item) for item in region.aggregate_slopes],
        "final_fit_provenance": [_provenance_payload(item) for item in region.final_fit_provenance],
        "fits": [_fit_result_payload(item) for item in region.fits],
        "region_id": region.region.region_id,
        "slope_covariance": _slope_covariance_payload(region.slope_covariance),
        "spot_slopes": [_spot_slope_payload(item) for item in region.spot_slopes],
        "summaries": _encode_value(dict(region.summaries)),
        "voltage_matrices": [_matrix_payload(item) for item in region.voltage_matrices],
    }

def _cn_result_payload(result: AnalysisResult) -> dict[str, JsonValue]:
    if not isinstance(result, AnalysisResult):
        _fail("CN result", "must be an AnalysisResult")
    if result.draft is not None or not isinstance(result.plan, ResolvedAnalysisPlan):
        _fail("CN result", "must contain a resolved plan and no draft")
    if len(result.plan.selected_regions) != 1 or len(result.region_results) != 1:
        _fail("CN result", "must contain exactly one selected resolved region")
    if result.gallery_result is not None:
        _fail("CN result.gallery_result", "rendered gallery objects are outside numerical evidence")
    if result.voltage_independent_results or result.voltage_independent_finalized:
        _fail("CN result", "cannot mix resolved CN with voltage-independent fallback evidence")
    return {
        "diagnostics": _encode_value(dict(result.diagnostics)),
        "draft": None,
        "gallery_result": None,
        "plan": analysis_plan_to_dict(result.plan),
        "raw_records": [_record_payload(item) for item in result.raw_records],
        "records": [_record_payload(item) for item in result.records],
        "regions": [_region_payload(item, result.plan) for item in result.region_results],
        "source_records": [_record_payload(item) for item in result.source_records],
        "voltage_independent_finalized": False,
        "voltage_independent_results": [],
    }

def encode_cn_result(result: AnalysisResult) -> bytes:
    """Encode a complete resolved coupled CN result without recomputation."""
    return canonical_json_bytes({"result": _cn_result_payload(result), "schema_version": _CN_SCHEMA})

def _resolved_plan(value: JsonValue, location: str) -> ResolvedAnalysisPlan:
    if not isinstance(value, Mapping):
        _fail(location, "must be an analysis plan object")
    stored_hash = value.get("content_sha256")
    try:
        restored = analysis_plan_from_dict(value)
    except (TypeError, ValueError) as exc:
        _fail(location, f"cannot restore a current resolved plan: {exc}")
    if not isinstance(restored, ResolvedAnalysisPlan):
        _fail(location, "restored as a draft rather than a resolved plan")
    if restored.content_sha256 != stored_hash:
        _fail(location, "content hash changed during restoration")
    if canonical_json_bytes(analysis_plan_to_dict(restored)) != canonical_json_bytes(value):
        _fail(location, "restored plan differs from stored plan evidence")
    return restored

def _region_from_payload(
    value: JsonValue,
    location: str,
    plan: ResolvedAnalysisPlan,
) -> RegionAnalysisResult:
    names = {
        "aggregate_slopes", "final_fit_provenance", "fits", "region_id", "slope_covariance",
        "spot_slopes", "summaries", "voltage_matrices",
    }
    data = _closed(value, location, names)
    region_id = _string(data["region_id"], f"{location}.region_id") or ""
    regions = [item for item in plan.selected_regions if item.region_id == region_id]
    recommendations = [item for item in plan.recommendations if item.region_id == region_id]
    decisions = [item for item in plan.final_decisions if item.region_id == region_id]
    if len(regions) != 1 or len(recommendations) != 1 or len(decisions) != 1:
        _fail(location, "region identity is not uniquely present in the resolved plan")
    summaries = _decode_value(data["summaries"], f"{location}.summaries")
    if not isinstance(summaries, dict):
        _fail(f"{location}.summaries", "must decode to a mapping")
    result = RegionAnalysisResult(
        region=regions[0],
        recommendation=recommendations[0],
        final_decision=decisions[0],
        fits=tuple(
            _fit_result_from_payload(item, f"{location}.fits[{index}]")
            for index, item in enumerate(_sequence(data["fits"], f"{location}.fits"))
        ),
        summaries=summaries,
        voltage_matrices=tuple(
            _matrix_from_payload(item, f"{location}.voltage_matrices[{index}]")
            for index, item in enumerate(_sequence(data["voltage_matrices"], f"{location}.voltage_matrices"))
        ),
        spot_slopes=tuple(
            _spot_slope_from_payload(item, f"{location}.spot_slopes[{index}]")
            for index, item in enumerate(_sequence(data["spot_slopes"], f"{location}.spot_slopes"))
        ),
        slope_covariance=_slope_covariance_from_payload(data["slope_covariance"], f"{location}.slope_covariance"),
        aggregate_slopes=tuple(
            _aggregate_from_payload(item, f"{location}.aggregate_slopes[{index}]")
            for index, item in enumerate(_sequence(data["aggregate_slopes"], f"{location}.aggregate_slopes"))
        ),
        final_fit_provenance=tuple(
            _provenance_from_payload(item, f"{location}.final_fit_provenance[{index}]")
            for index, item in enumerate(_sequence(data["final_fit_provenance"], f"{location}.final_fit_provenance"))
        ),
    )
    matrix_ids = {matrix.matrix_id for matrix in result.voltage_matrices}
    if any(item.matrix_id not in matrix_ids for item in result.final_fit_provenance):
        _fail(f"{location}.final_fit_provenance", "references a matrix outside the region")
    if any(item.matrix_id not in matrix_ids for item in result.spot_slopes):
        _fail(f"{location}.spot_slopes", "references a matrix outside the region")
    _validate_region_evidence(result, location)
    return result

def decode_cn_result(payload: bytes) -> AnalysisResult:
    """Decode complete coupled CN evidence into an independently owned result."""
    envelope = _closed(
        _parse_canonical_json(payload, "CN evidence"),
        "CN evidence",
        {"result", "schema_version"},
    )
    if envelope["schema_version"] != _CN_SCHEMA:
        _fail("CN evidence.schema_version", "is unsupported")
    names = {
        "diagnostics", "draft", "gallery_result", "plan", "raw_records", "records",
        "regions", "source_records", "voltage_independent_finalized",
        "voltage_independent_results",
    }
    data = _closed(envelope["result"], "CN evidence.result", names)
    if data["draft"] is not None or data["gallery_result"] is not None:
        _fail("CN evidence.result", "resolved numerical evidence requires null draft and gallery_result")
    if _bool(data["voltage_independent_finalized"], "CN evidence.result.voltage_independent_finalized"):
        _fail("CN evidence.result.voltage_independent_finalized", "must be false")
    if _sequence(data["voltage_independent_results"], "CN evidence.result.voltage_independent_results"):
        _fail("CN evidence.result.voltage_independent_results", "must be empty")
    plan = _resolved_plan(data["plan"], "CN evidence.result.plan")
    if len(plan.selected_regions) != 1:
        _fail("CN evidence.result.plan", "must contain exactly one selected region")

    def records(field: str) -> tuple[SpectralRecord, ...]:
        return tuple(
            _record_from_payload(item, f"CN evidence.result.{field}[{index}]")
            for index, item in enumerate(_sequence(data[field], f"CN evidence.result.{field}"))
        )

    raw_records = records("raw_records")
    processed_records = records("records")
    source_records = records("source_records")
    raw_paths = tuple(item.filepath for item in raw_records)
    processed_paths = tuple(item.filepath for item in processed_records)
    if not raw_paths or len(set(raw_paths)) != len(raw_paths) or raw_paths != processed_paths:
        _fail("CN evidence.result.records", "raw and processed records must have the same unique ordered targets")
    regions = tuple(
        _region_from_payload(item, f"CN evidence.result.regions[{index}]", plan)
        for index, item in enumerate(_sequence(data["regions"], "CN evidence.result.regions"))
    )
    if len(regions) != 1 or regions[0].region.region_id != plan.selected_regions[0].region_id:
        _fail("CN evidence.result.regions", "must exactly cover the selected plan region")
    fit_paths = tuple(item.filepath for item in regions[0].fits)
    if len(set(fit_paths)) != len(fit_paths) or set(fit_paths) != set(processed_paths):
        _fail("CN evidence.result.regions[0].fits", "must cover every processed target exactly once")
    for matrix in regions[0].voltage_matrices:
        if any(row.record_id not in set(processed_paths) for row in matrix.rows):
            _fail("CN evidence.result.regions[0].voltage_matrices", "contains an unknown target")
    for provenance in regions[0].final_fit_provenance:
        if any(row_id[3] not in set(processed_paths) for row_id in provenance.objective_row_ids):
            _fail("CN evidence.result.regions[0].final_fit_provenance", "contains an unknown target")
    diagnostics = _decode_value(data["diagnostics"], "CN evidence.result.diagnostics")
    if not isinstance(diagnostics, dict):
        _fail("CN evidence.result.diagnostics", "must decode to a mapping")
    return AnalysisResult(
        records=processed_records,
        raw_records=raw_records,
        draft=None,
        plan=plan,
        region_results=regions,
        diagnostics=diagnostics,
        gallery_result=None,
        voltage_independent_results=(),
        voltage_independent_finalized=False,
        source_records=source_records,
    )
