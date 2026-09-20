"""Model-scoped scalar extraction from retained CPA payloads."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
import json
import math
from typing import assert_never

from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_types import BoundRecord, ModelScope, ScalarEvidence, fail
from .batch_plan import FrozenBatchPlan
from .frozen_export import BandResultPayload
from .types import canonical_json_bytes, canonical_sha256, freeze_json_mapping


class _Band(StrEnum):
    CC = "CC"
    CN = "CN"


def _plain(value: JsonValue) -> JsonValue:
    return json.loads(canonical_json_bytes(value))


def _mapping(value: JsonValue, location: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        fail(f"{location} must be an object")
    return value


def _sequence(value: JsonValue, location: str) -> Sequence[JsonValue]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        fail(f"{location} must be an array")
    return value


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _roi(value: JsonValue, location: str) -> tuple[float, float]:
    values = _sequence(value, location)
    if len(values) != 2:
        fail(f"{location} must contain two values")
    low, high = _number(values[0]), _number(values[1])
    if low is None or high is None or low >= high:
        fail(f"{location} must be finite and increasing")
    return low, high


def _cc_scalars(
    target_id: str,
    fit: Mapping[str, JsonValue],
    completed: bool,
) -> tuple[ScalarEvidence, ...]:
    choice = _mapping(fit.get("choice"), f"{target_id}.CC.choice")
    family = choice.get("family")
    count = choice.get("component_count")
    if not isinstance(family, str) or not isinstance(count, int) or isinstance(count, bool) or count < 1:
        fail(f"{target_id}.CC.choice is malformed")
    processing = freeze_json_mapping({
        "baseline_degree": fit.get("baseline_degree"),
        "basis": fit.get("basis"),
    })
    likelihood_value = fit.get("likelihood")
    likelihood = likelihood_value if isinstance(likelihood_value, str) else None
    scope = ModelScope(
        "CC",
        family,
        count,
        _roi(fit.get("bounds_cm1"), f"{target_id}.CC.bounds_cm1"),
        processing,
        likelihood,
        "independent_record",
    )
    eligible = completed and fit.get("eligible") is True
    reason = None if eligible else "fit_not_eligible"
    rows: list[ScalarEvidence] = []
    centers = _sequence(fit.get("centers_cm1"), f"{target_id}.CC.centers_cm1")
    widths = _sequence(fit.get("fwhm_cm1"), f"{target_id}.CC.fwhm_cm1")
    heights = _sequence(fit.get("heights_counts"), f"{target_id}.CC.heights_counts")
    areas = _sequence(fit.get("component_areas"), f"{target_id}.CC.component_areas")
    if any(len(values) != count for values in (centers, widths, heights, areas)):
        fail(f"{target_id}.CC component scalar counts do not match the model")
    if count == 1:
        one_component = (
            ("effective_envelope_center_cm1", centers[0]),
            ("fwhm_cm1", widths[0]),
            ("height_counts", heights[0]),
            ("component_area_counts_cm1", areas[0]),
        )
        for observable, raw in one_component:
            value = _number(raw)
            rows.append(ScalarEvidence(
                target_id, scope, observable, None, value, eligible and value is not None,
                reason if value is not None else "retained_scalar_unavailable",
            ))
    else:
        for index in range(count):
            for observable, raw in (
                ("component_center_cm1", centers[index]),
                ("component_fwhm_cm1", widths[index]),
                ("component_height_counts", heights[index]),
                ("component_area_counts_cm1", areas[index]),
            ):
                value = _number(raw)
                rows.append(ScalarEvidence(
                    target_id, scope, observable, index, value,
                    eligible and value is not None,
                    reason if value is not None else "retained_scalar_unavailable",
                ))
    for observable in ("band_area", "band_centroid_cm1"):
        value = _number(fit.get(observable))
        rows.append(ScalarEvidence(
            target_id, scope, observable, None, value, eligible and value is not None,
            reason if value is not None else "retained_scalar_unavailable",
        ))
    return tuple(rows)


def _cn_scalars(
    target_id: str,
    fit: Mapping[str, JsonValue],
    completed: bool,
) -> tuple[ScalarEvidence, ...]:
    family = fit.get("model_family")
    components = _sequence(fit.get("components"), f"{target_id}.CN.components")
    strategy = fit.get("fit_strategy")
    if not isinstance(family, str) or not isinstance(strategy, str) or not components:
        fail(f"{target_id}.CN retained fit scope is malformed")
    processing = freeze_json_mapping({
        "background_method": fit.get("background_method"),
        "baseline_provenance": fit.get("baseline_provenance"),
    })
    likelihood_value = fit.get("likelihood")
    scope = ModelScope(
        "CN",
        family,
        len(components),
        _roi(fit.get("region_bounds_cm1"), f"{target_id}.CN.region_bounds_cm1"),
        processing,
        likelihood_value if isinstance(likelihood_value, str) else None,
        strategy,
    )
    eligible = completed and fit.get("success") is True and fit.get("error") is None
    reason = None if eligible else "fit_not_eligible"
    rows: list[ScalarEvidence] = []
    for index, raw_component in enumerate(components):
        component = _mapping(raw_component, f"{target_id}.CN.components[{index}]")
        names = (
            ("center_cm1" if len(components) == 1 else "component_center_cm1", "center_cm1"),
            ("fwhm_cm1" if len(components) == 1 else "component_fwhm_cm1", "fwhm_cm1"),
            ("height_counts" if len(components) == 1 else "component_height_counts", "height"),
        )
        for observable, field in names:
            value = _number(component.get(field))
            rows.append(ScalarEvidence(
                target_id,
                scope,
                observable,
                None if len(components) == 1 else index,
                value,
                eligible and value is not None,
                reason if value is not None else "retained_scalar_unavailable",
            ))
    return tuple(rows)


def collect_statistics_units(
    plan: FrozenBatchPlan,
    bound: tuple[BoundRecord, ...],
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...],
) -> tuple[tuple[JsonValue, ...], tuple[ScalarEvidence, ...]]:
    expected = tuple(
        (entry.target_id, band.band)
        for entry in plan.records
        for band in entry.bands
    )
    payloads: dict[tuple[str, str], BandResultPayload | None] = {}
    for target_id, band, payload in band_results:
        key = (target_id, band)
        if key in payloads:
            fail(f"Duplicate band result payload: {target_id}/{band}")
        if payload is not None and not isinstance(payload, BandResultPayload):
            fail("Band result payloads must be retained BandResultPayload values")
        payloads[key] = payload
    if set(payloads) != set(expected) or len(payloads) != len(expected):
        fail("Band result coverage mismatch")
    by_target = {item.target_id: item for item in bound}
    units: list[JsonValue] = []
    scalars: list[ScalarEvidence] = []
    for entry in plan.records:
        item = by_target[entry.target_id]
        for band in entry.bands:
            payload = payloads[(entry.target_id, band.band)]
            completed = band.status in {"completed_eligible", "completed_review_required"}
            if completed and payload is None:
                fail(f"Completed unit lacks retained payload: {entry.target_id}/{band.band}")
            if band.status in {"not_run", "running", "cancelled"} and payload is not None:
                fail(f"Uncomputed unit carries a payload: {entry.target_id}/{band.band}")
            evidence: JsonValue = {} if payload is None else _plain(payload.model_evidence)
            if payload is not None:
                evidence_map = _mapping(evidence, f"{entry.target_id}.{band.band}.model_evidence")
                try:
                    typed_band = _Band(band.band)
                except ValueError:
                    fail(f"Unsupported CPA band: {band.band}")
                match typed_band:
                    case _Band.CC:
                        fits = _sequence(evidence_map.get("fits"), f"{entry.target_id}.CC.fits")
                        for fit_index, raw_fit in enumerate(fits):
                            fit = _mapping(raw_fit, f"{entry.target_id}.CC.fits[{fit_index}]")
                            if fit.get("run_kind") == "primary":
                                scalars.extend(_cc_scalars(entry.target_id, fit, completed))
                    case _Band.CN:
                        scalars.extend(_cn_scalars(entry.target_id, evidence_map, completed))
                    case unreachable:
                        assert_never(unreachable)
            condition = None if item.condition is None else {
                "kind": item.condition[0],
                "applied": item.condition[1],
                "voltage": item.condition[2],
            }
            units.append({
                "target_id": entry.target_id,
                "band": band.band,
                "status": band.status,
                "reason": band.reason,
                "source_path": entry.source_path,
                "source_sha256": entry.source_sha256,
                "qualified_spot_id": item.spot_id,
                "condition": condition,
                "condition_reason": item.condition_reason,
                "permitted_unconfirmed": entry.permitted_unconfirmed,
                "unconfirmed_fields": list(entry.unconfirmed_fields),
                "metadata_sha256": canonical_sha256(item.record.metadata),
                "native_point_count": len(item.record.wavenumbers),
                "native_points_are_independent_acquisitions": False,
                "model_values": evidence,
                "scores": {} if payload is None else _plain(dict(payload.scores)),
                "flags": [] if payload is None else list(payload.flags),
                "review_state": {} if payload is None else _plain(payload.review_state),
                "cache_resume_provenance": {} if payload is None else _plain(payload.provenance),
                "result_payload_sha256": None if payload is None else canonical_sha256(payload.as_dict()),
            })
    return tuple(units), tuple(scalars)
