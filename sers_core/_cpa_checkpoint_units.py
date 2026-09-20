"""Closed checkpoint unit metadata and cross-binding validation."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, assert_never

from ._cpa_evidence_schema import JsonValue, _closed, _fail, _frozen_map, _int, _plain_frozen, _sequence
from .batch_plan import FrozenBatchPlan, RecordLedgerEntry
from .cpa_batch_evidence import CPAExecutionSpec, CPAUnitIdentity, CompletedCPAUnit
from .scenarios import analysis_plan_to_dict
from .types import canonical_json_bytes, canonical_sha256
from ._cpa_checkpoint_schema import ParsedHeader
from ._cpa_checkpoint_schema import digest, text
from ._cpa_checkpoint_unit_bands import UnitRecordBinding, validate_cc_unit
from ._cpa_checkpoint_unit_cn import validate_cn_unit


_DEPENDENCY_FIELDS: Final = {
    "source_path", "source_sha256", "acquisition", "metadata",
    "unconfirmed_fields", "native_length", "ancillary_bindings",
}
_ACQUISITION_FIELDS: Final = {
    "target_id", "source_path", "voltage", "voltage_kind",
    "is_voltage_applied", "condition_reason", "suffix", "spot_folder",
    "spot_letter", "qualified_spot_id", "cohort_id", "timestamp",
    "metadata_sha256", "native_x_sha256", "native_x_shape",
    "native_y_sha256", "native_y_shape", "native_xy_sha256",
    "native_xy_shape",
}


def unit_metadata(unit: CompletedCPAUnit) -> Mapping[str, JsonValue]:
    identity = unit.identity
    return {
        "identity": {
            "kind": identity.kind,
            "target_ids": identity.target_ids,
            "dependency_manifest": _plain_frozen(identity.dependency_manifest),
            "execution_sha256": identity.execution_sha256,
            "staged_plan_sha256": identity.staged_plan_sha256,
            "key": identity.key,
        },
        "outcome": unit.outcome,
        "evidence_sha256": unit.evidence_sha256,
        "origin": _plain_frozen(unit.origin),
    }


def _identity(value: JsonValue) -> CPAUnitIdentity:
    data = _closed(value, "checkpoint unit.identity", {
        "kind", "target_ids", "dependency_manifest", "execution_sha256",
        "staged_plan_sha256", "key",
    })
    raw_kind = text(data["kind"], "checkpoint unit.identity.kind")
    if raw_kind == "cc_record":
        kind: Literal["cc_record", "cn_resolved_group"] = "cc_record"
    elif raw_kind == "cn_resolved_group":
        kind = "cn_resolved_group"
    else:
        _fail("checkpoint unit.identity.kind", "is unsupported")
    targets = tuple(
        text(item, f"checkpoint unit.identity.target_ids[{index}]")
        for index, item in enumerate(
            _sequence(data["target_ids"], "checkpoint unit.identity.target_ids")
        )
    )
    staged = (
        None if data["staged_plan_sha256"] is None
        else digest(
            data["staged_plan_sha256"],
            "checkpoint unit.identity.staged_plan_sha256",
        )
    )
    return CPAUnitIdentity(
        kind=kind,
        target_ids=targets,
        dependency_manifest=_frozen_map(
            data["dependency_manifest"],
            "checkpoint unit.identity.dependency_manifest",
        ),
        execution_sha256=digest(
            data["execution_sha256"],
            "checkpoint unit.identity.execution_sha256",
        ),
        staged_plan_sha256=staged,
        key=digest(data["key"], "checkpoint unit.identity.key"),
    )


def _metadata(value: JsonValue) -> Mapping[str, JsonValue]:
    return _closed(value, "checkpoint unit", {
        "identity", "outcome", "evidence_sha256", "origin",
    })


def unit_key(value: JsonValue) -> str:
    return _identity(_metadata(value)["identity"]).key


def parse_unit(value: JsonValue, evidence: bytes) -> CompletedCPAUnit:
    data = _metadata(value)
    raw_outcome = text(data["outcome"], "checkpoint unit.outcome")
    if raw_outcome == "completed_eligible":
        outcome: Literal[
            "completed_eligible", "completed_review_required"
        ] = "completed_eligible"
    elif raw_outcome == "completed_review_required":
        outcome = "completed_review_required"
    else:
        _fail("checkpoint unit.outcome", "is not reusable")
    return CompletedCPAUnit(
        identity=_identity(data["identity"]),
        outcome=outcome,
        evidence_json=evidence,
        evidence_sha256=digest(
            data["evidence_sha256"],
            "checkpoint unit.evidence_sha256",
        ),
        origin=_frozen_map(data["origin"], "checkpoint unit.origin"),
    )


def _lexical(path: str) -> str:
    return path.replace("\\", "/").casefold()


def _source_bindings(
    header: ParsedHeader,
) -> dict[str, Mapping[str, JsonValue]]:
    payload = _plain_frozen(header.payload)
    result: dict[str, Mapping[str, JsonValue]] = {}
    for index, value in enumerate(
        _sequence(payload["source_bindings"], "header.source_bindings")
    ):
        binding = _closed(value, f"header.source_bindings[{index}]", {
            "target_id", "dependency", "cc_input",
        })
        target = text(
            binding["target_id"],
            f"header.source_bindings[{index}].target_id",
        )
        if target in result:
            _fail("header.source_bindings", "contains duplicate targets")
        result[target] = binding
    if tuple(result) != tuple(row.target_id for row in header.ledger.records):
        _fail("header.source_bindings", "differs from origin-ledger order")
    return result


def _dependency_manifest(
    unit: CompletedCPAUnit,
) -> tuple[tuple[JsonValue, ...], JsonValue]:
    manifest = _closed(
        _plain_frozen(unit.identity.dependency_manifest),
        "unit dependency manifest",
        {"schema_version", "records", "resolved_plan"},
    )
    if manifest["schema_version"] != "sers-cpa-source-dependencies/v1":
        _fail("unit dependency manifest.schema_version", "is unsupported")
    return (
        _sequence(manifest["records"], "unit dependency manifest.records"),
        manifest["resolved_plan"],
    )


def _execution_spec(
    unit: CompletedCPAUnit,
    header: ParsedHeader,
) -> CPAExecutionSpec:
    band = "CC" if unit.identity.kind == "cc_record" else "CN"
    matches = tuple(spec for spec in header.specs if spec.band == band)
    if len(matches) != 1:
        _fail("unit execution specification", "is missing or duplicated")
    spec = matches[0]
    if (
        unit.identity.execution_sha256 != spec.execution_sha256
    ):
        _fail("unit execution specification", "differs from header bindings")
    return spec


def _validate_outcome(
    unit: CompletedCPAUnit,
    bindings: tuple[UnitRecordBinding, ...],
) -> None:
    band = "CC" if unit.identity.kind == "cc_record" else "CN"
    statuses: list[str] = []
    for binding in bindings:
        matches = tuple(
            entry for entry in binding.ledger.bands if entry.band == band
        )
        if len(matches) != 1 or matches[0].status not in {
            "completed_eligible", "completed_review_required",
        }:
            _fail("checkpoint unit reference", "does not attach to a completed band")
        statuses.append(matches[0].status)
    expected = (
        "completed_review_required"
        if "completed_review_required" in statuses
        else "completed_eligible"
    )
    if unit.outcome != expected:
        _fail("checkpoint unit.outcome", "differs from completed ledger outcomes")


def validate_unit(
    unit: CompletedCPAUnit,
    header: ParsedHeader,
    ledger: FrozenBatchPlan,
) -> None:
    dependencies, resolved_copy = _dependency_manifest(unit)
    if len(dependencies) != len(unit.identity.target_ids):
        _fail("unit dependency manifest.records", "differs from identity membership")
    rows = {row.target_id: row for row in ledger.records}
    if len(rows) != len(ledger.records):
        _fail("checkpoint ledger.records", "contains duplicate targets")
    targets = unit.identity.target_ids
    if unit.identity.kind == "cn_resolved_group" and set(targets) != set(rows):
        _fail("CN unit membership", "must cover the complete selected cohort")
    header_bindings = _source_bindings(header)
    bound: list[UnitRecordBinding] = []
    paths: set[str] = set()
    for target, dependency_value in zip(targets, dependencies, strict=True):
        if target not in rows or target not in header_bindings:
            _fail("unit identity.target_ids", "contains a target outside the header")
        header_binding = header_bindings[target]
        if canonical_json_bytes(dependency_value) != canonical_json_bytes(
            header_binding["dependency"]
        ):
            _fail(f"unit dependency {target}", "differs from its header copy")
        dependency = _closed(dependency_value, f"unit dependency {target}", _DEPENDENCY_FIELDS)
        acquisition = _closed(dependency["acquisition"], f"unit acquisition {target}", _ACQUISITION_FIELDS)
        path = _lexical(text(
            dependency["source_path"],
            f"unit dependency {target}.source_path",
        ))
        if path in paths:
            _fail("unit dependency manifest.records", "contains duplicate source paths")
        paths.add(path)
        bound.append(UnitRecordBinding(
            target,
            rows[target],
            dependency,
            acquisition,
            header_binding["cc_input"],
        ))
    bindings = tuple(bound)
    spec = _execution_spec(unit, header)
    _validate_outcome(unit, bindings)
    if unit.identity.kind == "cc_record":
        if resolved_copy is not None or unit.identity.staged_plan_sha256 is not None:
            _fail("CC unit resolved plan", "must be absent")
        validate_cc_unit(unit, spec, bindings[0])
        return
    resolved = header.resolved_plan
    if resolved is None:
        _fail("CN unit resolved plan", "is missing from the header")
    plan_payload = analysis_plan_to_dict(resolved)
    effective = _closed(_plain_frozen(spec.effective_settings), "CN settings", {
        "schema_version", "analysis_config", "resolved_plan",
        "staged_plan_sha256", "input_policy",
    })
    if (
        canonical_json_bytes(resolved_copy) != canonical_json_bytes(plan_payload)
        or canonical_json_bytes(effective["resolved_plan"])
        != canonical_json_bytes(plan_payload)
        or unit.identity.staged_plan_sha256 != resolved.content_sha256
        or ledger.staged_plan_sha256 != resolved.content_sha256
        or header.ledger.staged_plan_sha256 != resolved.content_sha256
        or effective["staged_plan_sha256"] != resolved.content_sha256
    ):
        _fail("CN unit resolved plan", "has inconsistent independent copies")
    validate_cn_unit(unit, bindings, resolved)
