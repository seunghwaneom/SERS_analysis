"""Closed, reversible FrozenBatchPlan checkpoint projection."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Final

from ._cpa_checkpoint_schema import (
    digest, frozen, lexical_path,
    optional_digest, optional_text, strings, text,
)
from ._cpa_evidence_schema import (
    JsonValue, _bool, _closed, _fail, _int, _plain_frozen, _sequence,
)
from .batch_plan import (
    BandLedgerEntry, BatchExclusion, BatchUnitStatus, FrozenBatchPlan,
    RecordLedgerEntry, _manifest_sha256, _plan_id, _record_lifecycle,
)
from .types import FrozenJsonMap, canonical_sha256


_LEDGER_FIELDS: Final = {
    "plan_id", "source_manifest_sha256", "settings_sha256", "seed", "revision",
    "approvals", "unconfirmed_analysis_permitted", "records", "result_sha256",
    "settings", "selected_bands", "run_spec", "run_spec_sha256",
    "staged_plan_sha256", "exclusions",
}
_RECORD_FIELDS: Final = {
    "target_id", "source_path", "source_sha256", "status", "reason", "bands",
    "permitted_unconfirmed", "unconfirmed_fields", "global_eligible",
    "user_reviewed", "exportable", "metadata",
}
_STATUSES: Final = {
    "not_run", "running", "completed_eligible", "completed_review_required",
    "failed", "cancelled",
}


def _status(value: JsonValue, location: str) -> BatchUnitStatus:
    result = text(value, location)
    if result not in _STATUSES:
        _fail(location, "is not a supported batch status")
    match result:
        case "not_run": return "not_run"
        case "running": return "running"
        case "completed_eligible": return "completed_eligible"
        case "completed_review_required": return "completed_review_required"
        case "failed": return "failed"
        case "cancelled": return "cancelled"
    _fail(location, "Unsupported batch status")


def _band(value: JsonValue, location: str) -> BandLedgerEntry:
    data = _closed(value, location, {"band", "status", "reason"})
    return BandLedgerEntry(
        text(data["band"], f"{location}.band"),
        _status(data["status"], f"{location}.status"),
        optional_text(data["reason"], f"{location}.reason"),
    )


def _record(
    value: JsonValue, location: str, selected_bands: tuple[str, ...],
) -> RecordLedgerEntry:
    data = _closed(value, location, _RECORD_FIELDS)
    bands = tuple(
        _band(item, f"{location}.bands[{index}]")
        for index, item in enumerate(_sequence(data["bands"], f"{location}.bands"))
    )
    if tuple(item.band for item in bands) != selected_bands:
        _fail(f"{location}.bands", "must exactly match selected_bands in order")
    unconfirmed = strings(data["unconfirmed_fields"], f"{location}.unconfirmed_fields")
    global_eligible = data["global_eligible"]
    if global_eligible is not None:
        global_eligible = _bool(global_eligible, f"{location}.global_eligible")
    record = RecordLedgerEntry(
        target_id=text(data["target_id"], f"{location}.target_id"),
        source_path=text(data["source_path"], f"{location}.source_path"),
        source_sha256=digest(data["source_sha256"], f"{location}.source_sha256"),
        status=_status(data["status"], f"{location}.status"),
        reason=optional_text(data["reason"], f"{location}.reason"),
        bands=bands,
        permitted_unconfirmed=_bool(
            data["permitted_unconfirmed"], f"{location}.permitted_unconfirmed",
        ),
        unconfirmed_fields=unconfirmed,
        global_eligible=global_eligible,
        user_reviewed=_bool(data["user_reviewed"], f"{location}.user_reviewed"),
        exportable=_bool(data["exportable"], f"{location}.exportable"),
        metadata=frozen(data["metadata"], f"{location}.metadata"),
    )
    expected_status, expected_reason = _record_lifecycle(record, bands)
    if (record.status, record.reason) != (expected_status, expected_reason):
        _fail(location, "record lifecycle does not agree with its band lifecycles")
    return record


def _approvals(value: JsonValue) -> tuple[tuple[str, bool], ...]:
    if not isinstance(value, Mapping):
        _fail("ledger.approvals", "must be an object")
    result = tuple(sorted(
        (
            text(key, "ledger.approvals key"),
            _bool(item, f"ledger.approvals.{key}"),
        )
        for key, item in value.items()
    ))
    if not result:
        _fail("ledger.approvals", "must not be empty")
    return result


def ledger_from_dict(value: JsonValue) -> FrozenBatchPlan:
    payload = frozen(value, "checkpoint ledger")
    data = _closed(_plain_frozen(payload), "checkpoint ledger", _LEDGER_FIELDS)
    selected_bands = strings(data["selected_bands"], "ledger.selected_bands")
    if not selected_bands or any(band not in {"CC", "CN"} for band in selected_bands):
        _fail("ledger.selected_bands", "must select CC and/or CN")
    records = tuple(
        _record(item, f"ledger.records[{index}]", selected_bands)
        for index, item in enumerate(_sequence(data["records"], "ledger.records"))
    )
    if not records:
        _fail("ledger.records", "must not be empty")
    targets = tuple(record.target_id for record in records)
    paths = tuple(lexical_path(record.source_path, "ledger record source_path") for record in records)
    if len(targets) != len(set(targets)) or len(paths) != len(set(paths)):
        _fail("ledger.records", "contains duplicate targets or source paths")
    exclusions = tuple(
        BatchExclusion(
            text(item_data["source_path"], f"ledger.exclusions[{index}].source_path"),
            text(item_data["reason"], f"ledger.exclusions[{index}].reason"),
        )
        for index, item in enumerate(_sequence(data["exclusions"], "ledger.exclusions"))
        for item_data in (
            _closed(item, f"ledger.exclusions[{index}]", {"source_path", "reason"}),
        )
    )
    excluded_paths = tuple(
        lexical_path(item.source_path, "ledger exclusion source_path") for item in exclusions
    )
    if len(excluded_paths) != len(set(excluded_paths)) or set(paths) & set(excluded_paths):
        _fail("ledger.exclusions", "contains duplicate or selected source paths")
    settings = frozen(data["settings"], "ledger.settings")
    run_spec = frozen(data["run_spec"], "ledger.run_spec")
    run_spec_sha256 = optional_digest(data["run_spec_sha256"], "ledger.run_spec_sha256")
    expected_run_spec_sha256 = canonical_sha256(run_spec) if run_spec else None
    if run_spec_sha256 != expected_run_spec_sha256:
        _fail("ledger.run_spec_sha256", "does not match run_spec")
    if digest(data["source_manifest_sha256"], "ledger.source_manifest_sha256") != _manifest_sha256(records):
        _fail("ledger.source_manifest_sha256", "does not match records")
    plan = FrozenBatchPlan(
        plan_id=digest(data["plan_id"], "ledger.plan_id"),
        source_manifest_sha256=data["source_manifest_sha256"],
        settings_sha256=digest(data["settings_sha256"], "ledger.settings_sha256"),
        seed=_int(data["seed"], "ledger.seed", minimum=0),
        revision=text(data["revision"], "ledger.revision"),
        approvals=_approvals(data["approvals"]),
        unconfirmed_analysis_permitted=_bool(
            data["unconfirmed_analysis_permitted"],
            "ledger.unconfirmed_analysis_permitted",
        ),
        records=records,
        result_sha256=optional_digest(data["result_sha256"], "ledger.result_sha256"),
        settings=settings,
        selected_bands=selected_bands,
        run_spec=run_spec,
        run_spec_sha256=run_spec_sha256,
        staged_plan_sha256=optional_digest(
            data["staged_plan_sha256"], "ledger.staged_plan_sha256",
        ),
        exclusions=exclusions,
    )
    expected_plan_id = _plan_id(
        plan.source_manifest_sha256, plan.settings_sha256, plan.seed, plan.revision,
        plan.approvals, plan.unconfirmed_analysis_permitted,
        selected_bands=plan.selected_bands, settings=plan.settings,
        run_spec_sha256=plan.run_spec_sha256,
        staged_plan_sha256=plan.staged_plan_sha256, exclusions=plan.exclusions,
    )
    if plan.plan_id != expected_plan_id:
        _fail("ledger.plan_id", "does not match immutable plan bindings")
    return plan


def ledger_to_dict(plan: FrozenBatchPlan) -> Mapping[str, JsonValue]:
    if not isinstance(plan, FrozenBatchPlan):
        _fail("checkpoint ledger", "must be a FrozenBatchPlan")
    data = asdict(plan)
    data["approvals"] = dict(plan.approvals)
    data["settings"] = _plain_frozen(plan.settings)
    data["run_spec"] = _plain_frozen(plan.run_spec)
    for output, record in zip(data["records"], plan.records, strict=True):
        output["metadata"] = _plain_frozen(record.metadata)
    payload = frozen(data, "checkpoint ledger")
    plain = _plain_frozen(payload)
    if ledger_from_dict(plain) != plan:
        _fail("checkpoint ledger", "does not roundtrip exactly")
    return plain


def validate_ledger(origin: FrozenBatchPlan, current: FrozenBatchPlan) -> None:
    original = ledger_to_dict(origin)
    candidate = ledger_to_dict(current)
    for name in _LEDGER_FIELDS - {"records", "result_sha256"}:
        if original[name] != candidate[name]:
            _fail(f"ledger.{name}", "differs from the run origin")
    original_records = _sequence(original["records"], "origin ledger.records")
    current_records = _sequence(candidate["records"], "current ledger.records")
    if len(original_records) != len(current_records):
        _fail("ledger.records", "record coverage differs from the run origin")
    immutable = {
        "target_id", "source_path", "source_sha256", "permitted_unconfirmed",
        "unconfirmed_fields", "metadata",
    }
    for index, (left, right) in enumerate(zip(original_records, current_records, strict=True)):
        left_record = _closed(left, f"origin records[{index}]", _RECORD_FIELDS)
        right_record = _closed(right, f"current records[{index}]", _RECORD_FIELDS)
        if any(left_record[name] != right_record[name] for name in immutable):
            _fail(f"ledger.records[{index}]", "changes immutable source bindings")
        left_bands = tuple(item["band"] for item in left_record["bands"])
        right_bands = tuple(item["band"] for item in right_record["bands"])
        if left_bands != right_bands:
            _fail(f"ledger.records[{index}].bands", "changes immutable band identities")
