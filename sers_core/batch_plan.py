"""Immutable, source-bound P0 CPA batch plan and per-band execution ledger."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .types import FrozenJsonMap, canonical_sha256, freeze_json_mapping

BatchUnitStatus = Literal[
    "not_run",
    "running",
    "completed_eligible",
    "completed_review_required",
    "failed",
    "cancelled",
]
GlobalDraftState = Literal["pending", "approved"]

_REASON_REQUIRED: frozenset[str] = frozenset({
    "not_run", "failed", "cancelled", "completed_review_required"
})
_TERMINAL: frozenset[str] = frozenset({
    "completed_eligible", "completed_review_required", "failed", "cancelled"
})
_ALL_STATUSES: frozenset[str] = frozenset({
    "not_run", "running", "completed_eligible",
    "completed_review_required", "failed", "cancelled",
})
_REQUIRED_APPROVALS: tuple[str, ...] = (
    "candidate_model", "review", "roles", "source",
)


def _validate_status_reason(context: str, status: str, reason: str | None) -> None:
    if status not in _ALL_STATUSES:
        raise ValueError(
            f"{context}: invalid status {status!r}; must be one of {sorted(_ALL_STATUSES)}"
        )
    if status in _REASON_REQUIRED and not (reason and reason.strip()):
        raise ValueError(
            f"{context}: reason must be a non-empty string when status is {status!r}"
        )


def _json_value(value: Any) -> Any:
    """Project JSON projection used before freezing metadata/settings snapshots."""
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _frozen_mapping(value: Mapping[str, Any] | FrozenJsonMap | None) -> FrozenJsonMap:
    if not value:
        return freeze_json_mapping({})
    return freeze_json_mapping(_json_value(dict(value)))


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_path(path: str) -> str:
    return str(Path(path).expanduser().resolve(strict=True))


def _target_id(path: str) -> str:
    # Deliberately independent of gate partition, settings and mutable file bytes.
    normalized = _canonical_path(path).replace("\\", "/").casefold()
    return f"target-{canonical_sha256({'source_path': normalized})[:20]}"


@dataclass(frozen=True, slots=True)
class BatchPlanSource:
    """One admitted source and its gate-time provenance snapshot."""

    source_path: str
    permitted_unconfirmed: bool
    unconfirmed_fields: tuple[str, ...]
    metadata: FrozenJsonMap = field(default_factory=lambda: freeze_json_mapping({}))
    not_run_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", _canonical_path(self.source_path))
        object.__setattr__(self, "unconfirmed_fields", tuple(self.unconfirmed_fields))
        metadata = self.metadata
        if isinstance(metadata, Mapping):
            metadata = _frozen_mapping(metadata)
        object.__setattr__(self, "metadata", metadata)
        if self.not_run_reason is not None and not self.not_run_reason.strip():
            raise ValueError("BatchPlanSource.not_run_reason must be non-empty when supplied.")


@dataclass(frozen=True, slots=True)
class BatchExclusion:
    source_path: str
    reason: str

    def __post_init__(self) -> None:
        if not self.source_path or not self.reason.strip():
            raise ValueError("Batch exclusions require a path and reason.")


@dataclass(frozen=True, slots=True)
class BandLedgerEntry:
    band: str
    status: BatchUnitStatus
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.band:
            raise ValueError("BandLedgerEntry.band must be non-empty.")
        _validate_status_reason(f"BandLedgerEntry({self.band!r})", self.status, self.reason)


@dataclass(frozen=True, slots=True)
class RecordLedgerEntry:
    target_id: str
    source_path: str
    source_sha256: str
    status: BatchUnitStatus
    reason: str | None
    bands: tuple[BandLedgerEntry, ...]
    permitted_unconfirmed: bool
    unconfirmed_fields: tuple[str, ...]
    global_eligible: bool | None
    user_reviewed: bool
    exportable: bool
    metadata: FrozenJsonMap = field(default_factory=lambda: freeze_json_mapping({}))

    def __post_init__(self) -> None:
        _validate_status_reason(f"RecordLedgerEntry({self.target_id!r})", self.status, self.reason)
        if not self.target_id or not self.source_path or len(self.source_sha256) != 64:
            raise ValueError("Record ledger entries require target, source and SHA-256 identities.")
        if len({band.band for band in self.bands}) != len(self.bands):
            raise ValueError("Record ledger entries cannot contain duplicate bands.")
        object.__setattr__(self, "bands", tuple(self.bands))
        object.__setattr__(self, "unconfirmed_fields", tuple(self.unconfirmed_fields))
        metadata = self.metadata
        if isinstance(metadata, Mapping):
            metadata = _frozen_mapping(metadata)
        object.__setattr__(self, "metadata", metadata)

    @property
    def independent_complete(self) -> bool:
        return (
            any(band.status in {"completed_eligible", "completed_review_required"}
                for band in self.bands)
            or (not self.bands and self.status in {
                "completed_eligible", "completed_review_required"
            })
        )


def _record_lifecycle(
    record: RecordLedgerEntry,
    bands: tuple[BandLedgerEntry, ...],
) -> tuple[BatchUnitStatus, str | None]:
    running = next((item for item in bands if item.status == "running"), None)
    if running is not None:
        return "running", None
    review = next((item for item in bands if item.status == "completed_review_required"), None)
    if review is not None:
        return "completed_review_required", review.reason
    if any(item.status == "completed_eligible" for item in bands):
        return "completed_eligible", None
    failed = next((item for item in bands if item.status == "failed"), None)
    if failed is not None:
        return "failed", failed.reason
    cancelled = next((item for item in bands if item.status == "cancelled"), None)
    if cancelled is not None:
        return "cancelled", cancelled.reason
    reason = record.reason or next((item.reason for item in bands if item.reason), "batch_not_started")
    return "not_run", reason


def _manifest_sha256(records: tuple[RecordLedgerEntry, ...]) -> str:
    return canonical_sha256([
        {
            "target_id": record.target_id,
            "path": record.source_path,
            "sha256": record.source_sha256,
            "metadata": record.metadata,
            "unconfirmed_fields": record.unconfirmed_fields,
        }
        for record in records
    ])


def _plan_id(
    source_manifest_sha256: str,
    settings_sha256: str,
    seed: int,
    revision: str,
    approvals: tuple[tuple[str, bool], ...],
    unconfirmed_analysis_permitted: bool,
    *,
    selected_bands: tuple[str, ...] = ("CC", "CN"),
    settings: FrozenJsonMap = (),
    run_spec_sha256: str | None = None,
    staged_plan_sha256: str | None = None,
    exclusions: tuple[BatchExclusion, ...] = (),
) -> str:
    return canonical_sha256({
        "source_manifest_sha256": source_manifest_sha256,
        "settings_sha256": settings_sha256,
        "settings": settings,
        "selected_bands": selected_bands,
        "seed": seed,
        "revision": revision,
        "approvals": {key: value for key, value in approvals},
        "unconfirmed_analysis_permitted": unconfirmed_analysis_permitted,
        "run_spec_sha256": run_spec_sha256,
        "staged_plan_sha256": staged_plan_sha256,
        "exclusions": [
            {"source_path": item.source_path, "reason": item.reason}
            for item in exclusions
        ],
    })


@dataclass(frozen=True, slots=True)
class FrozenBatchPlan:
    plan_id: str
    source_manifest_sha256: str
    settings_sha256: str
    seed: int
    revision: str
    approvals: tuple[tuple[str, bool], ...]
    unconfirmed_analysis_permitted: bool
    records: tuple[RecordLedgerEntry, ...]
    result_sha256: str | None = None
    settings: FrozenJsonMap = field(default_factory=lambda: freeze_json_mapping({}))
    selected_bands: tuple[str, ...] = ("CC", "CN")
    run_spec: FrozenJsonMap = field(default_factory=lambda: freeze_json_mapping({}))
    run_spec_sha256: str | None = None
    staged_plan_sha256: str | None = None
    exclusions: tuple[BatchExclusion, ...] = ()

    def published_view(self) -> tuple[RecordLedgerEntry, ...]:
        return tuple(record for record in self.records if record.status in _TERMINAL)

    def independent_results_view(self) -> tuple[RecordLedgerEntry, ...]:
        return tuple(record for record in self.records if record.independent_complete)

    def independent_exportable_view(self) -> tuple[RecordLedgerEntry, ...]:
        return tuple(
            record for record in self.records
            if record.independent_complete and record.exportable
        )

    def verify_sources_current(self) -> None:
        for record in self.records:
            try:
                current = _file_sha256(record.source_path)
            except OSError as exc:
                raise ValueError(
                    f"Batch source became stale or unavailable: {record.source_path}"
                ) from exc
            if current != record.source_sha256:
                raise ValueError(f"Batch source changed after plan freeze: {record.source_path}")

    def _find_record(self, target_id: str) -> RecordLedgerEntry:
        for record in self.records:
            if record.target_id == target_id:
                return record
        raise KeyError(f"Record {target_id!r} not found in plan")

    def _find_band(self, target_id: str, band: str) -> BandLedgerEntry:
        record = self._find_record(target_id)
        for item in record.bands:
            if item.band == band:
                return item
        raise KeyError(f"Band {band!r} not found in record {target_id!r}")

    def _with_band(
        self, target_id: str, band: str, new_entry: BandLedgerEntry
    ) -> "FrozenBatchPlan":
        records: list[RecordLedgerEntry] = []
        for record in self.records:
            if record.target_id != target_id:
                records.append(record)
                continue
            bands = tuple(new_entry if item.band == band else item for item in record.bands)
            status, reason = _record_lifecycle(record, bands)
            records.append(replace(record, bands=bands, status=status, reason=reason))
        return replace(self, records=tuple(records))

    def with_record_outcome(
        self,
        target_id: str,
        *,
        global_eligible: bool | None,
        user_reviewed: bool | None = None,
        exportable: bool | None = None,
    ) -> "FrozenBatchPlan":
        records = tuple(
            replace(
                record,
                global_eligible=global_eligible,
                user_reviewed=(record.user_reviewed if user_reviewed is None else user_reviewed),
                exportable=(record.exportable if exportable is None else exportable),
            ) if record.target_id == target_id else record
            for record in self.records
        )
        if records == self.records and not any(r.target_id == target_id for r in self.records):
            raise KeyError(f"Record {target_id!r} not found in plan")
        return replace(self, records=records)

    def _guard_terminal(self, target_id: str, band: str) -> None:
        existing = self._find_band(target_id, band)
        if existing.status in _TERMINAL:
            raise ValueError(
                f"Cannot overwrite terminal status {existing.status!r} for "
                f"{target_id!r}/{band!r}"
            )

    def _guard_execution(self, target_id: str, band: str) -> None:
        record = self._find_record(target_id)
        approvals = dict(self.approvals)
        missing = [name for name in _REQUIRED_APPROVALS if approvals.get(name) is not True]
        if missing:
            raise ValueError("Missing required approvals: " + ", ".join(missing))
        if record.unconfirmed_fields and not (
            record.permitted_unconfirmed and self.unconfirmed_analysis_permitted
        ):
            from .io import UNCONFIRMED_ANALYSIS_PERMISSION_LABEL

            raise ValueError(
                f"Unconfirmed metadata requires explicit permission "
                f"'{UNCONFIRMED_ANALYSIS_PERMISSION_LABEL}'."
            )
        if band == "CN" and self.staged_plan_sha256 is None:
            raise ValueError("CN execution requires an existing resolved staged review and decision.")

    def mark_running(self, target_id: str, band: str) -> "FrozenBatchPlan":
        self._guard_terminal(target_id, band)
        self._guard_execution(target_id, band)
        return self._with_band(
            target_id, band, BandLedgerEntry(band=band, status="running")
        )

    def mark_completed_eligible(self, target_id: str, band: str) -> "FrozenBatchPlan":
        self._guard_terminal(target_id, band)
        return self._with_band(
            target_id, band, BandLedgerEntry(band=band, status="completed_eligible")
        )

    def mark_completed_review_required(
        self, target_id: str, band: str, reason: str
    ) -> "FrozenBatchPlan":
        self._guard_terminal(target_id, band)
        return self._with_band(
            target_id,
            band,
            BandLedgerEntry(band=band, status="completed_review_required", reason=reason),
        )

    def mark_failed(self, target_id: str, band: str, reason: str) -> "FrozenBatchPlan":
        self._guard_terminal(target_id, band)
        return self._with_band(
            target_id, band, BandLedgerEntry(band=band, status="failed", reason=reason)
        )

    def mark_cancelled(self, target_id: str, band: str, reason: str) -> "FrozenBatchPlan":
        self._guard_terminal(target_id, band)
        return self._with_band(
            target_id, band, BandLedgerEntry(band=band, status="cancelled", reason=reason)
        )


def _legacy_sources(
    eligible_sources: Sequence[tuple[Any, ...]],
    not_run_sources: Sequence[tuple[Any, ...]],
) -> tuple[BatchPlanSource, ...]:
    sources: list[BatchPlanSource] = []
    for item in eligible_sources:
        if len(item) not in {3, 4}:
            raise ValueError("eligible_sources entries require path, permission and fields.")
        path, permitted, fields = item[:3]
        metadata = item[3] if len(item) == 4 else {}
        sources.append(BatchPlanSource(
            source_path=str(path),
            permitted_unconfirmed=bool(permitted),
            unconfirmed_fields=tuple(fields),
            metadata=_frozen_mapping(metadata),
        ))
    for item in not_run_sources:
        if len(item) not in {2, 4}:
            raise ValueError("not_run_sources entries require path and reason.")
        path, reason = item[:2]
        fields = tuple(item[2]) if len(item) == 4 else ()
        metadata = item[3] if len(item) == 4 else {}
        sources.append(BatchPlanSource(
            source_path=str(path),
            permitted_unconfirmed=False,
            unconfirmed_fields=fields,
            metadata=_frozen_mapping(metadata),
            not_run_reason=str(reason),
        ))
    return tuple(sources)


def freeze_batch_plan(
    *,
    eligible_sources: Sequence[tuple[Any, ...]] = (),
    not_run_sources: Sequence[tuple[Any, ...]] = (),
    sources: Sequence[BatchPlanSource] | None = None,
    settings_sha256: str,
    seed: int,
    revision: str,
    approvals: Mapping[str, bool],
    unconfirmed_analysis_permitted: bool,
    bands: tuple[str, ...] = ("CC", "CN"),
    settings: Mapping[str, Any] | FrozenJsonMap | None = None,
    run_spec: Mapping[str, Any] | FrozenJsonMap | None = None,
    staged_plan_sha256: str | None = None,
    exclusions: Sequence[BatchExclusion] = (),
    band_not_run_reasons: Mapping[str, str] | None = None,
) -> FrozenBatchPlan:
    """Freeze gate, engine, run-spec, metadata and approval snapshots into one plan."""
    if sources is not None and (eligible_sources or not_run_sources):
        raise ValueError("Use sources or legacy eligible/not_run lists, not both.")
    normalized_sources = tuple(sources) if sources is not None else _legacy_sources(
        eligible_sources, not_run_sources
    )
    if not normalized_sources:
        raise ValueError("A batch plan requires at least one admitted source.")
    selected_bands = tuple(str(band).upper() for band in bands)
    if not selected_bands or len(set(selected_bands)) != len(selected_bands):
        raise ValueError("Select one or more unique batch bands.")
    if any(band not in {"CC", "CN"} for band in selected_bands):
        raise ValueError("P0 batch bands are CC and CN.")
    normalized_band_reasons = {
        str(band).upper(): reason
        for band, reason in (band_not_run_reasons or {}).items()
    }
    if any(band not in selected_bands for band in normalized_band_reasons):
        raise ValueError("Band not-run reasons must name a selected band.")
    if any(not isinstance(reason, str) or not reason.strip()
           for reason in normalized_band_reasons.values()):
        raise ValueError("Band not-run reasons must be non-empty strings.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not revision.strip():
        raise ValueError("revision must be non-empty.")

    ordered = sorted(normalized_sources, key=lambda item: item.source_path.casefold())
    if len({item.source_path.casefold() for item in ordered}) != len(ordered):
        raise ValueError("Batch sources must be unique.")
    records: list[RecordLedgerEntry] = []
    for source in ordered:
        source_sha = _file_sha256(source.source_path)
        blocked = source.not_run_reason is not None
        band_entries = tuple(
            BandLedgerEntry(
                band=band,
                status="not_run",
                reason=(
                    source.not_run_reason
                    if blocked
                    else normalized_band_reasons.get(
                        band,
                        "cn_staged_approval_required"
                        if band == "CN" and staged_plan_sha256 is None
                        else "batch_not_started",
                    )
                ),
            )
            for band in selected_bands
        )
        reason = source.not_run_reason if blocked else "batch_not_started"
        records.append(RecordLedgerEntry(
            target_id=_target_id(source.source_path),
            source_path=source.source_path,
            source_sha256=source_sha,
            status="not_run",
            reason=reason,
            bands=band_entries,
            permitted_unconfirmed=source.permitted_unconfirmed,
            unconfirmed_fields=source.unconfirmed_fields,
            global_eligible=None,
            user_reviewed=False,
            exportable=False,
            metadata=source.metadata,
        ))

    records_tuple = tuple(records)
    manifest_sha = _manifest_sha256(records_tuple)
    frozen_approvals = tuple(sorted((str(key), bool(value)) for key, value in approvals.items()))
    frozen_settings = _frozen_mapping(settings)
    frozen_run_spec = _frozen_mapping(run_spec)
    run_spec_sha = canonical_sha256(frozen_run_spec) if frozen_run_spec else None
    frozen_exclusions = tuple(exclusions)
    plan_id = _plan_id(
        manifest_sha,
        settings_sha256,
        seed,
        revision,
        frozen_approvals,
        unconfirmed_analysis_permitted,
        selected_bands=selected_bands,
        settings=frozen_settings,
        run_spec_sha256=run_spec_sha,
        staged_plan_sha256=staged_plan_sha256,
        exclusions=frozen_exclusions,
    )
    return FrozenBatchPlan(
        plan_id=plan_id,
        source_manifest_sha256=manifest_sha,
        settings_sha256=settings_sha256,
        seed=seed,
        revision=revision,
        approvals=frozen_approvals,
        unconfirmed_analysis_permitted=unconfirmed_analysis_permitted,
        records=records_tuple,
        settings=frozen_settings,
        selected_bands=selected_bands,
        run_spec=frozen_run_spec,
        run_spec_sha256=run_spec_sha,
        staged_plan_sha256=staged_plan_sha256,
        exclusions=frozen_exclusions,
    )
