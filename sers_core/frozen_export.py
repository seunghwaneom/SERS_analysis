"""Frozen P0 export assembled only from already-published batch evidence."""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from ._atomic_publication import _atomic_rename_noreplace
from .batch_plan import FrozenBatchPlan, RecordLedgerEntry
from .io import P0_OUTPUT_MARKER
from .types import canonical_json_bytes, canonical_sha256


def _finite_or_none(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else None


def _array_to_tuple(values: Any) -> tuple[float | None, ...]:
    return tuple(_finite_or_none(value) for value in values)


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({
            str(key): _freeze_value(item)
            for key, item in value.items()
        })
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return _finite_or_none(value)


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        if all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return {item[0]: _thaw_value(item[1]) for item in value}
        return [_thaw_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class BandResultPayload:
    """Immutable native/model evidence for one completed record-band unit."""

    x: tuple[float | None, ...]
    raw_y: tuple[float | None, ...]
    fitted_y: tuple[float | None, ...]
    components: tuple[tuple[float | None, ...], ...]
    residuals: tuple[float | None, ...]
    scores: tuple[tuple[str, Any], ...]
    flags: tuple[str, ...]
    model_evidence: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    review_state: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    metadata: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    provenance: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if len(self.x) != len(self.raw_y):
            raise ValueError("Band result native x/raw_y arrays must have equal length.")
        if len(self.fitted_y) != len(self.residuals):
            raise ValueError("Band result fitted_y/residual arrays must have equal length.")
        if any(len(row) != len(self.fitted_y) for row in self.components):
            raise ValueError("Every component curve must match fitted_y length.")
        keys = tuple(key for key, _ in self.scores)
        if len(keys) != len(set(keys)):
            raise ValueError("Band result scores cannot contain duplicate model keys.")
        object.__setattr__(self, "flags", tuple(str(flag) for flag in self.flags))
        object.__setattr__(self, "model_evidence", _freeze_value(self.model_evidence))
        object.__setattr__(self, "review_state", _freeze_value(self.review_state))
        object.__setattr__(self, "metadata", _freeze_value(self.metadata))
        object.__setattr__(self, "provenance", _freeze_value(self.provenance))

    def as_dict(self) -> dict[str, Any]:
        return {
            "x": list(self.x),
            "raw_y": list(self.raw_y),
            "fitted_y": list(self.fitted_y),
            "components": [list(row) for row in self.components],
            "residuals": list(self.residuals),
            "scores": {key: _thaw_value(value) for key, value in self.scores},
            "flags": list(self.flags),
            "model_evidence": _thaw_value(self.model_evidence),
            "review_state": _thaw_value(self.review_state),
            "metadata": _thaw_value(self.metadata),
            "provenance": _thaw_value(self.provenance),
        }


def make_band_result_payload(
    *,
    x: Any,
    raw_y: Any,
    fitted_y: Any,
    components: Any,
    residuals: Any,
    scores: Mapping[str, Any] | None = None,
    flags: tuple[str, ...] = (),
    model_evidence: Mapping[str, Any] | None = None,
    review_state: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> BandResultPayload:
    component_rows = tuple(_array_to_tuple(row) for row in components)
    score_pairs = tuple(
        (str(key), _freeze_value(value))
        for key, value in (scores or {}).items()
    )
    return BandResultPayload(
        x=_array_to_tuple(x),
        raw_y=_array_to_tuple(raw_y),
        fitted_y=_array_to_tuple(fitted_y),
        components=component_rows,
        residuals=_array_to_tuple(residuals),
        scores=score_pairs,
        flags=tuple(flags),
        model_evidence=model_evidence or {},
        review_state=review_state or {},
        metadata=metadata or {},
        provenance=provenance or {},
    )


@dataclass(frozen=True, slots=True)
class FrozenExport:
    plan: FrozenBatchPlan
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...]
    log: tuple[str, ...]
    html: str
    result_sha256: str

    def source_manifest_sha256(self) -> str:
        return self.plan.source_manifest_sha256

    def settings_sha256(self) -> str:
        return self.plan.settings_sha256


def _record_to_ledger_entry(record: RecordLedgerEntry) -> dict[str, Any]:
    return {
        "target_id": record.target_id,
        "source_path": record.source_path,
        "source_sha256": record.source_sha256,
        "status": record.status,
        "status_reason": record.reason,
        "bands": [
            {"band": item.band, "status": item.status, "reason": item.reason}
            for item in record.bands
        ],
        "permitted_unconfirmed": record.permitted_unconfirmed,
        "unconfirmed_fields": list(record.unconfirmed_fields),
        "metadata": _thaw_value(record.metadata),
        "global_eligible": record.global_eligible,
        "user_reviewed": record.user_reviewed,
        "exportable": record.exportable,
    }


def _build_ledger(plan: FrozenBatchPlan) -> list[dict[str, Any]]:
    return [_record_to_ledger_entry(record) for record in plan.records]


def _results_projection(
    plan: FrozenBatchPlan,
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...],
) -> list[dict[str, Any]]:
    payload_index = {
        (target_id, band): payload
        for target_id, band, payload in band_results
    }
    return [
        {
            "target_id": record.target_id,
            "band": band.band,
            "band_status": band.status,
            "band_reason": band.reason,
            "payload": (
                payload_index[(record.target_id, band.band)].as_dict()
                if payload_index[(record.target_id, band.band)] is not None
                else None
            ),
        }
        for record in plan.records
        for band in record.bands
    ]


def assemble_frozen_export(
    plan: FrozenBatchPlan,
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...],
    log: tuple[str, ...],
    html: str,
) -> FrozenExport:
    if not isinstance(plan, FrozenBatchPlan):
        raise TypeError("plan must be a FrozenBatchPlan")
    if not isinstance(band_results, tuple):
        raise TypeError("band_results must be a tuple")
    if not isinstance(log, tuple) or any(not isinstance(line, str) for line in log):
        raise TypeError("log must be a tuple of strings")
    if not isinstance(html, str):
        raise TypeError("html must be a str")

    expected = tuple(
        (record.target_id, band.band)
        for record in plan.records
        for band in record.bands
    )
    actual: list[tuple[str, str]] = []
    payload_by_key: dict[tuple[str, str], BandResultPayload | None] = {}
    for item in band_results:
        if not isinstance(item, tuple) or len(item) != 3:
            raise TypeError("Each band result must be a (target_id, band, payload) tuple.")
        target_id, band, payload = item
        key = (target_id, band)
        if key in payload_by_key:
            raise ValueError(f"Duplicate band result payload: {target_id}/{band}")
        if payload is not None and not isinstance(payload, BandResultPayload):
            raise TypeError("Band result payloads must be BandResultPayload or None.")
        actual.append(key)
        payload_by_key[key] = payload
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected).difference(actual))
        extra = sorted(set(actual).difference(expected))
        raise ValueError(f"Band result coverage mismatch; missing={missing}, extra={extra}")

    for record in plan.records:
        for band in record.bands:
            payload = payload_by_key[(record.target_id, band.band)]
            completed = band.status in {
                "completed_eligible", "completed_review_required"
            }
            if completed and payload is None:
                raise ValueError(
                    f"Completed band is missing its payload: {record.target_id}/{band.band}"
                )
            if band.status in {"not_run", "running", "cancelled"} and payload is not None:
                raise ValueError(
                    f"Uncomputed band cannot carry a payload: {record.target_id}/{band.band}"
                )
            if band.status == "running":
                raise ValueError("A frozen export cannot contain running work units.")

    ordered_results = tuple(
        (target_id, band, payload_by_key[(target_id, band)])
        for target_id, band in expected
    )
    result_projection = _results_projection(plan, ordered_results)
    result_sha = sha256(canonical_json_bytes(result_projection)).hexdigest()
    return FrozenExport(
        plan=replace(plan, result_sha256=result_sha),
        band_results=ordered_results,
        log=log,
        html=html,
        result_sha256=result_sha,
    )


def _build_manifest(export: FrozenExport) -> dict[str, Any]:
    ledger_bytes = canonical_json_bytes(_build_ledger(export.plan))
    result_bytes = canonical_json_bytes(
        _results_projection(export.plan, export.band_results)
    )
    log_bytes = canonical_json_bytes(list(export.log))
    report_bytes = export.html.encode("utf-8")
    marker_bytes = (export.plan.plan_id + "\n").encode("ascii")
    return {
        "schema_version": "sers-p0-frozen-export/v1",
        "type": "sers-p0-frozen-export",
        "plan_id": export.plan.plan_id,
        "source_manifest_sha256": export.plan.source_manifest_sha256,
        "settings_sha256": export.plan.settings_sha256,
        "result_sha256": export.result_sha256,
        "seed": export.plan.seed,
        "revision": export.plan.revision,
        "approvals": {key: value for key, value in export.plan.approvals},
        "unconfirmed_analysis_permitted": export.plan.unconfirmed_analysis_permitted,
        "selected_bands": list(export.plan.selected_bands),
        "settings": _thaw_value(export.plan.settings),
        "run_spec": _thaw_value(export.plan.run_spec),
        "run_spec_sha256": export.plan.run_spec_sha256,
        "staged_plan_sha256": export.plan.staged_plan_sha256,
        "exclusions": [
            {"source_path": item.source_path, "reason": item.reason}
            for item in export.plan.exclusions
        ],
        "record_count": len(export.plan.records),
        "log_line_count": len(export.log),
        "asset_sha256": {
            "ledger.json": sha256(ledger_bytes).hexdigest(),
            "results.json": sha256(result_bytes).hexdigest(),
            "log.json": sha256(log_bytes).hexdigest(),
            "report.html": sha256(report_bytes).hexdigest(),
            P0_OUTPUT_MARKER: sha256(marker_bytes).hexdigest(),
        },
    }


def write_frozen_export(export: FrozenExport, dest: Path) -> Path:
    """Atomically publish a complete package to a destination that does not exist."""
    if not isinstance(export, FrozenExport):
        raise TypeError("export must be a FrozenExport")
    raw_destination = Path(dest).expanduser()
    if os.path.lexists(str(raw_destination)):
        raise FileExistsError(
            f"Frozen export destination already exists: {raw_destination}"
        )
    destination = raw_destination.resolve(strict=False)
    if os.path.lexists(str(destination)):
        raise FileExistsError(f"Frozen export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.staging-", dir=destination.parent
    ))
    try:
        (stage / "ledger.json").write_bytes(canonical_json_bytes(_build_ledger(export.plan)))
        (stage / "results.json").write_bytes(canonical_json_bytes(
            _results_projection(export.plan, export.band_results)
        ))
        (stage / "log.json").write_bytes(canonical_json_bytes(list(export.log)))
        (stage / "report.html").write_bytes(export.html.encode("utf-8"))
        (stage / P0_OUTPUT_MARKER).write_bytes((export.plan.plan_id + "\n").encode("ascii"))
        (stage / "manifest.json").write_bytes(canonical_json_bytes(_build_manifest(export)))
        _atomic_rename_noreplace(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return destination
