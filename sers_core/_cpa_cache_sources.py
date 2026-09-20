"""Authorized source snapshots for CPA numerical unit identities."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_bindings import _binding, _native_array
from ._cpa_statistics_types import fail
from .batch_plan import FrozenBatchPlan, RecordLedgerEntry, _file_sha256, _target_id
from .types import SpectralRecord, canonical_json_bytes, canonical_sha256

type SourceDependency = tuple[str, dict[str, JsonValue]]


@dataclass(frozen=True, slots=True)
class _Ancillary:
    path: Path
    field: str
    sha256: str
    byte_size: int
    payload: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _PreparedRecord:
    target_id: str
    source_path: Path
    source_sha256: str
    acquisition: dict[str, JsonValue]
    metadata: dict[str, JsonValue]
    unconfirmed_fields: tuple[str, ...]
    native_length: int
    ancillary: tuple[_Ancillary, ...]


@dataclass(frozen=True, slots=True)
class _Authority:
    plan: FrozenBatchPlan
    bindings: Mapping[str, JsonValue]
    root: Path
    excluded: frozenset[str]


def _plain_map(value: JsonValue, location: str) -> dict[str, JsonValue]:
    try:
        decoded = json.loads(canonical_json_bytes(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        fail(f"{location} must be finite canonical JSON: {exc}")
    if not isinstance(decoded, dict):
        fail(f"{location} must be a JSON object")
    return {str(key): item for key, item in decoded.items()}


def _resolve(path: str | Path, location: str, *, strict: bool) -> Path:
    try:
        return Path(path).expanduser().resolve(strict=strict)
    except (OSError, RuntimeError) as exc:
        fail(f"{location} is unavailable: {exc}")


def _path_id(path: Path) -> str:
    return path.as_posix().casefold()


def _sha(value: JsonValue, location: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        fail(f"{location} must be a full lowercase SHA-256 digest")
    return value


def _entry_for_path(
    plan: FrozenBatchPlan,
    physical_path: str,
) -> RecordLedgerEntry:
    matches = tuple(
        entry
        for entry in plan.records
        if _path_id(_resolve(entry.source_path, "plan source path", strict=False))
        == physical_path
    )
    if len(matches) != 1:
        fail("Requested source must have exactly one admitted plan record")
    return matches[0]


def _ancillary_bindings(
    metadata: Mapping[str, JsonValue],
    authority: _Authority,
    occupied: set[str],
) -> tuple[_Ancillary, ...]:
    values = metadata.get("ancillary_bindings", ())
    if (
        isinstance(values, (str, bytes, Mapping))
        or not isinstance(values, Sequence)
    ):
        fail("metadata.ancillary_bindings must be an ordered array")
    prepared: list[_Ancillary] = []
    fields: set[str] = set()
    for index, value in enumerate(values):
        location = f"metadata.ancillary_bindings[{index}]"
        if not isinstance(value, Mapping) or set(value) != {
            "field", "path", "sha256", "byte_size",
        }:
            fail(f"{location} must contain exactly field, path, sha256, byte_size")
        field = value["field"]
        raw_path = value["path"]
        byte_size = value["byte_size"]
        if not isinstance(field, str) or not field.strip() or field in fields:
            fail(f"{location}.field must be unique and nonblank")
        if not isinstance(raw_path, str) or not raw_path.strip():
            fail(f"{location}.path must be nonblank")
        if type(byte_size) is not int or byte_size < 0:
            fail(f"{location}.byte_size must be a nonnegative integer")
        path = _resolve(raw_path, f"{location}.path", strict=True)
        identity = _path_id(path)
        if not path.is_file() or not path.is_relative_to(authority.root):
            fail(f"{location}.path is not an authorized file under source_root")
        if identity in authority.excluded:
            fail(f"{location}.path collides with the exclusion ledger")
        if identity in occupied:
            fail("Requested source and ancillary physical paths must be unique")
        fields.add(field)
        occupied.add(identity)
        payload: dict[str, JsonValue] = {
            "field": field.strip(),
            "path": identity,
            "sha256": _sha(value["sha256"], f"{location}.sha256"),
            "byte_size": byte_size,
        }
        prepared.append(_Ancillary(
            path, field.strip(), payload["sha256"], byte_size, payload,
        ))
    return tuple(prepared)


def _prepare_record(
    authority: _Authority,
    record: SpectralRecord,
    occupied: set[str],
) -> _PreparedRecord:
    source_path = _resolve(record.filepath, "SpectralRecord.filepath", strict=True)
    physical_path = _path_id(source_path)
    if not source_path.is_file() or not source_path.is_relative_to(authority.root):
        fail("SpectralRecord.filepath is not an authorized file under source_root")
    if physical_path in authority.excluded:
        fail("Requested source collides with the exclusion ledger")
    if physical_path in occupied:
        fail("Requested source physical paths must be unique")
    occupied.add(physical_path)
    entry = _entry_for_path(authority.plan, physical_path)
    if entry.target_id != _target_id(str(source_path)):
        fail("Plan target ID does not match its stable physical source identity")
    _sha(entry.source_sha256, f"{entry.target_id}.source_sha256")

    native_x = _native_array(record.wavenumbers, f"{entry.target_id}.wavenumbers")
    native_y = _native_array(record.intensities, f"{entry.target_id}.intensities")
    if native_x.shape != native_y.shape or native_x.size < 2:
        fail(f"{entry.target_id} requires paired native arrays of length at least two")
    if np.unique(native_x).size != native_x.size:
        fail(f"{entry.target_id} native coordinates must be unique")
    metadata = _plain_map(record.metadata, f"{entry.target_id}.metadata")
    if canonical_sha256(entry.metadata) != canonical_sha256(metadata):
        fail(f"Stale plan metadata binding for {entry.target_id}")
    raw_unconfirmed = metadata.get("unconfirmed_fields", [])
    if not isinstance(raw_unconfirmed, list) or any(
        not isinstance(item, str) or not item.strip() for item in raw_unconfirmed
    ):
        fail(f"{entry.target_id}.metadata.unconfirmed_fields must be a string array")
    unconfirmed = tuple(raw_unconfirmed)
    if unconfirmed != entry.unconfirmed_fields:
        fail(f"Stale plan unconfirmed-field binding for {entry.target_id}")
    acquisition = _binding(record, entry.target_id)
    if acquisition["condition_reason"] is not None:
        fail(f"{entry.target_id} has invalid acquisition conditions")
    frozen_binding = authority.bindings.get(entry.target_id)
    if not isinstance(frozen_binding, Mapping):
        fail(f"Frozen acquisition binding is required for {entry.target_id}")
    if canonical_sha256(frozen_binding) != canonical_sha256(acquisition):
        fail(f"Stale acquisition binding for {entry.target_id}")
    ancillary = _ancillary_bindings(metadata, authority, occupied)
    return _PreparedRecord(
        entry.target_id,
        source_path,
        entry.source_sha256,
        acquisition,
        metadata,
        unconfirmed,
        int(native_x.size),
        ancillary,
    )


def source_dependencies(
    plan: FrozenBatchPlan,
    records: tuple[SpectralRecord, ...],
    *,
    source_root: Path,
) -> tuple[SourceDependency, ...]:
    """Authorize and recheck exactly the requested source dependency set."""
    root = _resolve(source_root, "source_root", strict=True)
    if not root.is_dir():
        fail("source_root must be an existing directory")
    targets = tuple(entry.target_id for entry in plan.records)
    plan_paths = tuple(
        _path_id(_resolve(entry.source_path, "plan source path", strict=False))
        for entry in plan.records
    )
    if len(targets) != len(set(targets)) or len(plan_paths) != len(set(plan_paths)):
        fail("Frozen plan cannot contain duplicate targets or physical source paths")
    settings = _plain_map(plan.settings, "plan.settings")
    bindings = settings.get("acquisition_bindings")
    if not isinstance(bindings, Mapping):
        fail("plan.settings.acquisition_bindings is required")
    excluded = frozenset(
        _path_id(_resolve(item.source_path, "exclusion path", strict=False))
        for item in plan.exclusions
    )
    authority = _Authority(plan, bindings, root, excluded)
    occupied: set[str] = set()
    prepared = tuple(
        _prepare_record(authority, record, occupied) for record in records
    )

    for item in prepared:
        try:
            current = _file_sha256(str(item.source_path))
        except OSError as exc:
            fail(f"Source became unavailable after preflight: {item.source_path}: {exc}")
        if current != item.source_sha256:
            fail(f"Source changed after intake freeze: {item.source_path}")
        for ancillary in item.ancillary:
            try:
                raw = ancillary.path.read_bytes()
            except OSError as exc:
                fail(f"Ancillary source became unavailable: {ancillary.field}: {exc}")
            if (
                len(raw) != ancillary.byte_size
                or sha256(raw).hexdigest() != ancillary.sha256
            ):
                fail(f"Ancillary source changed after intake freeze: {ancillary.field}")

    return tuple((item.target_id, {
        "source_path": _path_id(item.source_path),
        "source_sha256": item.source_sha256,
        "acquisition": item.acquisition,
        "metadata": item.metadata,
        "unconfirmed_fields": list(item.unconfirmed_fields),
        "native_length": item.native_length,
        "ancillary_bindings": [binding.payload for binding in item.ancillary],
    }) for item in prepared)
