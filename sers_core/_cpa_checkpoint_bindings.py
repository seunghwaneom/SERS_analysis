"""Closed historical source and acquisition bindings for checkpoints."""
from __future__ import annotations

from collections.abc import Mapping
from ._cpa_checkpoint_schema import digest, frozen, lexical_path, number, optional_digest, optional_text, strings, text
from ._cpa_evidence_schema import JsonValue, _bool, _closed, _fail, _int, _plain_frozen, _sequence
from ._cpa_statistics_bindings import _validate_source_admission
from .batch_plan import FrozenBatchPlan
from .types import FrozenJsonMap, canonical_sha256


def _ancillary_rows(
    value: JsonValue, location: str,
) -> tuple[tuple[str, str, str, int], ...]:
    rows: list[tuple[str, str, str, int]] = []
    for index, item in enumerate(_sequence(value, location)):
        item_location = f"{location}[{index}]"
        data = _closed(item, item_location, {"field", "path", "sha256", "byte_size"})
        rows.append((
            text(data["field"], f"{item_location}.field"),
            lexical_path(data["path"], f"{item_location}.path"),
            digest(data["sha256"], f"{item_location}.sha256"),
            _int(data["byte_size"], f"{item_location}.byte_size", minimum=0),
        ))
    if len({row[0] for row in rows}) != len(rows):
        _fail(location, "contains duplicate ancillary fields")
    if len({row[1] for row in rows}) != len(rows):
        _fail(location, "contains duplicate ancillary paths")
    return tuple(rows)


def _validate_acquisition(
    value: JsonValue,
    location: str,
    target_id: str,
    source_path: str,
    native_length: int,
    metadata: FrozenJsonMap,
) -> FrozenJsonMap:
    names = {
        "target_id", "source_path", "voltage", "voltage_kind",
        "is_voltage_applied", "condition_reason", "suffix", "spot_folder",
        "spot_letter", "qualified_spot_id", "cohort_id", "timestamp",
        "metadata_sha256", "native_x_sha256", "native_x_shape",
        "native_y_sha256", "native_y_shape", "native_xy_sha256",
        "native_xy_shape",
    }
    data = _closed(value, location, names)
    if text(data["target_id"], f"{location}.target_id") != target_id:
        _fail(f"{location}.target_id", "does not match its ledger record")
    if lexical_path(data["source_path"], f"{location}.source_path") != source_path:
        _fail(f"{location}.source_path", "does not match its dependency")
    number(data["voltage"], f"{location}.voltage")
    kind = text(data["voltage_kind"], f"{location}.voltage_kind")
    applied = _bool(data["is_voltage_applied"], f"{location}.is_voltage_applied")
    if kind not in {"applied", "ocv", "none", "unknown"} or applied != (kind == "applied"):
        _fail(location, "has inconsistent voltage condition fields")
    if data["condition_reason"] is not None:
        _fail(f"{location}.condition_reason", "must be null for admitted sources")
    _int(data["suffix"], f"{location}.suffix", minimum=0)
    for name in ("spot_folder", "qualified_spot_id", "cohort_id"):
        text(data[name], f"{location}.{name}")
    optional_text(data["spot_letter"], f"{location}.spot_letter")
    optional_text(data["timestamp"], f"{location}.timestamp")
    if digest(data["metadata_sha256"], f"{location}.metadata_sha256") != canonical_sha256(metadata):
        _fail(f"{location}.metadata_sha256", "does not match dependency metadata")
    for name in ("native_x_sha256", "native_y_sha256", "native_xy_sha256"):
        digest(data[name], f"{location}.{name}")
    for name, expected in (
        ("native_x_shape", (native_length,)),
        ("native_y_shape", (native_length,)),
        ("native_xy_shape", (native_length, 2)),
    ):
        shape = tuple(
            _int(item, f"{location}.{name}[{index}]", minimum=0)
            for index, item in enumerate(_sequence(data[name], f"{location}.{name}"))
        )
        if shape != expected:
            _fail(f"{location}.{name}", f"must be {expected}")
    return frozen(value, location)


def _cc_input(
    value: JsonValue, location: str, native_length: int, sensitivity: bool | None,
) -> None:
    if sensitivity is None:
        if value is not None:
            _fail(location, "must be null when CC is unselected")
        return
    data = _closed(
        value, location,
        {
            "native_sha256", "primary_sha256", "primary_length",
            "narrow_sha256", "narrow_length",
        },
    )
    digest(data["native_sha256"], f"{location}.native_sha256")
    digest(data["primary_sha256"], f"{location}.primary_sha256")
    primary_length = _int(data["primary_length"], f"{location}.primary_length", minimum=1)
    if primary_length > native_length:
        _fail(f"{location}.primary_length", "exceeds native_length")
    narrow_sha256 = optional_digest(data["narrow_sha256"], f"{location}.narrow_sha256")
    narrow_length = data["narrow_length"]
    if narrow_length is not None:
        narrow_length = _int(narrow_length, f"{location}.narrow_length", minimum=1)
    if (narrow_sha256 is None) != (narrow_length is None):
        _fail(location, "must provide both narrow fields or neither")
    if sensitivity != (narrow_sha256 is not None):
        _fail(location, "narrow fields do not match the CC sensitivity policy")
    if narrow_length is not None and narrow_length > primary_length:
        _fail(f"{location}.narrow_length", "exceeds primary_length")


def validate_source_bindings(
    value: JsonValue,
    ledger: FrozenBatchPlan,
    cc_sensitivity: bool | None,
) -> None:
    settings = _plain_frozen(ledger.settings)
    admission = settings.get("source_admission")
    acquisitions = settings.get("acquisition_bindings")
    if not isinstance(admission, Mapping) or not isinstance(acquisitions, Mapping):
        _fail("origin ledger.settings", "lacks source admission or acquisition bindings")
    _validate_source_admission(admission, ledger)
    targets = tuple(record.target_id for record in ledger.records)
    if set(acquisitions) != set(targets):
        _fail("origin ledger acquisition_bindings", "does not cover ledger targets")
    bindings = _sequence(value, "run header.source_bindings")
    if len(bindings) != len(ledger.records):
        _fail("run header.source_bindings", "does not cover ledger records")
    excluded = {
        lexical_path(item.source_path, "ledger exclusion source_path")
        for item in ledger.exclusions
    }
    occupied: set[str] = set()
    for index, (item, record) in enumerate(zip(bindings, ledger.records, strict=True)):
        location = f"run header.source_bindings[{index}]"
        data = _closed(item, location, {"target_id", "dependency", "cc_input"})
        target = text(data["target_id"], f"{location}.target_id")
        if target != record.target_id:
            _fail(f"{location}.target_id", "is not in ledger order")
        dependency = _closed(
            data["dependency"], f"{location}.dependency",
            {
                "source_path", "source_sha256", "acquisition", "metadata",
                "unconfirmed_fields", "native_length", "ancillary_bindings",
            },
        )
        path = lexical_path(dependency["source_path"], f"{location}.dependency.source_path")
        expected_target = f"target-{canonical_sha256({'source_path': path})[:20]}"
        if path != lexical_path(record.source_path, f"{location}.ledger source_path"):
            _fail(f"{location}.dependency.source_path", "does not match the ledger")
        if target != expected_target:
            _fail(f"{location}.target_id", "does not match the stable source identity")
        if path in occupied or path in excluded:
            _fail(f"{location}.dependency.source_path", "is duplicate or excluded")
        occupied.add(path)
        if digest(
            dependency["source_sha256"], f"{location}.dependency.source_sha256",
        ) != record.source_sha256:
            _fail(f"{location}.dependency.source_sha256", "does not match the ledger")
        metadata = frozen(dependency["metadata"], f"{location}.dependency.metadata")
        if metadata != record.metadata:
            _fail(f"{location}.dependency.metadata", "does not match the ledger")
        unconfirmed = strings(
            dependency["unconfirmed_fields"], f"{location}.dependency.unconfirmed_fields",
        )
        metadata_plain = _plain_frozen(metadata)
        metadata_unconfirmed = strings(
            metadata_plain.get("unconfirmed_fields", []),
            f"{location}.dependency.metadata.unconfirmed_fields",
        )
        if unconfirmed != record.unconfirmed_fields or unconfirmed != metadata_unconfirmed:
            _fail(f"{location}.dependency.unconfirmed_fields", "copies disagree")
        native_length = _int(
            dependency["native_length"], f"{location}.dependency.native_length", minimum=2,
        )
        acquisition = _validate_acquisition(
            dependency["acquisition"], f"{location}.dependency.acquisition",
            target, path, native_length, metadata,
        )
        if acquisition != frozen(
            acquisitions[target], f"origin ledger acquisition_bindings.{target}",
        ):
            _fail(f"{location}.dependency.acquisition", "does not match the ledger binding")
        ancillary = _ancillary_rows(
            dependency["ancillary_bindings"], f"{location}.dependency.ancillary_bindings",
        )
        metadata_ancillary = _ancillary_rows(
            metadata_plain.get("ancillary_bindings", []),
            f"{location}.dependency.metadata.ancillary_bindings",
        )
        if ancillary != metadata_ancillary:
            _fail(f"{location}.dependency.ancillary_bindings", "does not match metadata")
        for _field, ancillary_path, _sha256, _size in ancillary:
            if ancillary_path in occupied or ancillary_path in excluded:
                _fail(f"{location}.dependency.ancillary_bindings", "contains a duplicate or excluded path")
            occupied.add(ancillary_path)
        _cc_input(data["cc_input"], f"{location}.cc_input", native_length, cc_sensitivity)
