"""Strict selected-snapshot CPA checkpoint reader."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from typing import Final

from ._cpa_evidence_schema import (
    JsonValue,
    _closed,
    _fail,
    _frozen_map,
    _int,
    _parse_canonical_json,
    _sequence,
)
from .types import canonical_json_bytes
from ._cpa_checkpoint_header import parse_header
from ._cpa_checkpoint_io import read_file, validate_contents
from ._cpa_checkpoint_ledger import ledger_from_dict, validate_ledger
from ._cpa_checkpoint_schema import (
    CHECKPOINT_SCHEMA,
    MARKER,
    CPAResumeCandidate,
    digest,
    text,
)
from ._cpa_checkpoint_units import parse_unit, unit_key, validate_unit


_CHECKPOINT_ID: Final = re.compile(r"([0-9]{6})-([0-9a-f]{64})\Z")


@dataclass(frozen=True, slots=True)
class _Asset:
    path: str
    sha256: str
    byte_size: int


def _manifest(raw: bytes) -> Mapping[str, JsonValue]:
    return _closed(
        _parse_canonical_json(raw, "checkpoint manifest"),
        "checkpoint manifest",
        {
            "schema_version", "sequence", "run_sha256", "ledger",
            "completed_units", "assets", "reason", "checkpoint_sha256",
        },
    )


def _validate_manifest_identity(
    value: Mapping[str, JsonValue],
    checkpoint_id: str,
) -> tuple[int, str]:
    match = _CHECKPOINT_ID.fullmatch(checkpoint_id)
    if match is None:
        _fail("checkpoint_id", "must be six digits and a lowercase SHA-256")
    sequence = _int(value["sequence"], "checkpoint.sequence", minimum=1)
    if sequence > 999999:
        _fail("checkpoint.sequence", "exceeds the supported sequence range")
    checkpoint_sha = digest(
        value["checkpoint_sha256"],
        "checkpoint.checkpoint_sha256",
    )
    if (
        value["schema_version"] != CHECKPOINT_SCHEMA
        or int(match.group(1)) != sequence
        or match.group(2) != checkpoint_sha
    ):
        _fail("checkpoint manifest", "does not match its filename or schema")
    body = {
        key: item
        for key, item in value.items()
        if key != "checkpoint_sha256"
    }
    if sha256(canonical_json_bytes(body)).hexdigest() != checkpoint_sha:
        _fail("checkpoint.checkpoint_sha256", "does not hash the manifest body")
    text(value["reason"], "checkpoint.reason")
    return sequence, checkpoint_sha


def _assets(
    value: JsonValue,
    expected: set[str],
) -> dict[str, _Asset]:
    result: dict[str, _Asset] = {}
    aliases: set[str] = set()
    for index, item in enumerate(_sequence(value, "checkpoint.assets")):
        location = f"checkpoint.assets[{index}]"
        data = _closed(item, location, {"path", "sha256", "byte_size"})
        path = text(data["path"], f"{location}.path")
        folded = path.casefold()
        if path in result or folded in aliases:
            _fail("checkpoint.assets", "contains duplicate or case-aliased paths")
        aliases.add(folded)
        result[path] = _Asset(
            path,
            digest(data["sha256"], f"{location}.sha256"),
            _int(data["byte_size"], f"{location}.byte_size", minimum=0),
        )
    if set(result) != expected:
        _fail("checkpoint.assets", "does not equal the derived inventory")
    return result


def _verify_asset(raw: bytes, asset: _Asset, location: str) -> None:
    if (
        len(raw) != asset.byte_size
        or sha256(raw).hexdigest() != asset.sha256
    ):
        _fail(location, "does not match its inventory size and digest")


def read_cpa_checkpoint(
    root: Path,
    checkpoint_id: str,
) -> CPAResumeCandidate:
    root = Path(root).expanduser().absolute()
    if not isinstance(checkpoint_id, str) or _CHECKPOINT_ID.fullmatch(checkpoint_id) is None:
        _fail("checkpoint_id", "Must be six digits and a lowercase SHA-256")
    marker = read_file(root, ".sers_run_output")
    if marker != MARKER:
        _fail("checkpoint marker", "is not a supported CPA checkpoint format")
    if not isinstance(checkpoint_id, str):
        _fail("checkpoint_id", "must be a string")
    manifest_raw = read_file(
        root,
        f"checkpoints/{checkpoint_id}.json",
    )
    manifest = _manifest(manifest_raw)
    _, checkpoint_sha = _validate_manifest_identity(manifest, checkpoint_id)
    unit_values = _sequence(
        manifest["completed_units"],
        "checkpoint.completed_units",
    )
    unit_keys = tuple(unit_key(value) for value in unit_values)
    if (
        unit_keys != tuple(sorted(unit_keys))
        or len(unit_keys) != len(set(unit_keys))
    ):
        _fail("checkpoint.completed_units", "must have unique sorted identities")
    expected_assets = {".sers_run_output", "run.json"}
    expected_assets.update(
        f"units/{key}/evidence.json" for key in unit_keys
    )
    assets = _assets(manifest["assets"], expected_assets)
    _verify_asset(marker, assets[".sers_run_output"], "checkpoint marker")
    run_raw = read_file(root, "run.json")
    _verify_asset(run_raw, assets["run.json"], "checkpoint run header")
    run_sha = digest(manifest["run_sha256"], "checkpoint.run_sha256")
    if sha256(run_raw).hexdigest() != run_sha:
        _fail("checkpoint.run_sha256", "differs from run.json")
    header = parse_header(_parse_canonical_json(run_raw, "checkpoint run header"))
    ledger = ledger_from_dict(manifest["ledger"])
    validate_ledger(header.ledger, ledger)
    completed = []
    for value, key in zip(unit_values, unit_keys, strict=True):
        relative = f"units/{key}/evidence.json"
        evidence = read_file(root, relative)
        _verify_asset(evidence, assets[relative], f"checkpoint unit {key}")
        unit = parse_unit(value, evidence)
        validate_unit(unit, header, ledger)
        completed.append(unit)
    validate_contents(root, unit_keys)
    return CPAResumeCandidate(
        checkpoint_id=checkpoint_id,
        checkpoint_sha256=checkpoint_sha,
        checkpoint_root=root.resolve(),
        header=header.payload,
        ledger=_frozen_map(manifest["ledger"], "checkpoint.ledger"),
        completed_units=tuple(completed),
        resolved_cn_plan=header.resolved_plan,
    )
