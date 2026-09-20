"""Append-only CPA checkpoint publication and selected checkpoint reading."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Never, Self, assert_never

from ._cpa_checkpoint_header import parse_header
from ._cpa_checkpoint_io import _require_directory, asset, publish_file, read_file
from ._cpa_checkpoint_ledger import ledger_to_dict, validate_ledger
from ._cpa_checkpoint_reader import read_cpa_checkpoint
from ._cpa_checkpoint_schema import (
    CHECKPOINT_SCHEMA,
    MARKER,
    CPAResumeCandidate,
    CheckpointWriterPoisoned,
    ParsedHeader,
    text,
)
from ._cpa_checkpoint_units import unit_metadata, validate_unit
from ._cpa_evidence_schema import JsonValue, _fail
from .batch_plan import FrozenBatchPlan
from .cpa_batch_evidence import CompletedCPAUnit
from .types import canonical_json_bytes, canonical_sha256


__all__ = (
    "CPACheckpointStore",
    "CPAResumeCandidate",
    "read_cpa_checkpoint",
)


class CPACheckpointStore:
    """The sole writer for one newly created checkpoint collection."""

    __slots__ = (
        "_header",
        "_lock",
        "_poison_reason",
        "_root",
        "_run_bytes",
        "_sequence",
        "_units",
    )

    def __new__(cls) -> Never:
        _fail("checkpoint.store", "Use create() for a fresh checkpoint store")

    @classmethod
    def create(cls, destination: str | Path, header: JsonValue) -> Self:
        parsed = parse_header(header)
        run_bytes = canonical_json_bytes(parsed.payload)
        root = Path(destination).expanduser().absolute()
        _require_directory(root.parent)
        root.mkdir()
        (root / "units").mkdir()
        (root / "checkpoints").mkdir()
        publish_file(root, ".sers_run_output", MARKER)
        publish_file(root, "run.json", run_bytes)
        store = object.__new__(cls)
        store._initialize(root, parsed, run_bytes)
        return store

    def _initialize(
        self,
        root: Path,
        header: ParsedHeader,
        run_bytes: bytes,
    ) -> None:
        self._root = root
        self._header = header
        self._run_bytes = run_bytes
        self._sequence = 0
        self._units: dict[str, CompletedCPAUnit] = {}
        self._poison_reason: str | None = None
        self._lock = Lock()

    def _ensure_writable(self) -> None:
        if self._poison_reason is not None:
            raise CheckpointWriterPoisoned(self._poison_reason)

    def _poison(self, error: OSError | ValueError) -> None:
        self._poison_reason = str(error) or type(error).__name__

    @staticmethod
    def _require_same_unit(
        existing: CompletedCPAUnit,
        supplied: CompletedCPAUnit,
    ) -> None:
        metadata_equal = (
            canonical_json_bytes(unit_metadata(existing))
            == canonical_json_bytes(unit_metadata(supplied))
        )
        if not metadata_equal or existing.evidence_json != supplied.evidence_json:
            _fail("checkpoint.unit", "A committed unit cannot change")

    def _prepare_units(
        self,
        ledger: FrozenBatchPlan,
        incoming: CompletedCPAUnit | None,
    ) -> tuple[dict[str, CompletedCPAUnit], CompletedCPAUnit | None]:
        proposed = dict(self._units)
        match incoming:
            case None:
                new_unit = None
            case CompletedCPAUnit():
                key = incoming.identity.key
                existing = proposed.get(key)
                if existing is None:
                    proposed[key] = incoming
                    new_unit = incoming
                else:
                    self._require_same_unit(existing, incoming)
                    new_unit = None
            case unreachable:
                assert_never(unreachable)
        for unit in proposed.values():
            validate_unit(unit, self._header, ledger)
        return proposed, new_unit

    def _snapshot(
        self,
        sequence: int,
        ledger: FrozenBatchPlan,
        units: dict[str, CompletedCPAUnit],
        reason: str,
    ) -> tuple[str, bytes]:
        completed: list[JsonValue] = [
            unit_metadata(units[key])
            for key in sorted(units)
        ]
        assets: list[JsonValue] = [
            asset(".sers_run_output", MARKER),
            asset("run.json", self._run_bytes),
        ]
        assets.extend(
            asset(f"units/{key}/evidence.json", units[key].evidence_json)
            for key in sorted(units)
        )
        manifest: dict[str, JsonValue] = {
            "schema_version": CHECKPOINT_SCHEMA,
            "sequence": sequence,
            "run_sha256": sha256(self._run_bytes).hexdigest(),
            "ledger": ledger_to_dict(ledger),
            "completed_units": completed,
            "assets": assets,
            "reason": reason,
        }
        checkpoint_sha256 = canonical_sha256(manifest)
        manifest["checkpoint_sha256"] = checkpoint_sha256
        checkpoint_id = f"{sequence:06d}-{checkpoint_sha256}"
        return checkpoint_id, canonical_json_bytes(manifest)

    def _commit(
        self,
        ledger: FrozenBatchPlan,
        incoming: CompletedCPAUnit | None,
        reason: str,
    ) -> str:
        with self._lock:
            self._ensure_writable()
            validated_reason = text(reason, "checkpoint.reason")
            if not isinstance(ledger, FrozenBatchPlan):
                _fail("checkpoint.ledger", "Ledger must be a FrozenBatchPlan")
            validate_ledger(self._header.ledger, ledger)
            proposed, new_unit = self._prepare_units(ledger, incoming)
            if self._sequence >= 999999:
                _fail("checkpoint.sequence", "Sequence is exhausted")
            sequence = self._sequence + 1
            checkpoint_id, manifest_bytes = self._snapshot(
                sequence,
                ledger,
                proposed,
                validated_reason,
            )
            try:
                _require_directory(self._root / "units")
                _require_directory(self._root / "checkpoints")
                if read_file(self._root, "run.json") != self._run_bytes or read_file(self._root, ".sers_run_output") != MARKER:
                    _fail("checkpoint.run", "Committed collection header changed")
                for key, unit in self._units.items():
                    if read_file(self._root, f"units/{key}/evidence.json") != unit.evidence_json:
                        _fail("checkpoint.unit", "Committed evidence changed on disk")
                if new_unit is not None:
                    unit_directory = self._root / "units" / new_unit.identity.key
                    unit_directory.mkdir()
                    publish_file(
                        self._root,
                        f"units/{new_unit.identity.key}/evidence.json",
                        new_unit.evidence_json,
                    )
                publish_file(
                    self._root,
                    f"checkpoints/{checkpoint_id}.json",
                    manifest_bytes,
                )
            except (OSError, ValueError) as error:
                self._poison(error)
                raise
            self._sequence = sequence
            self._units = proposed
            return checkpoint_id

    def commit_completed(
        self,
        unit: CompletedCPAUnit,
        ledger: FrozenBatchPlan,
    ) -> str:
        return self._commit(ledger, unit, "completed_unit")

    def commit_ledger(
        self,
        ledger: FrozenBatchPlan,
        reason: str,
    ) -> str:
        return self._commit(ledger, None, reason)
