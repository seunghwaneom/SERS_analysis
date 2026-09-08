"""Explicit experimental metadata, independent of legacy folder-based cohorts.

Potential numbers use volts. Reference names are declarations, not calibration
evidence; a nonstandard named scale can be declared as ``custom:<label>``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
import math
import re
from typing import ClassVar

from .nir_publication_types import JsonObject


_REFERENCE_SCALES = frozenset({"SHE", "NHE", "RHE", "SCE", "Ag/AgCl", "Ag/Ag+", "Hg/HgO"})
_UNKNOWN_LABELS = frozenset({"unknown", "unset"})
_TEXT_FIELDS = (
    "experiment_id", "electrode_id", "batch_id", "spot_id", "scan_id", "sweep_id",
    "reference_scale", "ir_convention", "acquisition_time", "calibration_id",
)


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be nonempty text without surrounding whitespace, or None")
    return None if value.casefold() in _UNKNOWN_LABELS else value


def _potential(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in V, or None")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number in V") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number in V")
    return result


@dataclass(frozen=True, slots=True)
class ExperimentalMetadata:
    """User-declared experimental structure; missing facts remain None.

    Scoped keys identify declared membership only. They do not establish an
    independent sampling design or authorize a population confidence interval.
    Planned potentials preserve order and repeats, separately from observation.
    """

    schema_version: ClassVar[int] = 1
    experiment_id: str | None = None
    electrode_id: str | None = None
    batch_id: str | None = None
    spot_id: str | None = None
    scan_id: str | None = None
    sweep_id: str | None = None
    reference_scale: str | None = None
    ir_convention: str | None = None
    planned_potentials_v: tuple[float, ...] | None = None
    observed_potential_v: float | None = None
    acquisition_time: str | None = None
    calibration_id: str | None = None
    potential_unit: str = "V"

    def __post_init__(self) -> None:
        for name in _TEXT_FIELDS:
            object.__setattr__(self, name, _optional_text(getattr(self, name), name))
        if self.potential_unit != "V":
            raise ValueError("potential_unit must be V; convert units explicitly before metadata admission")
        reference = self.reference_scale
        if reference is not None and reference not in _REFERENCE_SCALES:
            if not reference.startswith("custom:") or not reference[7:].strip():
                raise ValueError("reference_scale is unsupported; use None or an explicit custom:<label>")
        if self.acquisition_time is not None:
            if "T" not in self.acquisition_time and " " not in self.acquisition_time:
                raise ValueError("acquisition_time must be an ISO 8601 timestamp, or None")
            try:
                datetime.fromisoformat(self.acquisition_time)
            except ValueError as exc:
                raise ValueError("acquisition_time must be an ISO 8601 timestamp, or None") from exc
        object.__setattr__(self, "observed_potential_v", _potential(self.observed_potential_v, "observed_potential_v"))
        planned = self.planned_potentials_v
        if planned is not None:
            if not isinstance(planned, (list, tuple)):
                raise ValueError("planned_potentials_v must be a sequence of finite numbers in V, or None")
            normalized = tuple(_potential(value, "planned_potentials_v") for value in planned)
            if any(value is None for value in normalized):
                raise ValueError("planned_potentials_v cannot contain unknown entries")
            object.__setattr__(self, "planned_potentials_v", normalized)

    @property
    def electrode_key(self) -> tuple[str, str] | None:
        if self.experiment_id is None or self.electrode_id is None:
            return None
        return (self.experiment_id, self.electrode_id)

    @property
    def spot_key(self) -> tuple[str, str, str] | None:
        electrode = self.electrode_key
        if electrode is None or self.spot_id is None:
            return None
        return (*electrode, self.spot_id)

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"schema_version": self.schema_version}
        for name in _TEXT_FIELDS:
            result[name] = getattr(self, name)
        result["potential_unit"] = self.potential_unit
        result["observed_potential_v"] = self.observed_potential_v
        result["planned_potentials_v"] = None if self.planned_potentials_v is None else list(self.planned_potentials_v)
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ExperimentalMetadata:
        """Restore a complete versioned JSON projection; reject missing/extra keys."""
        names = {field.name for field in fields(cls)}
        if not isinstance(payload, Mapping) or set(payload) != names | {"schema_version"}:
            raise ValueError("experimental metadata schema has missing or unknown fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != cls.schema_version:
            raise ValueError("unsupported experimental metadata schema_version")
        planned = payload["planned_potentials_v"]
        if planned is not None and not isinstance(planned, list):
            raise ValueError("serialized planned_potentials_v must be a JSON array, or None")
        return cls(**{name: payload[name] for name in names})


def parse_experimental_metadata(
    source: object,
    *,
    observed_potential_v: float | None,
) -> ExperimentalMetadata:
    """Adapt partial explicit metadata without editing it or consulting folders.

    A known record voltage cannot be overwritten by conflicting metadata. When
    the record has no numeric potential, an explicit observation can supply it.
    """
    observed = _potential(observed_potential_v, "record observed_potential_v")
    if source is None:
        return ExperimentalMetadata(observed_potential_v=observed)
    if not isinstance(source, Mapping):
        raise ValueError("publication_metadata must be an object, or None")
    names = {field.name for field in fields(ExperimentalMetadata)}
    if set(source) - (names | {"schema_version"}):
        raise ValueError("publication_metadata has unknown fields")
    payload = ExperimentalMetadata().to_dict()
    payload.update(source)
    if "observed_potential_v" in source:
        explicit = _potential(source["observed_potential_v"], "observed_potential_v")
        if observed is not None and explicit != observed:
            raise ValueError("explicit observed_potential_v conflicts with the record potential")
    else:
        payload["observed_potential_v"] = observed
    return ExperimentalMetadata.from_dict(payload)


def validate_independent_electrodes(
    metadata_rows: Sequence[ExperimentalMetadata],
    raw_sha256s: Sequence[str],
    *,
    claimed_n: int,
) -> int:
    """Check a claimed count against explicit membership and original-byte hashes.

    This is an integrity check, not evidence of independent sampling. Callers
    must separately establish the experimental design before population claims.
    Electrode labels reused across experiments must be disambiguated explicitly.
    No raw records are removed, including copies within a declared electrode.
    """
    if type(claimed_n) is not int or claimed_n < 0:
        raise ValueError("claimed_n must be a nonnegative integer")
    if len(metadata_rows) != len(raw_sha256s):
        raise ValueError("metadata rows and raw SHA-256 values must have the same length")
    scopes: dict[str, str] = {}
    batches: dict[tuple[str, str], str] = {}
    raw_members: dict[str, tuple[str, str]] = {}
    electrodes: set[tuple[str, str]] = set()
    for row, digest in zip(metadata_rows, raw_sha256s, strict=True):
        if not isinstance(row, ExperimentalMetadata) or row.electrode_key is None:
            raise ValueError("independent electrode count requires explicit experiment_id and electrode_id")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("raw_sha256 must be a lowercase original-byte SHA-256 digest")
        key = row.electrode_key
        experiment, electrode = key
        if electrode in scopes and scopes[electrode] != experiment:
            raise ValueError("electrode ID scope collision across experiments; disambiguate membership")
        scopes[electrode] = experiment
        if row.batch_id is not None:
            if key in batches and batches[key] != row.batch_id:
                raise ValueError("electrode ID scope collision across batches")
            batches[key] = row.batch_id
        if digest in raw_members and raw_members[digest] != key:
            raise ValueError("the same raw bytes cannot count as independent electrodes")
        raw_members[digest] = key
        electrodes.add(key)
    if claimed_n != len(electrodes):
        raise ValueError("claimed_n does not match the declared electrode units")
    return len(electrodes)
