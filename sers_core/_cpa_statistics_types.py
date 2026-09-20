"""Internal immutable types for retained CPA descriptive statistics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Never

from ._cpa_evidence_schema import JsonValue
from .types import FrozenJsonMap, SpectralRecord

Condition = tuple[str, bool, float]


@dataclass(frozen=True, slots=True)
class CPAStatisticsError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def fail(reason: str) -> Never:
    raise CPAStatisticsError(reason)


@dataclass(frozen=True, slots=True)
class BoundRecord:
    target_id: str
    record: SpectralRecord
    spot_id: str
    cohort_id: str
    condition: Condition | None
    condition_reason: str | None


@dataclass(frozen=True, slots=True)
class StatisticsSelection:
    selected: tuple[BoundRecord, ...]
    selected_spot_ids: tuple[str, ...]
    excluded_spot_ids: tuple[str, ...]
    compatible: bool
    reasons: tuple[str, ...]
    comparability_sha256: str
    unverified_metadata: tuple[JsonValue, ...]
    n_electrodes: int | None
    n_electrodes_reason: str | None


@dataclass(frozen=True, slots=True)
class ModelScope:
    band: str
    family: str
    component_count: int
    roi_cm1: tuple[float, float]
    processing_contract: FrozenJsonMap
    likelihood: str | None
    fit_strategy: str


@dataclass(frozen=True, slots=True)
class ScalarEvidence:
    target_id: str
    scope: ModelScope
    observable: str
    component_index: int | None
    value: float | None
    eligible: bool
    reason: str | None
