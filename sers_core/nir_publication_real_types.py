"""Typed evidence and results for the frozen real-archive comparison."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NewType

if TYPE_CHECKING:
    from .nir_publication_corpus_types import FrozenCorpusProtocol

import numpy as np
from numpy.typing import NDArray

from .types import ModelFamily

RecordId = NewType("RecordId", str)
CohortId = NewType("CohortId", str)
RegionId = NewType("RegionId", str)
PhysicalSpotId = NewType("PhysicalSpotId", str)
ContentSha256 = NewType("ContentSha256", str)
MetricId = NewType("MetricId", str)
AcceptanceDirection = Literal["minimum", "maximum"]


@dataclass(frozen=True, slots=True, order=True)
class ModelIdentity:
    family: ModelFamily
    component_count: int


@dataclass(frozen=True, slots=True, order=True)
class RegionIdentity:
    cohort_id: CohortId
    region_id: RegionId


@dataclass(frozen=True, slots=True, order=True)
class ComparatorIdentity:
    record_id: RecordId
    cohort_id: CohortId
    region_id: RegionId
    model: ModelIdentity

    @property
    def region(self) -> RegionIdentity:
        return RegionIdentity(self.cohort_id, self.region_id)


@dataclass(frozen=True, slots=True)
class RawArrayReference:
    artifact: str
    artifact_sha256: str
    wavenumbers_json_pointer: str
    intensities_json_pointer: str


@dataclass(frozen=True, slots=True)
class OriginalProjectionSource:
    content_sha256: ContentSha256
    raw_arrays: RawArrayReference


@dataclass(frozen=True, slots=True)
class RawSpectrum:
    axis: NDArray[np.float64]
    intensities: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RawResidualEvidence:
    axis: NDArray[np.float64]
    observed: NDArray[np.float64]
    predicted: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class OriginalComparator:
    identity: ComparatorIdentity
    physical_spot_id: PhysicalSpotId
    content_sha256: ContentSha256
    raw_arrays: RawArrayReference
    raw_spectrum: RawSpectrum
    fit_succeeded: bool
    sigma: NDArray[np.float64] | None
    residual: RawResidualEvidence | None
    expected_models: tuple[ModelIdentity, ...]


@dataclass(frozen=True, slots=True)
class CandidateAlternative:
    identity: ComparatorIdentity
    fit_succeeded: bool
    legacy_hard_eligible: bool
    residual: RawResidualEvidence | None
    unresolved_peak_count: int | None
    publication_supported: bool


@dataclass(frozen=True, slots=True)
class BaselineSensitivityEvidence:
    region: RegionIdentity
    sensitive: bool
    provenance: str
    fresh_candidate_discovery: bool


@dataclass(frozen=True, slots=True)
class MetricResult:
    metric_id: MetricId
    value: int | float | None
    threshold: int | float
    acceptance_direction: AcceptanceDirection
    passed: bool
    denominators: tuple[tuple[str, int], ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PairingProvenance:
    expected_rows: int
    mean_paired_rows: int
    lag_paired_rows: int
    missing_candidate_rows: tuple[ComparatorIdentity, ...]
    additional_candidate_rows: tuple[ComparatorIdentity, ...]


@dataclass(frozen=True, slots=True)
class BootstrapProvenance:
    algorithm: str
    seed: int
    replicates: int
    level: float
    mean_cluster_count: int
    lag_cluster_count: int
    mean_improvement_lower: float | None
    lag_improvement_lower: float | None


@dataclass(frozen=True, slots=True)
class ValiditySeparation:
    legacy_hard_eligible_rows: int
    publication_supported_rows: int
    additional_candidate_rows: int


@dataclass(frozen=True, slots=True)
class FailureSeparation:
    integrity_failures: tuple[str, ...]
    numerical_failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RealComparisonInput:
    protocol: FrozenCorpusProtocol
    originals: tuple[OriginalComparator, ...]
    candidates: tuple[CandidateAlternative, ...]
    baseline_sensitivity: tuple[BaselineSensitivityEvidence, ...] | None


@dataclass(frozen=True, slots=True)
class RealComparisonResult:
    metrics: tuple[MetricResult, ...]
    pairing: PairingProvenance
    bootstrap: BootstrapProvenance
    validity: ValiditySeparation
    failures: FailureSeparation
