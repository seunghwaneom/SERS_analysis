"""Shared publication results; numerical success is not publication support."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

from .nir_publication_identity import AcquisitionIdentity
from .nir_publication_quantity_types import PublicationQuantities
from .types import (
    CandidateSet,
    ComponentRecommendation,
    FitResult,
    ModelAssessment,
    ModelChoice,
    SelectedRegion,
    SpectralRecord,
)


OperationalStatus = Literal["fit_succeeded", "fit_failed", "not_attempted"]
PublicationStatus = Literal["supported", "withheld", "unavailable"]
VariantRole = Literal[
    "selected_candidate", "eligible_alternative", "ineligible_alternative",
]
PublicationResultErrorReason = Literal["invalid_validity", "invalid_publication_reference"]


class PublicationResultError(ValueError):
    """Inconsistent evidence at the publication-result boundary."""

    def __init__(self, reason: PublicationResultErrorReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class OperationalValidity:
    status: OperationalStatus
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        match self.status:
            case "fit_succeeded":
                return
            case "fit_failed" | "not_attempted":
                if not self.reasons:
                    raise PublicationResultError("invalid_validity", "Unsuccessful operations require reasons.")
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class PublicationValidity:
    status: PublicationStatus
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        match self.status:
            case "supported":
                return
            case "withheld" | "unavailable":
                if not self.reasons:
                    raise PublicationResultError("invalid_validity", "Unsupported quantities require reasons.")
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class PublicationComponentResult:
    component_id: str
    candidate_id: str | None
    quantity_index: int
    validity: PublicationValidity


@dataclass(frozen=True, slots=True)
class PublicationFitVariant:
    """A retained fit attempt, or an explicitly unattempted alternative."""

    variant_id: str
    role: VariantRole
    baseline_method: str
    noise_identity: str
    configuration_sha256: str
    choice: ModelChoice
    fit: FitResult | None
    quantities: PublicationQuantities | None
    assessment: ModelAssessment | None
    operational_validity: OperationalValidity
    components: tuple[PublicationComponentResult, ...]


@dataclass(frozen=True, slots=True)
class PublicationRecordRegionResult:
    record_id: str
    cohort_id: str
    record: SpectralRecord
    identity: AcquisitionIdentity
    region: SelectedRegion
    candidates: CandidateSet
    recommendation: ComponentRecommendation
    variants: tuple[PublicationFitVariant, ...]
    published_variant_id: str | None

    def __post_init__(self) -> None:
        if self.published_variant_id is None:
            return
        matches = tuple(
            variant for variant in self.variants
            if variant.variant_id == self.published_variant_id
        )
        if len(matches) != 1:
            raise PublicationResultError("invalid_publication_reference", "Publication requires one matching variant.")
        variant = matches[0]
        fit, quantities, assessment = variant.fit, variant.quantities, variant.assessment
        if (
            variant.role != "selected_candidate"
            or variant.operational_validity.status != "fit_succeeded"
            or fit is None or not fit.success
            or quantities is None or assessment is None or not assessment.eligible
            or fit.filepath != self.record.filepath or fit.region_id != self.region.region_id
        ):
            raise PublicationResultError("invalid_publication_reference", "Publication requires an eligible source-matched fit.")
        supported = tuple(
            component for component in variant.components
            if component.validity.status == "supported"
        )
        if not supported:
            raise PublicationResultError("invalid_publication_reference", "Publication requires supported quantities.")
        for component in supported:
            index = component.quantity_index
            if (
                not 0 <= index < min(len(fit.components), len(quantities.components))
                or fit.components[index].component_id != component.component_id
                or fit.components[index].candidate_id != component.candidate_id
                or quantities.components[index].standard_errors is None
            ):
                raise PublicationResultError("invalid_publication_reference", "Published component identity or uncertainty is unavailable.")


@dataclass(frozen=True, slots=True)
class PublicationRecordFailure:
    record_id: str
    archive_relative_path: str
    diagnostic_state: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PublicationQuantificationResult:
    diagnostic_sha256: str
    protocol_sha256: str
    corpus_manifest_sha256: str
    source_tree_sha256: str
    records: tuple[PublicationRecordRegionResult, ...]
    failures: tuple[PublicationRecordFailure, ...]
