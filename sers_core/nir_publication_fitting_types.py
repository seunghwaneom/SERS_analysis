"""Validated truth-free input for publication region fitting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from .config import AnalysisConfig
from .nir_publication_identity import AcquisitionIdentity
from .types import BaselineSpec, CandidateSet, SelectedRegion, SpectralRecord

WarningPolicy = Literal["ranked_winner", "all_eligible"]
NOISE_IDENTITY: Final = "independent_first_difference_mad"


PublicationFittingErrorReason = Literal[
    "empty_cohort",
    "identity_count_mismatch",
    "candidate_record_mismatch",
    "candidate_profile_mismatch",
    "region_candidate_mismatch",
    "empty_baselines",
]


class PublicationFittingError(ValueError):
    """A typed supplied-cohort fitting boundary failure."""

    reason: PublicationFittingErrorReason
    detail: str

    def __init__(
        self,
        reason: PublicationFittingErrorReason,
        detail: str,
    ) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class PublicationRegionFitRequest:
    """All truth-free inputs needed to fit one cohort and selected region."""

    cohort_id: str
    records: tuple[SpectralRecord, ...]
    identities: tuple[AcquisitionIdentity, ...]
    region: SelectedRegion
    candidates: CandidateSet
    config: AnalysisConfig
    warning_policy: WarningPolicy = "ranked_winner"
    baseline_specs: tuple[BaselineSpec, ...] | None = None

    def __post_init__(self) -> None:
        if self.baseline_specs == ():
            raise PublicationFittingError("empty_baselines", "At least one fitting baseline is required.")
        if not self.records:
            raise PublicationFittingError(
                "empty_cohort",
                "A publication region fit requires at least one record.",
            )
        if len(self.identities) != len(self.records):
            raise PublicationFittingError(
                "identity_count_mismatch",
                "Every supplied record requires one acquisition identity.",
            )
        if self.candidates.record_ids != tuple(
            record.filepath for record in self.records
        ):
            raise PublicationFittingError(
                "candidate_record_mismatch",
                "Candidate evidence must retain the supplied record order.",
            )
        if (
            self.candidates.config
            != self.config.acquisition_profile.discovery
        ):
            raise PublicationFittingError(
                "candidate_profile_mismatch",
                "Candidate evidence must match the supplied acquisition profile.",
            )
        candidate_ids = {
            candidate.candidate_id
            for candidate in self.candidates.candidates
        }
        if any(
            candidate_id not in candidate_ids
            for candidate_id in self.region.candidate_ids
        ):
            raise PublicationFittingError(
                "region_candidate_mismatch",
                "The selected region references absent candidate evidence.",
            )
