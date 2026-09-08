"""Immutable contracts for the supplemental general-SERS validation corpus."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, get_args

from .nir_publication_quantity_types import UncertaintyKind

GeneralSersStratum = Literal["development", "calibration", "candidate", "holdout"]
GeneralSersOutcome = Literal[
    "supported", "withheld", "no_candidate", "fit_failed", "explicitly_unsupported"
]


def _text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")


def _sha(name: str, value: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a full lowercase SHA-256 digest.")


def _unique(name: str, values: tuple[object, ...]) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique and retain canonical tuple order.")


@dataclass(frozen=True, slots=True)
class GeneralSersCase:
    case_id: str
    stratum: GeneralSersStratum
    seed: int
    factors: tuple[tuple[str, str], ...]
    record_ids: tuple[str, ...]
    cohort_ids: tuple[str, ...] = ()
    designated_record_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text("case_id", self.case_id)
        if self.stratum not in get_args(GeneralSersStratum):
            raise ValueError("stratum is not a closed GeneralSersStratum literal.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer.")
        if not self.factors or any(
            len(row) != 2
            or not all(isinstance(value, str) and value for value in row)
            for row in self.factors
        ):
            raise ValueError("factors must contain non-empty string pairs.")
        _unique("factor names", tuple(name for name, _ in self.factors))
        if not self.record_ids or any(
            not isinstance(value, str) or not value for value in self.record_ids
        ):
            raise ValueError("record_ids must contain non-empty strings.")
        _unique("record_ids", self.record_ids)
        _unique("cohort_ids", self.cohort_ids)
        _unique("designated_record_ids", self.designated_record_ids)
        if any(not isinstance(value, str) or not value for value in self.cohort_ids):
            raise ValueError("cohort_ids must contain non-empty strings.")
        if any(value not in self.record_ids for value in self.designated_record_ids):
            raise ValueError("designated_record_ids must be members of record_ids.")


@dataclass(frozen=True, slots=True)
class GeneralSersCorpusManifest:
    schema_version: Literal["general-sers-corpus/v1", "general-sers-corpus/v2"]
    generator_sha256: str
    cases: tuple[GeneralSersCase, ...]
    asset_sha256s: tuple[tuple[str, str], ...]
    content_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version not in ("general-sers-corpus/v1", "general-sers-corpus/v2"):
            raise ValueError("Unsupported general SERS corpus schema.")
        _sha("generator_sha256", self.generator_sha256)
        _sha("content_sha256", self.content_sha256)
        _unique("case IDs", tuple(case.case_id for case in self.cases))
        _unique("case seeds", tuple(case.seed for case in self.cases))
        paths = tuple(path for path, _ in self.asset_sha256s)
        _unique("asset paths", paths)
        if tuple(sorted(paths)) != paths:
            raise ValueError("asset_sha256s must use canonical path order.")
        for path, digest in self.asset_sha256s:
            _text("asset path", path)
            _sha("asset SHA-256", digest)


@dataclass(frozen=True, slots=True)
class GeneralSersSupportEnvelope:
    schema_version: Literal["general-sers-support/v1", "general-sers-support/v2"]
    protocol_sha256: str
    corpus_manifest_sha256: str
    eligible_component_counts: tuple[int, ...]
    eligible_baselines: tuple[str, ...]
    eligible_noise_identities: tuple[str, ...]
    minimum_snr: float
    minimum_samples_across_fwhm: float
    minimum_edge_distance_fwhm: float
    minimum_separation_larger_fwhm: float
    maximum_spacing_ratio: float
    required_assessment_status: Literal["eligible"]
    required_uncertainty_kind: Literal["conditional_local"]
    excluded_flags: tuple[str, ...]
    content_sha256: str
    required_fit_strategy: Literal["global_voltage_set"] | None = None
    required_shared_parameter_scope: tuple[str, ...] = ()
    eligible_model_families: tuple[str, ...] = ()
    minimum_distinct_potentials: int = 0
    minimum_objective_rows: int = 0
    calibrated_truth_snr_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.schema_version not in ("general-sers-support/v1", "general-sers-support/v2"):
            raise ValueError("Unsupported general SERS support schema.")
        _sha("protocol_sha256", self.protocol_sha256)
        _sha("corpus_manifest_sha256", self.corpus_manifest_sha256)
        _sha("content_sha256", self.content_sha256)
        if (
            self.required_assessment_status != "eligible"
            or self.required_uncertainty_kind != "conditional_local"
        ):
            raise ValueError("Support requirements are closed literals.")
        _unique("eligible component counts", self.eligible_component_counts)
        if any(
            type(value) is not int or value <= 0
            for value in self.eligible_component_counts
        ):
            raise ValueError(
                "eligible_component_counts may be empty; values must be positive integers."
            )
        for name in ("eligible_baselines", "eligible_noise_identities", "excluded_flags"):
            values = getattr(self, name)
            _unique(name, values)
            if not values or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise ValueError(f"{name} must contain non-empty strings.")
        for name in (
            "minimum_snr",
            "minimum_samples_across_fwhm",
            "minimum_edge_distance_fwhm",
            "minimum_separation_larger_fwhm",
            "maximum_spacing_ratio",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.schema_version == "general-sers-support/v2":
            if self.required_fit_strategy != "global_voltage_set":
                raise ValueError("v2 support requires the global voltage-set strategy.")
            for name in ("required_shared_parameter_scope", "eligible_model_families"):
                values = getattr(self, name)
                _unique(name, values)
                if not values or any(not isinstance(value, str) or not value for value in values):
                    raise ValueError(f"{name} must contain non-empty strings.")
            if self.minimum_distinct_potentials < 1 or self.minimum_objective_rows < 1:
                raise ValueError("v2 matrix minima must be positive integers.")
            if (
                self.calibrated_truth_snr_range is None
                or len(self.calibrated_truth_snr_range) != 2
                or not all(math.isfinite(value) for value in self.calibrated_truth_snr_range)
                or self.calibrated_truth_snr_range[0] >= self.calibrated_truth_snr_range[1]
            ):
                raise ValueError("v2 calibrated truth SNR range must be finite and increasing.")


@dataclass(frozen=True, slots=True)
class GeneralSersSupportObservation:
    component_count: int
    baseline_method: str
    noise_identity: str
    snr: float
    samples_across_fwhm: float
    edge_distance_fwhm: float
    minimum_separation_larger_fwhm: float | None
    spacing_ratio: float
    assessment_eligible: bool
    uncertainty_kind: UncertaintyKind
    flags: tuple[str, ...]
    fit_strategy: Literal["individual", "global_voltage_set"] = "individual"
    shared_parameter_scope: tuple[str, ...] = ()
    model_family: str = "unavailable"
    matrix_objective_row_count: int = 0
    matrix_distinct_potential_count: int = 0

    def __post_init__(self) -> None:
        if type(self.component_count) is not int or self.component_count <= 0:
            raise ValueError("component_count must be a positive integer.")
        _text("baseline_method", self.baseline_method)
        _text("noise_identity", self.noise_identity)
        for name in (
            "snr",
            "samples_across_fwhm",
            "edge_distance_fwhm",
            "spacing_ratio",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
        if (
            self.minimum_separation_larger_fwhm is not None
            and not math.isfinite(self.minimum_separation_larger_fwhm)
        ):
            raise ValueError("minimum_separation_larger_fwhm must be finite when present.")
        if type(self.assessment_eligible) is not bool:
            raise TypeError("assessment_eligible must be bool.")
        if self.uncertainty_kind not in get_args(UncertaintyKind):
            raise ValueError("uncertainty_kind is not a closed literal.")
        _unique("flags", self.flags)
        if self.fit_strategy not in ("individual", "global_voltage_set"):
            raise ValueError("fit_strategy is not a closed literal.")
        _unique("shared_parameter_scope", self.shared_parameter_scope)
        _text("model_family", self.model_family)
        if any(
            type(value) is not int or value < 0
            for value in (self.matrix_objective_row_count, self.matrix_distinct_potential_count)
        ):
            raise ValueError("matrix context counts must be non-negative integers.")
