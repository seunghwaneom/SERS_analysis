"""Stable evidence and batch-export contracts for general SERS publication."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import re
from typing import Literal

from .nir_publication_result import PublicationQuantificationResult


EvidenceArtifactRole = Literal[
    "diagnostics",
    "analysis_config",
    "analysis_plan",
    "support_protocol",
    "corpus_manifest",
    "support_envelope",
    "source_manifest",
    "source_input",
]
PublicationGroupId = Literal[
    "potential-overlays-heatmaps",
    "fit-diagnostics",
    "quantities-vs-potential",
    "relative-comparisons",
    "model-baseline-sensitivity",
]
GeneralSersPublicationErrorReason = Literal[
    "unresolved_analysis",
    "source_membership_mismatch",
    "artifact_unreadable",
    "artifact_digest_mismatch",
    "support_protocol_mismatch",
    "fit_plan_mismatch",
    "duplicate_evidence_identity",
]

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_ROLES = frozenset(
    (
        "diagnostics",
        "analysis_config",
        "analysis_plan",
        "support_protocol",
        "corpus_manifest",
        "support_envelope",
        "source_manifest",
        "source_input",
    )
)
PUBLICATION_GROUP_IDS: tuple[PublicationGroupId, ...] = (
    "potential-overlays-heatmaps",
    "fit-diagnostics",
    "quantities-vs-potential",
    "relative-comparisons",
    "model-baseline-sensitivity",
)


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty.")


def _require_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a full lowercase SHA-256 digest.")


def _require_package_path(value: str) -> None:
    _require_text(value, "package_path")
    if "\\" in value:
        raise ValueError("package_path must use safe POSIX separators.")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or len(path.parts) < 2
        or path.parts[0] != "evidence"
        or any(part in ("", ".", "..") for part in path.parts)
        or any(
            any(ord(character) < 32 or character in '<>:"|?*' for character in part)
            or part.endswith((" ", "."))
            for part in path.parts
        )
    ):
        raise ValueError("package_path must be a safe relative path under evidence/.")


@dataclass(frozen=True, slots=True)
class PublicationEvidenceArtifact:
    artifact_id: str
    role: EvidenceArtifactRole
    package_path: str
    sha256: str
    media_type: str
    source_path: Path | None
    content: bytes | None

    def __post_init__(self) -> None:
        _require_text(self.artifact_id, "artifact_id")
        if self.role not in _ARTIFACT_ROLES:
            raise ValueError(f"Unknown evidence artifact role: {self.role!r}.")
        _require_package_path(self.package_path)
        _require_sha256(self.sha256, "sha256")
        _require_text(self.media_type, "media_type")
        if (self.source_path is None) == (self.content is None):
            raise ValueError("Exactly one of source_path and content must be present.")
        if self.source_path is not None and not isinstance(self.source_path, Path):
            raise TypeError("source_path must be pathlib.Path or None.")
        if self.content is not None and not isinstance(self.content, bytes):
            raise TypeError("content must be bytes or None.")
        if self.content is not None and sha256(self.content).hexdigest() != self.sha256:
            raise ValueError("content does not match its SHA-256 digest.")


@dataclass(frozen=True, slots=True)
class PublicationRatioCovariance:
    numerator_record_id: str
    numerator_variant_id: str
    numerator_component_id: str
    reference_record_id: str
    reference_variant_id: str
    reference_component_id: str
    quantity: Literal["height", "area"]
    covariance: float

    def __post_init__(self) -> None:
        for name in (
            "numerator_record_id",
            "numerator_variant_id",
            "numerator_component_id",
            "reference_record_id",
            "reference_variant_id",
            "reference_component_id",
        ):
            _require_text(getattr(self, name), name)
        if self.quantity not in ("height", "area"):
            raise ValueError(f"Unknown ratio covariance quantity: {self.quantity!r}.")
        if not isfinite(self.covariance):
            raise ValueError("covariance must be finite.")

    @property
    def identity(self) -> tuple[str, ...]:
        return (
            self.numerator_record_id,
            self.numerator_variant_id,
            self.numerator_component_id,
            self.reference_record_id,
            self.reference_variant_id,
            self.reference_component_id,
            self.quantity,
        )


@dataclass(frozen=True, slots=True)
class GeneralSersPublicationEvidence:
    quantification: PublicationQuantificationResult
    artifacts: tuple[PublicationEvidenceArtifact, ...]
    ratio_covariances: tuple[PublicationRatioCovariance, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.quantification, PublicationQuantificationResult):
            raise TypeError("quantification must be PublicationQuantificationResult.")
        if not isinstance(self.artifacts, tuple) or not isinstance(self.ratio_covariances, tuple):
            raise TypeError("Evidence collections must be immutable tuples.")
        if not all(isinstance(item, PublicationEvidenceArtifact) for item in self.artifacts):
            raise TypeError("artifacts must contain PublicationEvidenceArtifact values.")
        if not all(isinstance(item, PublicationRatioCovariance) for item in self.ratio_covariances):
            raise TypeError("ratio_covariances must contain PublicationRatioCovariance values.")
        artifact_ids = tuple(item.artifact_id.casefold() for item in self.artifacts)
        package_paths = tuple(item.package_path.casefold() for item in self.artifacts)
        covariance_ids = tuple(item.identity for item in self.ratio_covariances)
        if len(set(artifact_ids)) != len(artifact_ids):
            raise ValueError("Evidence artifact IDs must be unique case-insensitively.")
        if len(set(package_paths)) != len(package_paths):
            raise ValueError("Evidence package paths must be unique case-insensitively.")
        if len(set(covariance_ids)) != len(covariance_ids):
            raise ValueError("Ratio covariance identities must be unique.")
        for covariance in self.ratio_covariances:
            numerator = covariance.identity[:3]
            reference = covariance.identity[3:6]
            if numerator != reference:
                continue
            matching = (
                (record, variant, component)
                for record in self.quantification.records
                if record.record_id == covariance.numerator_record_id
                for variant in record.variants
                if variant.variant_id == covariance.numerator_variant_id
                and variant.quantities is not None
                for component in variant.components
                if component.component_id == covariance.numerator_component_id
            )
            try:
                _record, variant, component = next(matching)
            except StopIteration as exc:
                raise ValueError(
                    "Reference self-covariance cannot be verified against quantity variance."
                ) from exc
            errors = variant.quantities.components[component.quantity_index].standard_errors
            if errors is None:
                raise ValueError(
                    "Reference self-covariance cannot be verified without quantity variance."
                )
            error_index = 2 if covariance.quantity == "height" else 3
            expected = errors[error_index] ** 2
            if not isclose(covariance.covariance, expected, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(
                    "Contradictory reference self-covariance does not equal its variance."
                )


class GeneralSersPublicationError(ValueError):
    reason: GeneralSersPublicationErrorReason
    detail: str

    def __init__(self, reason: GeneralSersPublicationErrorReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class PublicationCoverageRequest:
    scope_id: str
    cohort_ids: tuple[str, ...]
    region_ids: tuple[str, ...]
    group_ids: tuple[PublicationGroupId, ...]

    def __post_init__(self) -> None:
        _require_text(self.scope_id, "scope_id")
        if not all(isinstance(values, tuple) for values in (
            self.cohort_ids, self.region_ids, self.group_ids
        )):
            raise TypeError("Coverage ID collections must be immutable tuples.")
        for name, values in (
            ("cohort_ids", self.cohort_ids),
            ("region_ids", self.region_ids),
            ("group_ids", self.group_ids),
        ):
            if not values or any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{name} must contain non-empty IDs.")
            if len({value.casefold() for value in values}) != len(values):
                raise ValueError(f"{name} must be unique case-insensitively.")
        if any(group not in PUBLICATION_GROUP_IDS for group in self.group_ids):
            raise ValueError("group_ids contains an unknown publication group.")


@dataclass(frozen=True, slots=True)
class PublicationBatchExportRequest:
    evidence: GeneralSersPublicationEvidence
    coverage: tuple[PublicationCoverageRequest, ...]
    output_dir: Path

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, GeneralSersPublicationEvidence):
            raise TypeError("evidence must be GeneralSersPublicationEvidence.")
        if not isinstance(self.coverage, tuple):
            raise TypeError("coverage must be an immutable tuple.")
        if not all(isinstance(item, PublicationCoverageRequest) for item in self.coverage):
            raise TypeError("coverage must contain PublicationCoverageRequest values.")
        if not isinstance(self.output_dir, Path):
            raise TypeError("output_dir must be pathlib.Path.")
        identities = tuple(
            (scope.scope_id.casefold(), group.casefold())
            for scope in self.coverage
            for group in scope.group_ids
        )
        if len(set(identities)) != len(identities):
            raise ValueError("Coverage scope/group identities must be unique.")


@dataclass(frozen=True, slots=True)
class PublicationBatchExportResult:
    manifest_path: Path
    exported_scope_count: int
    supported_group_count: int
    unsupported_group_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_path, Path):
            raise TypeError("manifest_path must be pathlib.Path.")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (
                self.exported_scope_count, self.supported_group_count,
                self.unsupported_group_count,
            )
        ):
            raise ValueError("Batch export counts must be non-negative integers.")
