"""Replay frozen cohorts and reconstruct their exact candidate-region inputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .candidate_discovery import discover_peak_candidates
from .config import candidate_region_bounds
from .io import load_spectral_record
from .nir_publication_archive_evidence import ArchiveEvidence
from .nir_publication_archive_types import PublicationArchiveError
from .nir_publication_fitting_types import PublicationRegionFitRequest
from .nir_publication_identity import acquisition_identity, identity_projection
from .nir_publication_original import _candidate_projection
from .nir_publication_protocol_fields import array, mapping, required, text
from .nir_publication_result import PublicationRecordFailure
from .nir_publication_types import JsonObject
from .pipeline import _prepare_staged_working_records
from .preprocess import ProjectBaselineProvider
from .types import CancelCheck, CandidateSet, SelectedRegion, SpectralRecord


_FIT_STATES = frozenset({"fit_evidence", "fit_failed"})


@dataclass(frozen=True, slots=True)
class PreparedArchiveCohorts:
    requests: tuple[PublicationRegionFitRequest, ...]
    failures: tuple[PublicationRecordFailure, ...]


def _record_state(row: JsonObject) -> str:
    return text(
        required(row, "diagnostic_state", "record"),
        "record.diagnostic_state",
    )


def _failure(path: str, row: JsonObject) -> PublicationRecordFailure:
    reason = text(required(row, "reason", "unavailable record"), "record.reason")
    return PublicationRecordFailure(
        record_id=path,
        archive_relative_path=path,
        diagnostic_state=_record_state(row),
        reasons=(reason,),
    )


def _compare_frozen_candidates(
    paths_and_rows: tuple[tuple[str, JsonObject], ...],
    records: tuple[SpectralRecord, ...],
    candidates: CandidateSet,
) -> None:
    records_by_path = {
        path: record
        for (path, _), record in zip(paths_and_rows, records, strict=True)
    }
    for path, row in paths_and_rows:
        record = records_by_path[path]
        actual = [
            _candidate_projection(candidate, record.filepath)
            for candidate in candidates.candidates
        ]
        frozen = [
            mapping(value, f"{path}.candidates")
            for value in array(
                required(row, "candidates", "record"),
                f"{path}.candidates",
            )
        ]
        if actual != frozen:
            raise PublicationArchiveError(
                "candidate_mismatch",
                f"Replayed candidate evidence differs for {path!r}.",
            )


def _discover_cohort(
    records: tuple[SpectralRecord, ...],
    evidence: ArchiveEvidence,
    *,
    cancel_check: CancelCheck | None,
) -> CandidateSet:
    working = _prepare_staged_working_records(
        list(records),
        evidence.config,
        evidence.config.acquisition_profile,
        cancel_check=cancel_check,
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=(
            evidence.config.acquisition_profile.discovery.maximum_spacing_ratio
        )
    )
    return discover_peak_candidates(
        working,
        evidence.config.acquisition_profile,
        provider,
        cancel_check=cancel_check,
    )


def prepare_archive_cohorts(
    source_root: Path,
    evidence: ArchiveEvidence,
    *,
    cancel_check: CancelCheck | None = None,
) -> PreparedArchiveCohorts:
    """Replay each available cohort and retain every unavailable record."""
    rows_by_path = {
        text(required(row, "path", "record"), "record.path"): row
        for row in evidence.record_rows
    }
    failures = [
        _failure(path, row)
        for path, row in rows_by_path.items()
        if _record_state(row) not in _FIT_STATES
    ]
    requests: list[PublicationRegionFitRequest] = []
    covered_available_paths: set[str] = set()

    for cohort in evidence.cohorts:
        if cancel_check is not None:
            cancel_check()
        cohort_id = text(
            required(cohort, "cohort_id", "cohort"),
            "cohort.cohort_id",
        )
        declared_paths = tuple(
            text(value, "cohort.record_paths")
            for value in array(
                required(cohort, "record_paths", "cohort"),
                "cohort.record_paths",
            )
        )
        available: list[tuple[str, JsonObject]] = []
        for path in declared_paths:
            row = rows_by_path.get(path)
            if row is None:
                raise PublicationArchiveError(
                    "invalid_diagnostic",
                    f"Cohort {cohort_id!r} references absent record {path!r}.",
                )
            if _record_state(row) in _FIT_STATES:
                available.append((path, row))
                covered_available_paths.add(path)
        if not available:
            continue

        paths_and_rows = tuple(available)
        records = tuple(
            load_spectral_record(str(source_root / path))
            for path, _ in paths_and_rows
        )
        identities = tuple(
            acquisition_identity(source_root, record)
            for record in records
        )
        for (path, row), identity in zip(
            paths_and_rows,
            identities,
            strict=True,
        ):
            frozen_identity = mapping(
                required(row, "identity", "record"),
                "record.identity",
            )
            if identity_projection(identity) != frozen_identity:
                raise PublicationArchiveError(
                    "identity_mismatch",
                    f"Current identity differs from frozen evidence for {path!r}.",
                )
            if required(row, "cohort_id", "record") != cohort_id:
                raise PublicationArchiveError(
                    "identity_mismatch",
                    f"Record {path!r} references a different cohort.",
                )

        candidates = _discover_cohort(
            records,
            evidence,
            cancel_check=cancel_check,
        )
        _compare_frozen_candidates(paths_and_rows, records, candidates)
        frozen_warnings = tuple(
            text(value, "cohort.warnings")
            for value in array(
                required(cohort, "warnings", "cohort"),
                "cohort.warnings",
            )
        )
        if candidates.warnings != frozen_warnings:
            raise PublicationArchiveError(
                "candidate_mismatch",
                f"Replayed discovery warnings differ for cohort {cohort_id!r}.",
            )

        by_record_id = {
            record.filepath: (record, identity)
            for record, identity in zip(records, identities, strict=True)
        }
        if set(candidates.record_ids) != set(by_record_id):
            raise PublicationArchiveError(
                "candidate_mismatch",
                f"Discovery did not retain every available record in cohort {cohort_id!r}.",
            )
        records = tuple(by_record_id[record_id][0] for record_id in candidates.record_ids)
        identities = tuple(by_record_id[record_id][1] for record_id in candidates.record_ids)

        for candidate in candidates.candidates:
            region = SelectedRegion(
                region_id=f"diagnostic-{candidate.candidate_id}",
                bounds_cm1=candidate_region_bounds(
                    evidence.config.acquisition_profile,
                    (candidate,),
                    candidates.search_range_cm1,
                ),
                candidate_ids=(candidate.candidate_id,),
                selection_origin="automatic",
                rationale="Frozen diagnostic candidate support.",
            )
            requests.append(
                PublicationRegionFitRequest(
                    cohort_id=cohort_id,
                    records=records,
                    identities=identities,
                    region=region,
                    candidates=candidates,
                    config=evidence.config,
                )
            )

    expected_available_paths = {
        path
        for path, row in rows_by_path.items()
        if _record_state(row) in _FIT_STATES
    }
    if covered_available_paths != expected_available_paths:
        raise PublicationArchiveError(
            "invalid_diagnostic",
            "Frozen cohorts do not cover every fit-bearing record.",
        )
    return PreparedArchiveCohorts(tuple(requests), tuple(failures))
