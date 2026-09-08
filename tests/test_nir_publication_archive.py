from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
import pytest

from sers_core import pipeline
from sers_core.config import built_in_acquisition_profile, candidate_region_bounds
from sers_core.types import CancelCheck
from nir_publication_archive_fixture import build_archive_fixture

if TYPE_CHECKING:
    from sers_core.nir_publication_fitting_types import PublicationRegionFitRequest
    from sers_core.nir_publication_result import PublicationRecordRegionResult


def test_archive_replays_full_domain_and_covers_mixed_availability(
    tmp_path: Path,
) -> None:
    # Given: the pipeline seam exists before the lazy request-type import.
    fit_archive = pipeline.fit_publication_archive
    from sers_core.nir_publication_archive_types import (
        PublicationArchiveFitRequest,
    )

    root, diagnostic, protocol, before, expected_regions = build_archive_fixture(tmp_path)
    request = PublicationArchiveFitRequest(
        source_root=root,
        diagnostic_path=diagnostic,
        protocol_path=protocol,
        corpus_manifest_sha256="c" * 64,
    )

    # When: two cohorts, including one mixed-availability cohort, are fitted.
    result = fit_archive(request)

    # Then: all replayed full-domain regions and the unavailable record remain.
    assert len(result.records) == expected_regions
    assert len({item.cohort_id for item in result.records}) == 2
    assert all(item.candidates.search_range_cm1[1] < 2200.0 for item in result.records)
    assert all(item.candidates.candidates[0].observations for item in result.records)
    assert all(len(item.variants) == 4 for item in result.records)
    assert all(item.published_variant_id is None for item in result.records)
    assert [
        (failure.record_id, failure.diagnostic_state)
        for failure in result.failures
    ] == [("Experiment A/SPOTA1/broken 0.1V.asc", "malformed")]
    for item in result.records:
        candidate = next(
            value
            for value in item.candidates.candidates
            if value.candidate_id in item.region.candidate_ids
        )
        assert item.region.bounds_cm1 == candidate_region_bounds(
            built_in_acquisition_profile(),
            (candidate,),
            item.candidates.search_range_cm1,
        )
    assert before == {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_archive_continues_after_one_explicit_region_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one region fit fails while independent cohort-regions remain.
    fit_archive = pipeline.fit_publication_archive
    from sers_core.nir_publication_archive_types import (
        PublicationArchiveFitRequest,
    )

    root, diagnostic, protocol, _, expected_regions = build_archive_fixture(tmp_path)
    request = PublicationArchiveFitRequest(
        source_root=root,
        diagnostic_path=diagnostic,
        protocol_path=protocol,
        corpus_manifest_sha256="d" * 64,
    )
    original = pipeline.fit_publication_region
    attempted: list[str] = []

    def fail_first(region_request: PublicationRegionFitRequest, *, cancel_check: CancelCheck | None = None) -> tuple[PublicationRecordRegionResult, ...]:
        attempted.append(region_request.region.region_id)
        if len(attempted) == 1:
            raise FloatingPointError("fixture failure")
        return original(region_request, cancel_check=cancel_check)

    monkeypatch.setattr(pipeline, "fit_publication_region", fail_first)

    # When: the complete archive is processed.
    result = fit_archive(request)

    # Then: every region was attempted and only the failed row is unavailable.
    assert len(attempted) == expected_regions
    assert len(result.records) == expected_regions - 1
    numerical = [
        failure
        for failure in result.failures
        if failure.diagnostic_state == "numerical_failure"
    ]
    assert len(numerical) == 1
    assert "publication_region_failed:diagnostic-" in numerical[0].reasons[0]
