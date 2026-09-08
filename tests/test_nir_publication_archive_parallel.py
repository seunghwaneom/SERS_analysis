from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Lock

import pytest

from sers_core import pipeline
from sers_core.nir_publication_archive_types import PublicationArchiveFitRequest
from sers_core.nir_publication_fitting_types import PublicationRegionFitRequest
from sers_core.nir_publication_result import PublicationRecordRegionResult
from sers_core.types import CancelCheck
from nir_publication_archive_fixture import build_archive_fixture


def test_independent_regions_run_concurrently_without_reordering_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: independent regions whose real fit calls synchronize on entry.
    root, diagnostic, protocol, _, total = build_archive_fixture(tmp_path)
    request = PublicationArchiveFitRequest(root, diagnostic, protocol, "e" * 64, max_workers=2)
    original = pipeline.fit_publication_region
    barrier = Barrier(2)
    lock = Lock()
    started = 0

    def observe(
        region: PublicationRegionFitRequest, *, cancel_check: CancelCheck | None = None,
    ) -> tuple[PublicationRecordRegionResult, ...]:
        nonlocal started
        with lock:
            started += 1
            first_pair = started <= 2
        if first_pair:
            barrier.wait(timeout=10)
        return original(region, cancel_check=cancel_check)

    monkeypatch.setattr(pipeline, "fit_publication_region", observe)
    # When: the complete archive is evaluated by two workers.
    result = pipeline.fit_publication_archive(request)
    # Then: every region is retained, with deterministic source order.
    assert started == total
    assert len(result.records) == total
    assert not any(failure.diagnostic_state == "numerical_failure" for failure in result.failures)
    assert [record.record_id for record in result.records] == sorted(record.record_id for record in result.records)
